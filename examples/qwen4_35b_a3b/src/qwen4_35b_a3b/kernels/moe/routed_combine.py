# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply router weights and accumulate eight BF16 expert outputs in expert order."""

import asc
import torch
from asc.runtime import config
from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _combine(src: asc.GlobalAddress, weight: asc.GlobalAddress, order: asc.GlobalAddress, slot_ids: asc.GlobalAddress,
             dst: asc.GlobalAddress, width: asc.ConstExpr[int], single: asc.ConstExpr[bool]):
    inp, weights, slots, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    token = asc.get_block_idx()
    ranked = asc.GlobalTensor()
    ranked.set_global_buffer(slot_ids + token * 8)
    inp.set_global_buffer(src)
    weights.set_global_buffer(weight + token * 8)
    slots.set_global_buffer(order + token * 8)
    out.set_global_buffer(dst + token * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (28*width B): 8 routed bf16 rows (16*w B) + fp32 acc/term (8*w B) + bf16 tmp (4*w B).
    pipe.init_buffer(buf, 28 * width)
    rows = buf.get(asc.bfloat16)
    acc = buf.get(asc.float32)[4 * width:]
    term = acc[width:]
    tmp = buf.get(asc.bfloat16)[12 * width:]
    if single:
        asc.data_copy(rows, inp, count=8 * width)
    else:
        for route in range(8):
            slot = ranked.get_value(route)
            packed_row = slots.get_value(slot)
            asc.data_copy(rows[route * width:], inp[packed_row * width:], count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.duplicate(acc, 0.0, count=width)
    for route in range(8):
        row = route.cast(asc.int32)
        factor = weights.get_value(ranked.get_value(route))
        asc.cast(term, rows[row * width:], asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(term, term, factor, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(tmp, term, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(term, tmp, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc, acc, term, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(tmp, acc, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(acc, tmp, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, tmp, count=width)


def combine_routed(rows, weights, order, expert_ids):
    tokens = weights.size(0)
    # For one token the packed row number already gives ascending expert order.
    # For prefill the routing op returns the inverse permutation for each (token, slot).
    single = tokens == 1
    ranked = order if single else expert_ids.float().argsort(dim=1).int().flatten()
    weights = weights.float()
    output = rows.new_empty((tokens, rows.size(1)))
    for start in range(0, tokens, 65535):
        end = min(start + 65535, tokens)
        launch(_combine, end - start,
               (rows, weights[start:end], order[start * 8:end * 8], ranked[start * 8:end * 8], output[start:end]),
               (rows.size(1), single))
    return output


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _combine_bf16(
    src: asc.GlobalAddress,
    prob: asc.GlobalAddress,
    expert_ids: asc.GlobalAddress,
    order: asc.GlobalAddress,
    shared: asc.GlobalAddress,
    shared_gate: asc.GlobalAddress,
    output: asc.GlobalAddress,
    width: asc.ConstExpr[int],
    direct: asc.ConstExpr[bool],
    gate_stride: asc.ConstExpr[int],
):
    token = asc.get_block_idx()
    x, p, ids, slot, out = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    x.set_global_buffer(src)
    p.set_global_buffer(prob + token * 8)
    ids.set_global_buffer(expert_ids + token * 8)
    slot.set_global_buffer(order + token * 8)
    out.set_global_buffer(output + token * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (24*width + 672 B): bf16 rows(8*w)/acc(w)/factor(w)/term(w)/shared(w) = 12*w bf16 (24*w B),
    # plus 672 B metadata (i64 codes, i32 keys/pairs, i16 probs, fp32 shared-gate scalar; 0x3F800000 = fp32 1.0).
    pipe.init_buffer(buf, 24 * width + 672)
    rows = buf.get(asc.bfloat16)
    acc = rows[8 * width:]
    factor = acc[width:]
    term = factor[width:]
    codes = buf.get(asc.int64)[22 * width // 8:]
    keys = buf.get(asc.int32)[6 * width + 64:]
    pairs = keys[32:]
    probabilities = keys[96:].reinterpret_cast(asc.int16)
    asc.duplicate(keys, 0, count=32)
    asc.data_copy_pad(probabilities, p, asc.DataCopyExtParams(1, 16, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.int16))
    if gate_stride:
        dense, logit = asc.GlobalTensor(), asc.GlobalTensor()
        dense.set_global_buffer(shared + token * width)
        logit.set_global_buffer(shared_gate + token * gate_stride)
        shared_row = buf.get(asc.bfloat16)[11 * width + 32:]
        scalar = shared_row[width:]
        val = buf.get(asc.float32)[6 * width + 32:]
        one = val[8:]
        asc.data_copy(shared_row, dense, count=width)
        asc.data_copy_pad(scalar, logit, asc.DataCopyExtParams(1, 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
    asc.data_copy(codes, ids, count=8)
    for i in asc.range(8):
        row = token * 8 + i
        if not direct:
            row = slot.get_value(i)
        asc.data_copy(rows[i * width:], x[row * width:], count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.duplicate(acc.reinterpret_cast(asc.int16), 0, count=width)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    # Sort descending by positive FP32 bit pattern (0x3F800000 = fp32 1.0 + priority in mantissa)
    # to visit (expert, slot) in ascending order; low 3 bits hold reversed slot, zero padding follows.
    for i in asc.static_range(8):
        priority = 2047 - (codes.get_value(i).cast(asc.int32) * 8 + i)
        keys.set_value(i, 0x3F800000 + priority)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.sort32(pairs.reinterpret_cast(asc.float32), keys.reinterpret_cast(asc.float32),
               keys.reinterpret_cast(asc.uint32), repeat_time=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for route in asc.range(8):
        row = 7 - (pairs.get_value(2 * route) & 7)
        asc.duplicate(factor.reinterpret_cast(asc.int16), probabilities.get_value(row), count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(term, rows[row * width:], factor, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc, acc, term, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if gate_stride:
        asc.cast(val, scalar, asc.RoundMode.CAST_NONE, count=1)
        asc.duplicate(one, 1.0, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(val, val, -1.0, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(val, val, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(val, val, 1.0, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(val, one, val, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(scalar, val, asc.RoundMode.CAST_RINT, count=1)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.duplicate(factor.reinterpret_cast(asc.int16), scalar.reinterpret_cast(asc.int16).get_value(0), count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(term, shared_row, factor, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc, acc, term, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, acc, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _combine_bf16_persistent(
    src: asc.GlobalAddress,
    prob: asc.GlobalAddress,
    expert_ids: asc.GlobalAddress,
    order: asc.GlobalAddress,
    shared: asc.GlobalAddress,
    shared_gate: asc.GlobalAddress,
    output: asc.GlobalAddress,
    tokens: int,
    width: asc.ConstExpr[int],
    direct: asc.ConstExpr[bool],
    gate_stride: asc.ConstExpr[int],
):
    x, p, ids, slot, out = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                            asc.GlobalTensor())
    dense, logit = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (44*width + 2048 B; 2 ping-pong banks of 8 routed rows + acc + shared + factor + term = 22*width bf16):
    #   bf16[0..22*width): rows(16*w), acc(2*w), sh_buf(2*w), factor(w), term(w);
    #   meta after meta_b=22*width bf16: codes(i64), slots_ub(i32), probs(i16), scalars(bf16), keys/pairs, val(fp32).
    pipe.init_buffer(buf, 44 * width + 2048)
    rows = buf.get(asc.bfloat16)
    acc = rows[16 * width:]
    sh_buf = acc[2 * width:]
    factor = sh_buf[2 * width:]
    term = factor[width:]
    meta_b = 22 * width
    codes = buf.get(asc.int64)[meta_b // 4:]
    slots_ub = buf.get(asc.int32)[(meta_b + 64) // 2:]
    probs = buf.get(asc.int16)[meta_b + 96:]
    scalars = buf.get(asc.bfloat16)[meta_b + 128:]
    keys = buf.get(asc.int32)[(meta_b + 160) // 2:]
    pairs = keys[32:]
    val = buf.get(asc.float32)[(meta_b + 352) // 2:]

    asc.duplicate(keys, 0, count=32)
    asc.duplicate(val[8:], 1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (tokens - bid).ceildiv(bnum) if tokens > bid else bid * 0
    for it in asc.range(n_it):
        token = bid + it * bnum
        bank = it % 2
        ro = bank * 8 * width
        ao = bank * width
        co = bank * 8
        po = bank * 16
        p.set_global_buffer(prob + token * 8)
        ids.set_global_buffer(expert_ids + token * 8)
        slot.set_global_buffer(order + token * 8)
        out.set_global_buffer(output + token * width)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
            asc.wait_flag(asc.HardEvent.S_MTE2, bank)
        asc.data_copy_pad(probs[po:], p, asc.DataCopyExtParams(1, 16, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int16))
        asc.data_copy(codes[co:], ids, count=8)
        if not direct:
            asc.data_copy(slots_ub[co:], slot, count=8)
            asc.set_flag(asc.HardEvent.MTE2_S, 2)
            asc.wait_flag(asc.HardEvent.MTE2_S, 2)
        if gate_stride:
            dense.set_global_buffer(shared + token * width)
            logit.set_global_buffer(shared_gate + token * gate_stride)
            asc.data_copy(sh_buf[ao:], dense, count=width)
            asc.data_copy_pad(scalars[po:], logit, asc.DataCopyExtParams(1, 2, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        for i in asc.static_range(8):
            row = token * 8 + i
            if not direct:
                row = slots_ub.get_value(co + i)
            asc.data_copy(rows[ro + i * width:], x[row * width:], count=width)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        asc.set_flag(asc.HardEvent.MTE2_S, bank)
        asc.wait_flag(asc.HardEvent.MTE2_S, bank)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.duplicate(acc[ao:].reinterpret_cast(asc.int16), 0, count=width)
        # Encode priority in fp32 mantissa above 1.0 (0x3F800000) for descending sort32.
        for i in asc.static_range(8):
            priority = 2047 - (codes.get_value(co + i).cast(asc.int32) * 8 + i)
            keys.set_value(i, 0x3F800000 + priority)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.sort32(pairs.reinterpret_cast(asc.float32), keys.reinterpret_cast(asc.float32),
                   keys.reinterpret_cast(asc.uint32), repeat_time=1)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for route in asc.static_range(8):
            r_idx = 7 - (pairs.get_value(2 * route) & 7)
            asc.duplicate(factor.reinterpret_cast(asc.int16), probs.get_value(po + r_idx), count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(term, rows[ro + r_idx * width:], factor, count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(acc[ao:], acc[ao:], term, count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if gate_stride:
            asc.cast(val, scalars[po:], asc.RoundMode.CAST_NONE, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(val, val, -1.0, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(val, val, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(val, val, 1.0, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(val, val[8:], val, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(scalars[po:], val, asc.RoundMode.CAST_RINT, count=1)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            asc.duplicate(factor.reinterpret_cast(asc.int16),
                          scalars.reinterpret_cast(asc.int16).get_value(po), count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(term, sh_buf[ao:], factor, count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(acc[ao:], acc[ao:], term, count=width)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
            asc.set_flag(asc.HardEvent.S_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(out, acc[ao:], count=width)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def combine_assignments(rows, weights, ids, order=None, shared=None, gate=None, *, out=None):
    shape = (len(ids), rows.size(-1))
    if out is not None and (out.shape != shape or out.dtype != rows.dtype or out.device != rows.device
                            or not out.is_contiguous()):
        raise ValueError("Expected contiguous expert output matching the input rows")
    y = rows.new_empty(shape) if out is None else out
    tensors = (rows, weights.view(torch.int16), ids, ids if order is None else order,
               rows if shared is None else shared, rows if gate is None else gate, y)
    constants = (rows.size(-1), order is None, 0 if gate is None else gate.stride(0))
    if (len(ids) >= 112 and rows.size(-1) % 16 == 0 and rows.numel() < (1 << 31) and y.numel() < (1 << 31)):
        launch(_combine_bf16_persistent, min(56, len(ids)), tensors, constants, dimensions=(len(ids), ))
    else:
        launch(_combine_bf16, len(ids), tensors, constants)
    return y
