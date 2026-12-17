# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fuse gated RMS normalization over each 128-wide DeltaNet value head."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _normalize_gate(
    x: asc.GlobalAddress,
    gate: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    dst: asc.GlobalAddress,
    gate_stride: asc.ConstExpr[int],
    eps: asc.ConstExpr[float],
):
    row = asc.get_block_idx()
    src, z, wgt, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + row * 128)
    z.set_global_buffer(gate + (row // 32) * gate_stride + (row % 32) * 128)
    wgt.set_global_buffer(weight)
    out.set_global_buffer(dst + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (4096 B; single 128-dim head): fp32 val/g/w/work(4x128), total(32), tmp(128); bf16[1344:] raw(3x128).
    pipe.init_buffer(buf, 4096)
    val = buf.get(asc.float32)
    g = val[128:]
    w = val[256:]
    work = val[384:]
    total = val[512:]
    tmp = val[544:]
    raw = buf.get(asc.bfloat16)[1344:]
    asc.data_copy(raw, src, count=128)
    asc.data_copy(raw[128:], z, count=128)
    asc.data_copy(raw[256:], wgt, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(g, raw[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(w, raw[256:], asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, val, val, count=128)
    asc.muls(g, g, -1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(total, work, tmp, count=128)
    asc.exp(g, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(total, total, 1.0 / 128.0, count=1)
    asc.adds(g, g, 1.0, count=128)
    asc.duplicate(work, 1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(total, total, eps, count=1)
    asc.div(g, work, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(total, total, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.muls(val, val, 1.0 / total.get_value(0), count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Round the normalized values and the subsequent learned scaling separately.
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(val, val, w, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(val, val, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=128)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _normalize_heads(x: asc.GlobalAddress, gate: asc.GlobalAddress, weight: asc.GlobalAddress, dst: asc.GlobalAddress,
                     tokens: int, stride: int, eps: asc.ConstExpr[float]):
    src, z, wgt, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    wgt.set_global_buffer(weight)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (122880 B = 120 KiB; 32 V heads x 128 dim = 4096 elems/token):
    #   [0..67840 B) fp32 (16960 elems): val/g/work/one (4x4096), w(128), total(64), temp(64), brc(320)
    #   bf16[16960*2..]: raw_w(128), ping-pong raw_in(2x8192 for x+gate), ping-pong raw_out(2x4096).
    pipe.init_buffer(buf, 122880)
    val = buf.get(asc.float32)
    g = val[4096:]
    work = g[4096:]
    one = work[4096:]
    w = one[4096:]
    total = w[128:]
    temp = total[64:]
    brc = temp[64:]
    raw_w = buf.get(asc.bfloat16)[16960 * 2:]
    raw_in = raw_w[128:]
    raw_out = raw_in[16384:]

    asc.data_copy(raw_w, wgt, count=128)
    asc.duplicate(one, 1.0, count=4096)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)
    asc.cast(w, raw_w, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    per = tokens // bnum
    rem = tokens % bnum
    tok0 = bid * per + bid.min(rem)
    n_it = per + (1 if bid < rem else 0)

    if n_it > 0:
        src.set_global_buffer(x + tok0 * 4096)
        z.set_global_buffer(gate + tok0 * stride)
        asc.data_copy(raw_in, src, count=4096)
        asc.data_copy(raw_in[4096:], z, count=4096)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)

    for it in asc.range(n_it):
        tok = tok0 + it
        bank = it % 2
        in_off = bank * 8192
        out_off = bank * 4096
        out.set_global_buffer(dst + tok * 4096)

        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        if it + 1 < n_it:
            nb = 1 - bank
            if it >= 1:
                asc.wait_flag(asc.HardEvent.V_MTE2, nb)
            src.set_global_buffer(x + (tok + 1) * 4096)
            z.set_global_buffer(gate + (tok + 1) * stride)
            asc.data_copy(raw_in[nb * 8192:], src, count=4096)
            asc.data_copy(raw_in[nb * 8192 + 4096:], z, count=4096)
            asc.set_flag(asc.HardEvent.MTE2_V, nb)

        asc.cast(val, raw_in[in_off:], asc.RoundMode.CAST_NONE, count=4096)
        asc.cast(g, raw_in[in_off + 4096:], asc.RoundMode.CAST_NONE, count=4096)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(work, val, val, count=4096)
        asc.muls(g, g, -1.0, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # Fold each 128-fp32 head (16 x 32B blocks) into 64 lanes, then horizontally reduce all 32 heads.
        asc.add(work, work, work[64:], mask=64, repeat_times=32,
                repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
        asc.exp(g, g, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(total, work, mask=64, repeat_time=32, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=16)
        asc.adds(g, g, 1.0, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(total, total, 1.0 / 128.0, count=32)
        asc.div(g, one, g, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(total, total, eps, count=32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sqrt(total, total, count=32)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for head in asc.static_range(32):
            temp.set_value(head, 1.0 / total.get_value(head))
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.brcb(brc, temp, repeat_times=4, repeat_params=asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(val, val, brc, mask=64, repeat_times=32, repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
        asc.mul(val[64:], val[64:], brc, mask=64, repeat_times=32,
                repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(raw_out[out_off:], val, asc.RoundMode.CAST_RINT, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(val, raw_out[out_off:], asc.RoundMode.CAST_NONE, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for half in asc.static_range(2):
            asc.mul(val[half * 64:], val[half * 64:], w[half * 64:], mask=64, repeat_times=32,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[out_off:], val, asc.RoundMode.CAST_RINT, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(val, raw_out[out_off:], asc.RoundMode.CAST_NONE, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(val, val, g, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[out_off:], val, asc.RoundMode.CAST_RINT, count=4096)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(out, raw_out[out_off:], count=4096)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def gated_norm(x, gate, weight, eps):
    x = x.view(-1, 4096)
    gate = gate.view(-1, 4096)
    output = torch.empty_like(x)
    if len(x) >= 56:
        launch(_normalize_heads, min(56, len(x)), (x, gate, weight, output), (eps, ),
               dimensions=(len(x), gate.stride(0)))
        return output
    if 0 < len(x) <= 2047:
        launch(_normalize_gate, len(x) * 32, (x, gate, weight, output), (gate.stride(0), eps))
        return output
    for start in range(0, len(x), 2047):
        stop = min(start + 2047, len(x))
        launch(_normalize_gate, (stop - start) * 32, (x[start:stop], gate[start:stop], weight, output[start:stop]),
               (gate.stride(0), eps))
    return output
