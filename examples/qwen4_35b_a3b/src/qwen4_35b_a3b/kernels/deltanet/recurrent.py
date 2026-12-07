# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-token FP32 recurrent delta-state update for Qwen4's grouped value heads."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit
def _norm128(v, scratch, reduction, tmp):
    asc.mul(scratch, v, v, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(reduction, scratch, tmp, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(reduction, reduction, 1.0e-6, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(reduction, reduction, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    # The checkpoint divides in full FP32 precision after the device square root.
    asc.muls(v, v, 1.0 / reduction.get_value(0), count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _sum_columns(matrix, span: asc.ConstExpr[int], groups: asc.ConstExpr[int], depth: asc.ConstExpr[int]):
    # Match the CANN 9.2.2 reduction over [batch, 32, 128, 128] on a single 950PR.
    # Fold the partial tile first, reduce contiguous tiles, then combine adjacent tile sums.
    used = span * groups
    if used < 128:
        asc.add(matrix, matrix, matrix[used * 32:], count=(128 - used) * 32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    base = 1 << depth
    if base < span:
        for group in asc.static_range(groups):
            pos = group * span * 32
            asc.add(matrix[pos:], matrix[pos:], matrix[pos + base * 32:], count=(span - base) * 32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for level in asc.static_range(depth):
        half = (base >> (level + 1)) * 32
        for group in asc.static_range(groups):
            pos = group * span * 32
            asc.add(matrix[pos:], matrix[pos:], matrix[pos + half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if groups >= 2:
        for group in asc.static_range(groups // 2):
            pos = 2 * group * span * 32
            asc.add(matrix[pos:], matrix[pos:], matrix[pos + span * 32:], count=32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if groups == 4:
        asc.add(matrix, matrix, matrix[2 * span * 32:], count=32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def rule(
    qptr: asc.GlobalAddress,
    kptr: asc.GlobalAddress,
    vptr: asc.GlobalAddress,
    decptr: asc.GlobalAddress,
    betaptr: asc.GlobalAddress,
    sptr: asc.GlobalAddress,
    idxptr: asc.GlobalAddress,
    yptr: asc.GlobalAddress,
    sout: asc.GlobalAddress,
    slots: asc.GlobalAddress,
    q_stride: int,
    k_stride: int,
    v_stride: int,
    span: asc.ConstExpr[int],
    groups: asc.ConstExpr[int],
    depth: asc.ConstExpr[int],
    page_stride: asc.ConstExpr[int],
    slot_stride: asc.ConstExpr[int],
    bf16_page: asc.ConstExpr[bool],
):
    block = asc.get_block_idx()
    # Four blocks independently update disjoint 32-column stripes of each value head.
    value_head = block // 4
    batch = value_head // 32
    key_head = value_head % 32 // 2
    column = (block % 4) * 32
    q, k, v, dec, beta = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    s, idx, y, new_state = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    q.set_global_buffer(qptr + batch * q_stride + key_head * 128)
    k.set_global_buffer(kptr + batch * k_stride + key_head * 128)
    v.set_global_buffer(vptr + batch * v_stride + value_head % 32 * 128 + column)
    dec.set_global_buffer(decptr + (value_head // 8) * 8)
    beta.set_global_buffer(betaptr + (value_head // 16) * 16)
    if page_stride:
        ids = asc.GlobalTensor()
        ids.set_global_buffer(slots)
        slot = ids.get_value(batch * slot_stride).cast(asc.int32)
        page = sptr
        for _ in asc.static_range(16):
            page = page + slot * (page_stride // 16)
        page = page + slot * (page_stride % 16) + value_head % 32 * 16384 + column * 128
        s.set_global_buffer(page)
        new_state.set_global_buffer(page)
    else:
        s.set_global_buffer(sptr + value_head * 16384 + column)
        new_state.set_global_buffer(sout + value_head * 16384 + column)
    idx.set_global_buffer(idxptr)
    y.set_global_buffer(yptr + value_head * 128 + column)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, (8 if page_stride else 6) * 4096 * 4)
    # Three FP32 state tiles and two gather-index tiles occupy the first 80 KiB.
    state_tile = buf.get(asc.float32)
    broadcast = state_tile[4096:]
    work = state_tile[8192:]
    key_offsets = buf.get(asc.uint32)[12288:]
    value_offsets = buf.get(asc.uint32)[16384:]
    query_vector = state_tile[20480:]
    key_vector = query_vector[128:]
    value_vector = key_vector[128:]
    decay_values = value_vector[32:]
    beta_values = decay_values[16:]
    scratch = beta_values[32:]
    reduced = scratch[128:]
    tmp = reduced[128:]
    raw = buf.get(asc.bfloat16)[43008:]
    asc.data_copy(raw, q, count=128)
    asc.data_copy(raw[128:], k, count=128)
    asc.data_copy(raw[256:], v, count=32)
    asc.data_copy(raw[288:], beta, count=16)
    asc.data_copy(decay_values, dec, count=8)
    asc.data_copy(key_offsets.reinterpret_cast(asc.int32), idx, count=8192)
    # Each GM row is 128 FP32 values. Copy 32 and skip 96 to the next row.
    if page_stride:
        trans = buf.get(asc.uint32)[24576:]
        asc.data_copy(trans.reinterpret_cast(asc.int32), idx[8192:], count=8192)
        if bf16_page:
            asc.data_copy(raw[512:], s, count=4096)
        else:
            asc.data_copy(work, s, count=4096)
    else:
        asc.data_copy(state_tile, s, asc.DataCopyParams(128, 4, 12, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if page_stride:
        if bf16_page:
            asc.cast(work, raw[512:], asc.RoundMode.CAST_NONE, count=4096)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(state_tile, work, trans, 0, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(query_vector, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(key_vector, raw[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(value_vector, raw[256:], asc.RoundMode.CAST_NONE, count=32)
    asc.cast(beta_values, raw[288:], asc.RoundMode.CAST_NONE, count=16)
    asc.exp(decay_values, decay_values, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _norm128(query_vector, scratch, reduced, tmp)
    _norm128(key_vector, scratch, reduced, tmp)
    asc.muls(query_vector, query_vector, 0.08838834764831845, count=128)
    asc.muls(state_tile, state_tile, decay_values.get_value(value_head % 8), count=4096)
    asc.gather(broadcast, key_vector, key_offsets, 0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, state_tile, broadcast, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # delta = (v - k^T @ decayed_state) * beta.
    _sum_columns(work, span, groups, depth)
    asc.sub(value_vector, value_vector, work, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(value_vector, value_vector, beta_values.get_value(value_head % 16), count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(work, value_vector, value_offsets, 0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, work, broadcast, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Update the state before the output contraction with q.
    asc.add(state_tile, state_tile, work, count=4096)
    asc.gather(broadcast, query_vector, key_offsets, 0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, state_tile, broadcast, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _sum_columns(work, span, groups, depth)
    asc.cast(raw, work, asc.RoundMode.CAST_RINT, count=32)
    if page_stride:
        asc.gather(broadcast, state_tile, trans[4096:], 0, count=4096)
        if bf16_page:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw[512:], broadcast, asc.RoundMode.CAST_RINT, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if page_stride:
        if bf16_page:
            asc.data_copy(new_state, raw[512:], count=4096)
        else:
            asc.data_copy(new_state, broadcast, count=4096)
    else:
        asc.data_copy(new_state, state_tile, asc.DataCopyParams(128, 4, 0, 12))
    asc.data_copy(y, raw, count=32)


@lru_cache(maxsize=4)
def _broadcast_offsets(device):
    ix = torch.arange(4096, dtype=torch.int32)
    return (torch.cat([ix // 32, ix % 32, ix % 32 * 128 + ix // 32, ix % 128 * 32 + ix // 128]) * 4).to(device=device)


_REDUCTION_SPAN = {1: 25, 2: 25, 3: 42, 4: 63, 5: 21, 8: 63, 9: 63, 10: 42, 15: 63, 16: 63}


def recurrent(q, k, v, g, beta, state, *, inplace=False, slots=None, out=None):
    paged = slots is not None
    if paged and (state.shape[1:] != (32, 128, 128) or state.stride()[1:] != (16384, 128, 1)
                  or state.dtype not in (torch.float32, torch.bfloat16) or slots.shape != (len(q), )):
        raise ValueError("Invalid Qwen4 decode state page geometry")
    new_state = state if paged or (inplace and state.is_contiguous()) else torch.empty_like(
        state, memory_format=torch.contiguous_format)
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    elif out.shape != v.shape or not out.is_contiguous() or out.dtype != v.dtype:
        raise ValueError("Expected contiguous Qwen4 decode output")
    q, k, v = (x if x.stride()[-2:] == (128, 1) else x.contiguous() for x in (q, k, v))
    args = (
        q,
        k,
        v,
        g.contiguous(),
        beta.contiguous(),
        state if paged else state.contiguous(),
        _broadcast_offsets(q.device),
        out,
        new_state,
        slots if paged else q,
    )
    span = _REDUCTION_SPAN.get(q.shape[0], 128)
    groups = 1 << ((128 // span).bit_length() - 1)
    launch(rule, q.shape[0] * 128, args,
           (span, groups, span.bit_length() - 1, state.stride(0) if paged else 0, slots.stride(0) if paged else 0, paged
            and state.dtype == torch.bfloat16), dimensions=(q.stride(0), k.stride(0), v.stride(0)))
    return out, new_state


def recurrent_forward(
    self,
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    pyasc_inplace_state=False,
    **kwargs,
):
    batch = query.shape[0]
    if (initial_state is not None and 0 < batch <= 32 and use_qk_l2norm_in_kernel and kwargs.get("cu_seqlens") is None
            and query.shape[1:] == (1, 16, 128) and key.shape == query.shape and value.shape == (batch, 1, 32, 128)
            and g.shape == beta.shape == (batch, 1, 32) and initial_state.shape == (batch, 32, 128, 128)
            and initial_state.dtype == g.dtype == torch.float32
            and query.dtype == key.dtype == value.dtype == beta.dtype == torch.bfloat16):
        out, state = recurrent(query, key, value, g, beta, initial_state, inplace=pyasc_inplace_state)
        return out, state if output_final_state else None
    return type(self).forward(
        self,
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        **kwargs,
    )
