# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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


@asc.jit
def _read_stripe(v, state, raw, tile, work, paged: asc.ConstExpr[bool], bf16_page: asc.ConstExpr[bool]):
    asc.data_copy(raw[256:], v, count=32)
    if paged:
        if bf16_page:
            asc.data_copy(raw[512:], state, count=4096)
        else:
            asc.data_copy(work, state, count=4096)
    else:
        asc.data_copy(tile, state, asc.DataCopyParams(128, 4, 12, 0))


@asc.jit
def _unpack_stripe(raw, vector, tile, work, transpose, paged: asc.ConstExpr[bool], bf16_page: asc.ConstExpr[bool]):
    if paged:
        if bf16_page:
            asc.cast(work, raw[512:], asc.RoundMode.CAST_NONE, count=4096)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(tile, work, transpose, 0, count=4096)
    asc.cast(vector, raw[256:], asc.RoundMode.CAST_NONE, count=32)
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
    stripes: asc.ConstExpr[int],
):
    # Stripes assigned to one block share Q/K normalization and the gather indices.
    block = asc.get_block_idx() * stripes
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
    asc.data_copy(raw[288:], beta, count=16)
    asc.data_copy(decay_values, dec, count=8)
    asc.data_copy(key_offsets.reinterpret_cast(asc.int32), idx, count=8192)
    trans = buf.get(asc.uint32)[24576:] if page_stride else key_offsets
    if page_stride:
        asc.data_copy(trans.reinterpret_cast(asc.int32), idx[8192:], count=8192)
    _read_stripe(v, s, raw, state_tile, work, page_stride != 0, bf16_page)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    _unpack_stripe(raw, value_vector, state_tile, work, trans, page_stride != 0, bf16_page)
    asc.cast(query_vector, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(key_vector, raw[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(beta_values, raw[288:], asc.RoundMode.CAST_NONE, count=16)
    asc.exp(decay_values, decay_values, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _norm128(query_vector, scratch, reduced, tmp)
    _norm128(key_vector, scratch, reduced, tmp)
    # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
    asc.muls(query_vector, query_vector, 0.08838834764831845, count=128)
    for stripe in asc.static_range(stripes):
        if stripe:
            # Drain the previous writes before reusing the state and BF16 output buffers.
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            offset = column + stripe * 32
            v.set_global_buffer(vptr + batch * v_stride + value_head % 32 * 128 + offset)
            y.set_global_buffer(yptr + value_head * 128 + offset)
            if page_stride:
                s.set_global_buffer(page + stripe * 4096)
                new_state.set_global_buffer(page + stripe * 4096)
            else:
                s.set_global_buffer(sptr + value_head * 16384 + offset)
                new_state.set_global_buffer(sout + value_head * 16384 + offset)
            _read_stripe(v, s, raw, state_tile, work, page_stride != 0, bf16_page)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            _unpack_stripe(raw, value_vector, state_tile, work, trans, page_stride != 0, bf16_page)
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


# Empirical per-batch reduction spans matching CANN 9.2.2 FP32 reduction tree order across 128 key lanes.
_REDUCTION_SPAN = {1: 25, 2: 25, 3: 42, 4: 63, 5: 21, 8: 63, 9: 63, 10: 42, 15: 63, 16: 63}


@asc.jit
def _dot64x128(s_buf, vec, work, out64):
    # Contract 64 rows x 128 cols in two 64-fp32 halves (s_buf rep stride 16 blocks = 128 fp32, work stride 8 = 64).
    p0 = asc.BinaryRepeatParams(1, 1, 1, 8, 16, 0)
    asc.mul(work, s_buf, vec, mask=64, repeat_times=64, repeat_params=p0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(work, s_buf[64:], vec[64:], mask=64, repeat_times=64, repeat_params=p0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(out64, work, mask=64, repeat_time=64, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)


@asc.jit
def _page_addr(sptr, slot, head, page_stride: asc.ConstExpr[int]):
    page = sptr
    for _p in asc.static_range(16):
        page = page + slot * (page_stride // 16)
    return page + slot * (page_stride % 16) + head * 16384


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _paged_recurrent_bf16(
    qptr: asc.GlobalAddress,
    kptr: asc.GlobalAddress,
    vptr: asc.GlobalAddress,
    decptr: asc.GlobalAddress,
    betaptr: asc.GlobalAddress,
    sptr: asc.GlobalAddress,
    yptr: asc.GlobalAddress,
    slots: asc.GlobalAddress,
    total_heads: int,
    q_stride: int,
    k_stride: int,
    v_stride: int,
    page_stride: asc.ConstExpr[int],
    slot_stride: asc.ConstExpr[int],
):
    # Cross-head pipelined BF16 state update overlapping MTE2, PIPE_V, and MTE3.
    # UB layout (131072 B = 128 KiB, head_dim=128 -> 16384-elem state split into two 64x128 = 8192 halves):
    #   [0..57344 B)      fp32: s_cur(8192), work(4096), qv/kv/vv/ov(4x128), kv_mem/delta(2x64),
    #                           dec_v(32), beta_v(16), scratch(256), reduced(16), tmp(256), brc(512)
    #   [57344..128512 B) bf16 at [28672..]: raw_vec(2x1024 ping-pong Q/K/V/beta), y_ub(2x128),
    #                     zero_ub(256), raw_in(16384 BF16 state), raw_out(16384 BF16 state).
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 131072)
    s_cur = buf.get(asc.float32)
    work = s_cur[8192:]
    qv = work[4096:]
    kv = qv[128:]
    vv = kv[128:]
    ov = vv[128:]
    kv_mem = ov[128:]
    delta = kv_mem[64:]
    dec_v = delta[64:]
    beta_v = dec_v[32:]
    scratch = beta_v[16:]
    reduced = scratch[256:]
    tmp = reduced[16:]
    brc = tmp[256:]
    raw_vec = buf.get(asc.bfloat16)[28672:]
    y_ub = raw_vec[2048:]
    zero_ub = y_ub[256:]
    raw_in = y_ub[512:]
    raw_out = raw_in[16384:]

    asc.duplicate(zero_ub.reinterpret_cast(asc.int32), 0, count=64)
    asc.set_flag(asc.HardEvent.V_MTE3, 3)
    asc.wait_flag(asc.HardEvent.V_MTE3, 3)

    q_g, k_g, v_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    dec_g, beta_g = asc.GlobalTensor(), asc.GlobalTensor()
    s_g, y_g, ids_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids_g.set_global_buffer(slots)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (total_heads - bid).ceildiv(bnum) if total_heads > bid else bid * 0
    prev_valid = bid * 0

    if n_it > 0:
        vh0 = bid
        b0 = vh0 // 32
        h0 = vh0 % 32
        kh0 = h0 // 2
        sl0 = ids_g.get_value(b0 * slot_stride).cast(asc.int32)
        if sl0 >= 0:
            pg0 = _page_addr(sptr, sl0, h0, page_stride)
            q_g.set_global_buffer(qptr + b0 * q_stride + kh0 * 128)
            k_g.set_global_buffer(kptr + b0 * k_stride + kh0 * 128)
            v_g.set_global_buffer(vptr + b0 * v_stride + h0 * 128)
            dec_g.set_global_buffer(decptr + (vh0 // 8) * 8)
            beta_g.set_global_buffer(betaptr + (vh0 // 16) * 16)
            asc.data_copy(raw_vec, q_g, count=128)
            asc.data_copy(raw_vec[128:], k_g, count=128)
            asc.data_copy(raw_vec[256:], v_g, count=128)
            asc.data_copy(raw_vec[512:], beta_g, count=16)
            asc.data_copy(dec_v, dec_g, count=8)
            s_g.set_global_buffer(pg0)
            asc.data_copy(raw_in, s_g, count=8192)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            s_g.set_global_buffer(pg0 + 8192)
            asc.data_copy(raw_in[8192:], s_g, count=8192)
            asc.set_flag(asc.HardEvent.MTE2_V, 1)

    for it in asc.range(n_it):
        vh = bid + it * bnum
        batch = vh // 32
        head = vh % 32
        slot = ids_g.get_value(batch * slot_stride).cast(asc.int32)
        vb = it % 2
        rv_o = vb * 1024
        dv_o = vb * 16
        y_g.set_global_buffer(yptr + vh * 128)

        has_next = it + 1 < n_it
        n_vh = vh + bnum
        n_slot = (bid * 0 - 1).cast(asc.int32)
        if has_next:
            n_slot = ids_g.get_value((n_vh // 32) * slot_stride).cast(asc.int32)

        if slot < 0:
            asc.data_copy(y_g, zero_ub, count=128)
            if has_next and n_slot >= 0:
                nb = 1 - vb
                n_rv_o = nb * 1024
                n_dv_o = nb * 16
                nbat = n_vh // 32
                nh = n_vh % 32
                nkh = nh // 2
                npg = _page_addr(sptr, n_slot, nh, page_stride)
                q_g.set_global_buffer(qptr + nbat * q_stride + nkh * 128)
                k_g.set_global_buffer(kptr + nbat * k_stride + nkh * 128)
                v_g.set_global_buffer(vptr + nbat * v_stride + nh * 128)
                dec_g.set_global_buffer(decptr + (n_vh // 8) * 8)
                beta_g.set_global_buffer(betaptr + (n_vh // 16) * 16)
                asc.data_copy(raw_vec[n_rv_o:], q_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 128:], k_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 256:], v_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 512:], beta_g, count=16)
                asc.data_copy(dec_v[n_dv_o:], dec_g, count=8)
                s_g.set_global_buffer(npg)
                asc.data_copy(raw_in, s_g, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                s_g.set_global_buffer(npg + 8192)
                asc.data_copy(raw_in[8192:], s_g, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
        else:
            page = _page_addr(sptr, slot, head, page_stride)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(qv, raw_vec[rv_o:], asc.RoundMode.CAST_NONE, count=384)
            asc.cast(beta_v, raw_vec[rv_o + 512:], asc.RoundMode.CAST_NONE, count=16)
            asc.exp(dec_v[dv_o:], dec_v[dv_o:], count=8)
            asc.cast(s_cur, raw_in, asc.RoundMode.CAST_NONE, count=8192)
            if has_next and n_slot >= 0:
                asc.set_flag(asc.HardEvent.V_MTE2, 0)
                asc.wait_flag(asc.HardEvent.V_MTE2, 0)
                nb = 1 - vb
                n_rv_o = nb * 1024
                n_dv_o = nb * 16
                nbat = n_vh // 32
                nh = n_vh % 32
                nkh = nh // 2
                npg = _page_addr(sptr, n_slot, nh, page_stride)
                q_g.set_global_buffer(qptr + nbat * q_stride + nkh * 128)
                k_g.set_global_buffer(kptr + nbat * k_stride + nkh * 128)
                v_g.set_global_buffer(vptr + nbat * v_stride + nh * 128)
                dec_g.set_global_buffer(decptr + (n_vh // 8) * 8)
                beta_g.set_global_buffer(betaptr + (n_vh // 16) * 16)
                asc.data_copy(raw_vec[n_rv_o:], q_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 128:], k_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 256:], v_g, count=128)
                asc.data_copy(raw_vec[n_rv_o + 512:], beta_g, count=16)
                asc.data_copy(dec_v[n_dv_o:], dec_g, count=8)
                s_g.set_global_buffer(npg)
                asc.data_copy(raw_in, s_g, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)

            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(scratch, qv, qv, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.reduce_sum(reduced, scratch, tmp, count=128)
            asc.reduce_sum(reduced[8:], scratch[128:], tmp[128:], count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(reduced, reduced, 1.0e-6, count=16)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(reduced, reduced, count=16)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            q_inv = 1.0 / reduced.get_value(0)
            k_inv = 1.0 / reduced.get_value(8)
            decay_val = dec_v.get_value(dv_o + head % 8)
            beta_val = beta_v.get_value(head % 16)
            asc.muls(qv, qv, q_inv, count=128)
            asc.muls(kv, kv, k_inv, count=128)
            asc.muls(s_cur, s_cur, decay_val, count=8192)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
            asc.muls(qv, qv, 0.08838834764831845, count=128)

            _dot64x128(s_cur, kv, work, kv_mem)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(delta, vv, kv_mem, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(delta, delta, beta_val, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(brc, delta, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul_add_dst(s_cur, kv, brc, mask=64, repeat_times=64,
                            repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
            asc.mul_add_dst(s_cur[64:], kv[64:], brc, mask=64, repeat_times=64,
                            repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _dot64x128(s_cur, qv, work, ov)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if prev_valid != 0:
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
            asc.cast(raw_out, s_cur, asc.RoundMode.CAST_RINT, count=8192)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            s_g.set_global_buffer(page)
            asc.data_copy(s_g, raw_out, count=8192)
            asc.set_flag(asc.HardEvent.MTE3_V, 0)

            asc.wait_flag(asc.HardEvent.MTE2_V, 1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(s_cur, raw_in[8192:], asc.RoundMode.CAST_NONE, count=8192)
            if has_next and n_slot >= 0:
                asc.set_flag(asc.HardEvent.V_MTE2, 1)
                asc.wait_flag(asc.HardEvent.V_MTE2, 1)
                nh = n_vh % 32
                npg1 = _page_addr(sptr, n_slot, nh, page_stride)
                s_g.set_global_buffer(npg1 + 8192)
                asc.data_copy(raw_in[8192:], s_g, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(s_cur, s_cur, decay_val, count=8192)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _dot64x128(s_cur, kv, work, kv_mem)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(delta, vv[64:], kv_mem, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(delta, delta, beta_val, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(brc, delta, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul_add_dst(s_cur, kv, brc, mask=64, repeat_times=64,
                            repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
            asc.mul_add_dst(s_cur[64:], kv[64:], brc, mask=64, repeat_times=64,
                            repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _dot64x128(s_cur, qv, work, ov[64:])
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if prev_valid != 0:
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
            asc.cast(raw_out[8192:], s_cur, asc.RoundMode.CAST_RINT, count=8192)
            asc.cast(y_ub[vb * 128:], ov, asc.RoundMode.CAST_RINT, count=128)
            asc.set_flag(asc.HardEvent.V_MTE3, 1)
            asc.wait_flag(asc.HardEvent.V_MTE3, 1)
            s_g.set_global_buffer(page + 8192)
            asc.data_copy(s_g, raw_out[8192:], count=8192)
            asc.data_copy(y_g, y_ub[vb * 128:], count=128)
            asc.set_flag(asc.HardEvent.MTE3_V, 1)
            prev_valid = bid * 0 + 1
    if prev_valid != 0:
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 1)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _paged_recurrent_fast(
    qptr: asc.GlobalAddress,
    kptr: asc.GlobalAddress,
    vptr: asc.GlobalAddress,
    decptr: asc.GlobalAddress,
    betaptr: asc.GlobalAddress,
    sptr: asc.GlobalAddress,
    yptr: asc.GlobalAddress,
    slots: asc.GlobalAddress,
    total_heads: int,
    q_stride: int,
    k_stride: int,
    v_stride: int,
    page_stride: asc.ConstExpr[int],
    slot_stride: asc.ConstExpr[int],
    bf16_page: asc.ConstExpr[bool],
):
    # Operate directly on vLLM's [H, V, K] page layout with K=128 contiguous,
    # avoiding all 4096-element gather transposes and index-table DMA.
    # UB layout (145408 B for BF16 pages, 112640 B for FP32 pages):
    #   [0..104576 B) fp32: s_banks(16384 = 128x128), work(8192), qv..ov(24576..25088),
    #                       kv_mem..brc(25088..26144)
    #   bf16[52288..]: raw ([0..384) Q/K/V, [384..512) out, [512..528) beta, [1024..17408) BF16 state).
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 145408 if bf16_page else 112640)
    s_banks = buf.get(asc.float32)
    work = s_banks[16384:]
    qv = s_banks[24576:]
    kv = s_banks[24704:]
    vv = s_banks[24832:]
    ov = s_banks[24960:]
    kv_mem = s_banks[25088:]
    delta = s_banks[25152:]
    dec_v = s_banks[25216:]
    beta_v = s_banks[25232:]
    scratch = s_banks[25248:]
    reduced = s_banks[25376:]
    tmp = s_banks[25504:]
    brc = s_banks[25632:]
    raw = buf.get(asc.bfloat16)[52288:]
    q_g, k_g, v_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    dec_g, beta_g = asc.GlobalTensor(), asc.GlobalTensor()
    s_g, y_g, ids_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids_g.set_global_buffer(slots)
    for vh in asc.range(asc.get_block_idx(), total_heads, asc.get_block_num()):
        batch = vh // 32
        head = vh % 32
        kh = head // 2
        slot = ids_g.get_value(batch * slot_stride).cast(asc.int32)
        y_g.set_global_buffer(yptr + vh * 128)
        if slot < 0:
            asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=64)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            asc.data_copy(y_g, raw, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        else:
            page = sptr
            for _ in asc.static_range(16):
                page = page + slot * (page_stride // 16)
            page = page + slot * (page_stride % 16) + head * 16384
            q_g.set_global_buffer(qptr + batch * q_stride + kh * 128)
            k_g.set_global_buffer(kptr + batch * k_stride + kh * 128)
            v_g.set_global_buffer(vptr + batch * v_stride + head * 128)
            dec_g.set_global_buffer(decptr + (vh // 8) * 8)
            beta_g.set_global_buffer(betaptr + (vh // 16) * 16)
            asc.data_copy(raw, q_g, count=128)
            asc.data_copy(raw[128:], k_g, count=128)
            asc.data_copy(raw[256:], v_g, count=128)
            asc.data_copy(raw[512:], beta_g, count=16)
            asc.data_copy(dec_v, dec_g, count=8)
            s_g.set_global_buffer(page)
            if bf16_page:
                asc.data_copy(raw[1024:], s_g, count=8192)
            else:
                asc.data_copy(s_banks, s_g, count=8192)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            s_g.set_global_buffer(page + 8192)
            if bf16_page:
                asc.data_copy(raw[9216:], s_g, count=8192)
            else:
                asc.data_copy(s_banks[8192:], s_g, count=8192)
            asc.set_flag(asc.HardEvent.MTE2_V, 1)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(qv, raw, asc.RoundMode.CAST_NONE, count=128)
            asc.cast(kv, raw[128:], asc.RoundMode.CAST_NONE, count=128)
            asc.cast(vv, raw[256:], asc.RoundMode.CAST_NONE, count=128)
            asc.cast(beta_v, raw[512:], asc.RoundMode.CAST_NONE, count=16)
            asc.exp(dec_v, dec_v, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _norm128(qv, scratch, reduced, tmp)
            _norm128(kv, scratch, reduced, tmp)
            # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
            asc.muls(qv, qv, 0.08838834764831845, count=128)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            decay_val = dec_v.get_value(head % 8)
            beta_val = beta_v.get_value(head % 16)
            for stripe in asc.static_range(2):
                s_cur = s_banks[stripe * 8192:]
                if stripe == 1:
                    asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                if bf16_page:
                    asc.cast(s_cur, raw[1024 + stripe * 8192:], asc.RoundMode.CAST_NONE, count=8192)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(s_cur, s_cur, decay_val, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _dot64x128(s_cur, kv, work, kv_mem)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.sub(delta, vv[stripe * 64:], kv_mem, count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(delta, delta, beta_val, count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.brcb(brc, delta, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul_add_dst(s_cur, kv, brc, mask=64, repeat_times=64,
                                repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
                asc.mul_add_dst(s_cur[64:], kv[64:], brc, mask=64, repeat_times=64,
                                repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _dot64x128(s_cur, qv, work, ov[stripe * 64:])
                if bf16_page:
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.cast(raw[1024 + stripe * 8192:], s_cur, asc.RoundMode.CAST_RINT, count=8192)
                asc.set_flag(asc.HardEvent.V_MTE3, stripe)
                asc.wait_flag(asc.HardEvent.V_MTE3, stripe)
                s_g.set_global_buffer(page + stripe * 8192)
                if bf16_page:
                    asc.data_copy(s_g, raw[1024 + stripe * 8192:], count=8192)
                else:
                    asc.data_copy(s_g, s_cur, count=8192)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw[384:], ov, asc.RoundMode.CAST_RINT, count=128)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            asc.data_copy(y_g, raw[384:], count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)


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
    if paged:
        total_heads = q.shape[0] * 32
        if state.dtype == torch.bfloat16 and total_heads > 32:
            launch(_paged_recurrent_bf16, min(56, total_heads),
                   (q, k, v, g.contiguous(), beta.contiguous(), state, out, slots), (state.stride(0), slots.stride(0)),
                   dimensions=(total_heads, q.stride(0), k.stride(0), v.stride(0)))
        else:
            launch(_paged_recurrent_fast, min(56, total_heads),
                   (q, k, v, g.contiguous(), beta.contiguous(), state, out, slots),
                   (state.stride(0), slots.stride(0), state.dtype == torch.bfloat16),
                   dimensions=(total_heads, q.stride(0), k.stride(0), v.stride(0)))
        return out, new_state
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
    stripes = 1 if len(q) < 4 else (2 if len(q) < 8 else 4)
    launch(rule, q.shape[0] * 128 // stripes, args,
           (span, groups, span.bit_length() - 1, state.stride(0) if paged else 0, slots.stride(0) if paged else 0, paged
            and state.dtype == torch.bfloat16, stripes), dimensions=(q.stride(0), k.stride(0), v.stride(0)))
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
    if (initial_state is not None and 0 < batch <= 64 and use_qk_l2norm_in_kernel and kwargs.get("cu_seqlens") is None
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
