# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Scaled masked QSA softmax with the 950PR FP32 reduction order."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_NEGATIVE_INFINITY = float("-inf")


@asc.jit
def scale_scores(value, raw, count, scale: asc.ConstExpr[float]):
    asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(value, value, scale, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _load_tile(src, bias, value, raw, scratch, offset, count, scale: asc.ConstExpr[float], masked: asc.ConstExpr[bool],
               broadcast_key: asc.ConstExpr[bool]):
    asc.data_copy_pad(raw, src[offset:], asc.DataCopyExtParams(1, count * 2, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.bfloat16))
    if masked:
        addend = scratch.reinterpret_cast(bias.dtype)
        if broadcast_key:
            asc.duplicate(addend, bias.get_value(0), count=count)
        else:
            asc.data_copy_pad(addend, bias[offset:], asc.DataCopyExtParams(1, count * bias.dtype.sizeof(), 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=bias.dtype))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    scale_scores(value, raw, count, scale)
    if masked and bias.dtype == asc.bfloat16:
        asc.add(raw, raw, scratch.reinterpret_cast(asc.bfloat16), count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if masked and bias.dtype == asc.float32:
        asc.add(value, value, scratch, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def normalize_row(val, raw, tmp, total, keys, pitch, tile: asc.ConstExpr[int], padded_output: asc.ConstExpr[bool],
                  causal_tree: asc.ConstExpr[bool] = False):
    asc.reduce_max(total, val, tmp, count=keys)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.adds(val, val, 0.0 - total.get_value(0), count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(val, val, count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if causal_tree:
        # The graph pitch is an upper bound. Reduce each row using its own
        # logical power-of-two tree, including queries crossing a page edge.
        if keys <= 64:
            asc.reduce_sum(total, val, tmp, count=keys)
        for level in asc.static_range(8):
            size = 64 << level
            if size < tile:
                if keys > size and keys <= size * 2:
                    asc.adds(tmp, val, 0., count=size)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.add(tmp, val, val[size:], count=keys - size)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    if size == 64:
                        asc.reduce_sum(total, tmp, total[32:], count=64)
                    else:
                        asc.whole_reduce_sum(total[16:], tmp, mask=64, repeat_time=size // 64, dst_rep_stride=1,
                                             src_blk_stride=1, src_rep_stride=8)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.reduce_sum(total, total[16:], total[192:], count=size // 64)
    elif tile == 64:
        asc.reduce_sum(total, val, tmp, count=keys)
    else:
        span = tile // 2
        if keys <= span:
            asc.reduce_sum(total, val, tmp, count=keys)
        else:
            # Fold the tail register into its peer, reduce each register horizontally,
            # and reduce the contiguous vector of partial sums.
            asc.adds(tmp, val, 0.0, count=span)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(tmp, val, val[span:], count=keys - span)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if span == 64:
                asc.reduce_sum(total, tmp, total[32:], count=64)
            else:
                asc.whole_reduce_sum(total[16:], tmp, mask=64, repeat_time=span // 64, dst_rep_stride=1,
                                     src_blk_stride=1, src_rep_stride=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.reduce_sum(total, total[16:], total[192:], count=span // 64)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(tmp, total.get_value(0), count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(val, val, tmp, count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if padded_output:
        # The following cast fills the live keys. Clear only the aligned BF16 tail.
        first = keys // 16 * 16
        if pitch > first:
            asc.duplicate(raw[first:].reinterpret_cast(asc.int16), 0, count=pitch - first)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=keys)


@asc.jit
def softmax_row(x, bias, out, val, raw, keys, pitch, tile: asc.ConstExpr[int], masked: asc.ConstExpr[bool],
                scale: asc.ConstExpr[float], padded_output: asc.ConstExpr[bool], broadcast_key: asc.ConstExpr[bool],
                causal_tree: asc.ConstExpr[bool] = False):
    tmp = val[tile:]
    # The bias is consumed before reductions begin. Reuse their scratch space
    # so a full 16K row and its FP32 partial sums fit on a vector core.
    total = val[5 * tile // 2:]
    _load_tile(x, bias, val, raw, tmp, 0, keys, scale, masked, broadcast_key)
    normalize_row(val, raw, tmp, total, keys, pitch, tile, padded_output, causal_tree)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(out, raw, asc.DataCopyExtParams(1, pitch * 2, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _masked_softmax(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress,
                    lengths: asc.GlobalAddress, keys_scalar: int, pitch: int, queries: int, first: int, bs: int,
                    hs: int, qs: int, tile: asc.ConstExpr[int], heads: asc.ConstExpr[int], masked: asc.ConstExpr[bool],
                    scale: asc.ConstExpr[float], padded_output: asc.ConstExpr[bool], broadcast_key: asc.ConstExpr[bool],
                    varlen: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = first + block
    keys = keys_scalar
    if varlen:
        lens = asc.GlobalTensor()
        lens.set_global_buffer(lengths)
        keys = lens.get_value(row // (heads * queries))
    x, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(scores + block * pitch)
    out.set_global_buffer(dst + block * pitch)
    bias.set_global_buffer(mask + (row // (heads * queries) * bs + row // queries % heads * hs + row % queries * qs))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*10 + 2048 B): fp32 val/tmp (8*tile B), bf16 raw at [4*tile..] (2*tile B), 2048 B reduction stat.
    pipe.init_buffer(buf, tile * 10 + 2048)
    softmax_row(x, bias, out, buf.get(asc.float32),
                buf.get(asc.bfloat16)[4 * tile:], keys, pitch, tile, masked, scale, padded_output, broadcast_key,
                varlen)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _long_softmax(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress, keys: int, pitch: int,
                  queries: int, first: int, bs: int, hs: int, qs: int, heads: asc.ConstExpr[int],
                  masked: asc.ConstExpr[bool], scale: asc.ConstExpr[float], padded_output: asc.ConstExpr[bool],
                  broadcast_key: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = first + block
    src, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + block * pitch)
    bias.set_global_buffer(mask + (row // (heads * queries) * bs + row // queries % heads * hs + row % queries * qs))
    out.set_global_buffer(dst + block * pitch)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (25600 B; 2048-key streaming tiles): fp32 value/scratch (2x2048) + stat (128), bf16 raw at [8448:].
    pipe.init_buffer(buf, 25600)
    value = buf.get(asc.float32)
    scratch, stat = value[2048:], value[4096:]
    raw = buf.get(asc.bfloat16)[8448:]
    # The full row can exceed UB capacity. Find its global maximum and denominator
    # before writing each normalized tile in physical key order.
    maximum = block.cast(asc.float32) * 0. + _NEGATIVE_INFINITY
    denom = block.cast(asc.float32) * 0.
    for stage in asc.static_range(3):
        for col in asc.range(0, keys, 2048):
            n = (keys - col).min(2048)
            _load_tile(src, bias, value, raw, scratch, col, n, scale, masked, broadcast_key)
            if stage == 0:
                asc.reduce_max(stat, value, scratch, count=n)
                asc.set_flag(asc.HardEvent.V_S, 0)
                asc.wait_flag(asc.HardEvent.V_S, 0)
                maximum = stat.get_value(0).max(maximum)
            else:
                asc.adds(value, value, 0. - maximum, count=n)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(value, value, count=n)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                if stage == 1:
                    asc.reduce_sum(stat, value, scratch, count=n)
                    asc.set_flag(asc.HardEvent.V_S, 0)
                    asc.wait_flag(asc.HardEvent.V_S, 0)
                    denom = denom + stat.get_value(0)
                else:
                    asc.duplicate(scratch, denom, count=n)
                    if padded_output:
                        asc.duplicate(raw.reinterpret_cast(asc.int16), 0, count=2048)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.div(value, value, scratch, count=n)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=n)
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy_pad(out[col:], raw, asc.DataCopyExtParams(1, (pitch - col).min(2048) * 2, 0, 0, 0))
                    asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _masked_softmax_persistent(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress,
                               total_rows: int, keys: int, pitch: int, queries: int, first: int, bs: int, hs: int,
                               qs: int, tile: asc.ConstExpr[int], heads: asc.ConstExpr[int],
                               scale: asc.ConstExpr[float], padded_output: asc.ConstExpr[bool]):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*20 + 2048 B): fp32 val/tmp (2*tile = 8*tile B), total (512 fp32 = 2048 B: [16:] partial sums,
    # [192:] scratch); bf16[4*tile+512..]: ping-pong raw_in/mask_in/raw_out (6*tile bf16 = 12*tile B).
    pipe.init_buffer(buf, tile * 20 + 2048)
    val = buf.get(asc.float32)
    tmp = val[tile:]
    total = tmp[tile:]
    raw_in = buf.get(asc.bfloat16)[4 * tile + 512:]
    mask_in = raw_in[2 * tile:]
    raw_out = mask_in[2 * tile:]

    x, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (total_rows - bid).ceildiv(bnum) if total_rows > bid else bid * 0
    for it in asc.range(n_it):
        local_row = bid + it * bnum
        row = first + local_row
        bank = it % 2
        off = bank * tile
        x.set_global_buffer(scores + local_row * pitch)
        bias.set_global_buffer(mask + (row //
                                       (heads * queries) * bs + row // queries % heads * hs + row % queries * qs))
        out.set_global_buffer(dst + local_row * pitch)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        asc.data_copy_pad(raw_in[off:], x, asc.DataCopyExtParams(1, keys * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.data_copy_pad(mask_in[off:], bias, asc.DataCopyExtParams(1, keys * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        asc.cast(val, raw_in[off:], asc.RoundMode.CAST_NONE, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(val, val, scale, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_in[off:], val, asc.RoundMode.CAST_RINT, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(raw_in[off:], raw_in[off:], mask_in[off:], count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(val, raw_in[off:], asc.RoundMode.CAST_NONE, count=keys)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        asc.reduce_max(total, val, tmp, count=keys)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.adds(val, val, 0.0 - total.get_value(0), count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(val, val, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if tile == 64:
            asc.reduce_sum(total, val, tmp, count=keys)
        else:
            span = tile // 2
            if keys <= span:
                asc.reduce_sum(total, val, tmp, count=keys)
            else:
                asc.adds(tmp, val, 0.0, count=span)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(tmp, val, val[span:], count=keys - span)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                if span == 64:
                    asc.reduce_sum(total, tmp, total[32:], count=64)
                else:
                    asc.whole_reduce_sum(total[16:], tmp, mask=64, repeat_time=span // 64, dst_rep_stride=1,
                                         src_blk_stride=1, src_rep_stride=8)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.reduce_sum(total, total[16:], total[192:], count=span // 64)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.duplicate(tmp, total.get_value(0), count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(val, val, tmp, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        if padded_output:
            first_pad = keys // 16 * 16
            if pitch > first_pad:
                asc.duplicate(raw_out[off + first_pad:].reinterpret_cast(asc.int16), 0, count=pitch - first_pad)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[off:], val, asc.RoundMode.CAST_RINT, count=keys)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy_pad(out, raw_out[off:], asc.DataCopyExtParams(1, pitch * 2, 0, 0, 0))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _masked_softmax_shared_mask(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress, batch: int,
                                queries: int, keys: int, pitch: int, bs: int, qs: int, tile: asc.ConstExpr[int],
                                heads: asc.ConstExpr[int], h_per_job: asc.ConstExpr[int], scale: asc.ConstExpr[float],
                                padded_output: asc.ConstExpr[bool]):
    """Load shared per-query BF16 mask once per head-group and prefetch next head before V_S stalls."""
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*18 + 2048 B): fp32 val/tmp/total (8*tile + 2048 B); bf16[4*tile+512..]:
    # shared mask_ub (tile), ping-pong raw_in (2*tile), ping-pong raw_out (2*tile) = 5*tile bf16 (10*tile B).
    pipe.init_buffer(buf, tile * 18 + 2048)
    val = buf.get(asc.float32)
    tmp = val[tile:]
    total = tmp[tile:]
    mask_ub = buf.get(asc.bfloat16)[4 * tile + 512:]
    raw_in = mask_ub[tile:]
    raw_out = raw_in[2 * tile:]

    x, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_hg = heads // h_per_job
    total_jobs = batch * queries * n_hg
    n_j = (total_jobs - bid).ceildiv(bnum) if total_jobs > bid else bid * 0
    for ji in asc.range(n_j):
        job = bid + ji * bnum
        hg = job % n_hg
        bq = job // n_hg
        b_idx = bq // queries
        q_idx = bq % queries
        h0 = hg * h_per_job
        bias.set_global_buffer(mask + b_idx * bs + q_idx * qs)
        if ji > 0:
            asc.wait_flag(asc.HardEvent.V_MTE2, 2)
        asc.data_copy_pad(mask_ub, bias, asc.DataCopyExtParams(1, keys * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        x.set_global_buffer(scores + ((b_idx * heads + h0) * queries + q_idx) * pitch)
        if ji > 0:
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        asc.data_copy_pad(raw_in, x, asc.DataCopyExtParams(1, keys * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)

        for dh in asc.static_range(h_per_job):
            bank = dh % 2
            off = bank * tile
            asc.wait_flag(asc.HardEvent.MTE2_V, bank)
            if dh + 1 < h_per_job:
                nb = 1 - bank
                if ji > 0 or dh >= 1:
                    asc.wait_flag(asc.HardEvent.V_MTE2, nb)
                x.set_global_buffer(scores + ((b_idx * heads + h0 + dh + 1) * queries + q_idx) * pitch)
                asc.data_copy_pad(raw_in[nb * tile:], x, asc.DataCopyExtParams(1, keys * 2, 0, 0, 0),
                                  asc.DataCopyPadExtParams(dtype=asc.bfloat16))
                asc.set_flag(asc.HardEvent.MTE2_V, nb)

            asc.cast(val, raw_in[off:], asc.RoundMode.CAST_NONE, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(val, val, scale, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw_in[off:], val, asc.RoundMode.CAST_RINT, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(raw_in[off:], raw_in[off:], mask_ub, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(val, raw_in[off:], asc.RoundMode.CAST_NONE, count=keys)
            if (dh + 2 < h_per_job) or (ji + 1 < n_j):
                asc.set_flag(asc.HardEvent.V_MTE2, bank)
            if dh + 1 == h_per_job and ji + 1 < n_j:
                asc.set_flag(asc.HardEvent.V_MTE2, 2)
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            asc.reduce_max(total, val, tmp, count=keys)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            asc.adds(val, val, 0.0 - total.get_value(0), count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(val, val, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            span = tile // 2
            if keys <= span:
                asc.reduce_sum(total, val, tmp, count=keys)
            else:
                asc.adds(tmp, val, 0.0, count=span)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(tmp, val, val[span:], count=keys - span)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(total[16:], tmp, mask=64, repeat_time=span // 64, dst_rep_stride=1,
                                     src_blk_stride=1, src_rep_stride=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.reduce_sum(total, total[16:], total[192:], count=span // 64)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            asc.duplicate(tmp, total.get_value(0), count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(val, val, tmp, count=keys)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if ji > 0 or dh >= 2:
                asc.wait_flag(asc.HardEvent.MTE3_V, bank)
            if padded_output:
                first_pad = keys // 16 * 16
                if pitch > first_pad:
                    asc.duplicate(raw_out[off + first_pad:].reinterpret_cast(asc.int16), 0, count=pitch - first_pad)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw_out[off:], val, asc.RoundMode.CAST_RINT, count=keys)
            asc.set_flag(asc.HardEvent.V_MTE3, bank)
            asc.wait_flag(asc.HardEvent.V_MTE3, bank)
            out.set_global_buffer(dst + ((b_idx * heads + h0 + dh) * queries + q_idx) * pitch)
            asc.data_copy_pad(out, raw_out[off:], asc.DataCopyExtParams(1, pitch * 2, 0, 0, 0))
            if (dh + 2 < h_per_job) or (ji + 1 < n_j):
                asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def masked_softmax(scores, mask, scale, valid_keys=None, *, inplace=False, max_keys=None):
    """Fuse score scaling, the optional per-query bias and the FP32 softmax."""
    batch, heads, queries, pitch = scores.shape
    varlen = isinstance(valid_keys, torch.Tensor)
    keys = int(max_keys) if varlen else (pitch if valid_keys is None else int(valid_keys))
    tile = max(64, 1 << (keys - 1).bit_length())
    rows = scores.view(-1, pitch)
    out = rows if inplace else rows.new_empty(rows.shape)
    strides = (0, 0, 0, 0)
    bias = rows
    if mask is not None:
        bias = mask if not mask.ndim or mask.stride(-1) in (0, 1) else mask.contiguous()
        if bias.shape == (batch, 1, queries, keys):
            strides = (bias.stride(0), 0, bias.stride(2), bias.stride(3))
        else:
            strides = bias.expand(batch, heads, queries, keys).stride()
    fast_bf16 = (not varlen and mask is not None and bias.dtype == torch.bfloat16 and strides[-1] != 0
                 and 1024 <= keys <= 8192 and rows.size(0) >= 64)
    if (fast_bf16 and strides[1] == 0 and heads == 16 and scores.numel() < (1 << 31) and bias.numel() < (1 << 31)):
        h_per_job = 8
        jobs = batch * queries * (heads // h_per_job)
        launch(_masked_softmax_shared_mask, min(56, jobs), (rows, bias, out),
               (tile, heads, h_per_job, scale, pitch != keys),
               dimensions=(batch, queries, keys, pitch, strides[0], strides[2]))
        return out.view_as(scores)
    for first in range(0, rows.size(0), 65535):
        stop = min(first + 65535, rows.size(0))
        if keys > 16384:
            if varlen:
                raise ValueError("Variable-length masked_softmax supports at most 16384 keys")
            launch(_long_softmax, stop - first, (rows[first:stop], bias, out[first:stop]),
                   (heads, mask is not None, scale, pitch != keys, strides[-1] == 0),
                   dimensions=(keys, pitch, queries, first, *strides[:3]))
        elif fast_bf16:
            count = stop - first
            launch(_masked_softmax_persistent, min(56, count), (rows[first:stop], bias, out[first:stop]),
                   (tile, heads, scale, pitch != keys), dimensions=(count, keys, pitch, queries, first, *strides[:3]))
        else:
            lengths_t = valid_keys if varlen else rows
            launch(_masked_softmax, stop - first, (rows[first:stop], bias, out[first:stop], lengths_t),
                   (tile, heads, mask is not None, scale, varlen or pitch != keys, strides[-1] == 0, varlen),
                   dimensions=(keys, pitch, queries, first, *strides[:3]))
    return out.view_as(scores)
