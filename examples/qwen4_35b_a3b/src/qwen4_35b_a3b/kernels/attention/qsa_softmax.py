# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Scaled masked QSA softmax with the 950PR FP32 reduction order."""

import asc
from asc.runtime import config

from ..runtime.launch import launch

_NEGATIVE_INFINITY = float("-inf")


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
    asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(value, value, scale, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if masked and bias.dtype == asc.bfloat16:
        asc.add(raw, raw, scratch.reinterpret_cast(asc.bfloat16), count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if masked and bias.dtype == asc.float32:
        asc.add(value, value, scratch, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _masked_softmax(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress, keys: int, pitch: int,
                    queries: int, first: int, bs: int, hs: int, qs: int, tile: asc.ConstExpr[int],
                    heads: asc.ConstExpr[int], masked: asc.ConstExpr[bool], scale: asc.ConstExpr[float],
                    padded_output: asc.ConstExpr[bool], broadcast_key: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = first + block
    x, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(scores + block * pitch)
    out.set_global_buffer(dst + block * pitch)
    bias.set_global_buffer(mask + (row // (heads * queries) * bs + row // queries % heads * hs + row % queries * qs))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 10 + 2048)
    val = buf.get(asc.float32)
    tmp = val[tile:]
    raw = buf.get(asc.bfloat16)[4 * tile:]
    # The bias is consumed before reductions begin. Reuse their scratch space
    # so a full 16K row and its FP32 partial sums fit on a vector core.
    total = val[5 * tile // 2:]
    _load_tile(x, bias, val, raw, tmp, 0, keys, scale, masked, broadcast_key)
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
        # Fold the tail register into its peer, reduce each register horizontally,
        # and reduce the contiguous vector of partial sums.
        asc.adds(tmp, val, 0.0, count=span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(tmp, val, val[span:], count=keys - span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if span == 64:
            asc.reduce_sum(total, tmp, total[32:], count=64)
        else:
            asc.whole_reduce_sum(total[16:], tmp, mask=64, repeat_time=span // 64, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.reduce_sum(total, total[16:], total[192:], count=span // 64)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(tmp, total.get_value(0), count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(val, val, tmp, count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if padded_output:
        asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=pitch // 2)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=keys)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(out, raw, asc.DataCopyExtParams(1, pitch * 2, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _long_softmax(scores: asc.GlobalAddress, mask: asc.GlobalAddress, dst: asc.GlobalAddress, keys: int, pitch: int,
                  queries: int, first: int, bs: int, hs: int, qs: int, tile: asc.ConstExpr[int],
                  heads: asc.ConstExpr[int], masked: asc.ConstExpr[bool], scale: asc.ConstExpr[float],
                  padded_output: asc.ConstExpr[bool], broadcast_key: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = first + block
    src, bias, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + block * pitch)
    bias.set_global_buffer(mask + (row // (heads * queries) * bs + row // queries % heads * hs + row % queries * qs))
    out.set_global_buffer(dst + block * pitch)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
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


def masked_softmax(scores, mask, scale, valid_keys=None):
    """Fuse score scaling, the optional per-query bias and the FP32 softmax."""
    batch, heads, queries, pitch = scores.shape
    keys = pitch if valid_keys is None else valid_keys
    tile = max(64, 1 << (keys - 1).bit_length())
    rows = scores.view(-1, pitch)
    out = rows.new_empty(rows.shape)
    strides = (0, 0, 0, 0)
    bias = rows
    if mask is not None:
        bias = mask if not mask.ndim or mask.stride(-1) in (0, 1) else mask.contiguous()
        if bias.shape == (batch, 1, queries, keys):
            strides = (bias.stride(0), 0, bias.stride(2), bias.stride(3))
        else:
            strides = bias.expand(batch, heads, queries, keys).stride()
    for first in range(0, rows.size(0), 65535):
        stop = min(first + 65535, rows.size(0))
        launch(_long_softmax if keys > 16384 else _masked_softmax, stop - first,
               (rows[first:stop], bias, out[first:stop]),
               (tile, heads, mask is not None, scale, pitch != keys, strides[-1] == 0),
               dimensions=(keys, pitch, queries, first, *strides[:3]))
    return out.view_as(scores)
