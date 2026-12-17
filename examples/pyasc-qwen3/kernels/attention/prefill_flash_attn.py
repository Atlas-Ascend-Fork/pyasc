# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Page-aligned online softmax tiles over a page-major 4:1 grouped KV cache."""

import asc
import asc.runtime.config as config


@asc.jit
def event(kind: asc.ConstExpr):
    asc.set_flag(kind, 0)
    asc.wait_flag(kind, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def tiled_partial(query: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                  pages: asc.GlobalAddress, owners: asc.GlobalAddress, ends: asc.GlobalAddress,
                  partial: asc.GlobalAddress, page_size: asc.ConstExpr[int], stride: int, splits: asc.ConstExpr[int],
                  tile: asc.ConstExpr[int]):
    lane = asc.get_block_idx()
    row = lane // (8 * splits)
    group = lane // splits % 8
    split = lane % splits
    q, k, v = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    owner, table, end, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    owner.set_global_buffer(owners)
    table.set_global_buffer(pages + owner.get_value(row) * stride)
    end.set_global_buffer(ends)
    dst.set_global_buffer(partial + lane * 544)
    q.set_global_buffer(query + (row * 8 + group) * 512)
    k.set_global_buffer(keys)
    v.set_global_buffer(values)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8192 + 2112 * tile)
    x = buf.get(asc.float32)
    acc = x[512:]
    kk = acc[512:]
    vv = kk[tile * 128:]
    prod = vv[tile * 128:]
    scores = prod[tile * 128:]
    scales = scores[tile:]
    reduced = scales[tile * 8:]
    scratch = reduced[16:]
    state = scratch[128:]
    factors = state[16:]
    raw = buf.get(q.dtype)[4096 + 800 * tile:]
    asc.data_copy(raw, q, count=512)
    event(asc.HardEvent.MTE2_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=512)
    asc.duplicate(acc, 0.0, count=512)
    asc.duplicate(state, -1e30, count=8)
    asc.duplicate(state[8:], 0.0, count=8)
    event(asc.HardEvent.V_MTE2)
    length = end.get_value(row)
    tiles = (length + tile - 1) // tile
    for block in asc.range(tiles * split // splits, tiles * (split + 1) // splits):
        start = block * tile
        pos = table.get_value(start // page_size) * page_size + start % page_size
        off = (pos * 8 + group) * 128
        gather = asc.DataCopyParams(tile, 8, 56, 0)
        asc.data_copy(raw, k[off:], repeat_params=gather)
        asc.data_copy(raw[tile * 128:], v[off:], repeat_params=gather)
        event(asc.HardEvent.MTE2_V)
        asc.cast(kk, raw, asc.RoundMode.CAST_NONE, count=tile * 128)
        asc.cast(vv, raw[tile * 128:], asc.RoundMode.CAST_NONE, count=tile * 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        valid = length - start
        if valid < tile:
            asc.duplicate(vv[valid * 128:], 0.0, count=(tile - valid) * 128)
        for h in asc.static_range(4):
            for j in asc.static_range(2):
                asc.mul(prod[j * 64:], kk[j * 64:], x[h * 128 + j * 64:], 64, tile,
                        asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(prod, prod, prod[64:], 64, tile, asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(scores, prod, mask=64, repeat_time=tile, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=16)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(scores, scores, 0.08838834764831845, count=tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if valid < tile:
                event(asc.HardEvent.V_S)
                for tail in asc.range(valid, tile):
                    scores.set_value(tail, -1e30)
                event(asc.HardEvent.S_V)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_max(reduced, scores, mask=tile, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
            event(asc.HardEvent.V_S)
            high = reduced.get_value(0)
            old = state.get_value(h)
            if old > high:
                high = old
            factors.set_value(0, old - high)
            event(asc.HardEvent.S_V)
            asc.exp(factors, factors, count=8)
            asc.adds(scores, scores, 0.0 - high, count=tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(scores, scores, count=tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(reduced, scores, mask=tile, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.brcb(scales, scores, tile // 8, asc.BrcbRepeatParams(1, 8))
            event(asc.HardEvent.V_S)
            alpha = factors.get_value(0)
            state.set_value(h, high)
            state.set_value(8 + h, state.get_value(8 + h) * alpha + reduced.get_value(0))
            for j in asc.static_range(2):
                asc.mul(prod[j * 64:], vv[j * 64:], scales, 64, tile, asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
            asc.muls(acc[h * 128:], acc[h * 128:], alpha, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if tile == 64:
                asc.add(prod, prod, prod[4096:], count=4096)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(prod, prod, prod[2048:], count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            for j in asc.static_range(4):
                width = 1024 >> j
                asc.add(prod, prod, prod[width:], count=width)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(acc[h * 128:], acc[h * 128:], prod, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        event(asc.HardEvent.V_MTE2)
    for h in asc.static_range(4):
        event(asc.HardEvent.V_MTE3)
        asc.data_copy(dst[h * 136:], acc[h * 128:], count=128)
        factors.set_value(0, state.get_value(h))
        factors.set_value(1, state.get_value(8 + h))
        event(asc.HardEvent.S_MTE3)
        asc.data_copy(dst[h * 136 + 128:], factors, count=8)
        event(asc.HardEvent.MTE3_S)
