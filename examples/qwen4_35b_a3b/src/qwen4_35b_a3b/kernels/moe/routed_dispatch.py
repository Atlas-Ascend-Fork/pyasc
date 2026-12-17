# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stable eight-way token dispatch for the 256 Qwen4 experts."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _histogram(
    ids: asc.GlobalAddress,
    ranks: asc.GlobalAddress,
    hist: asc.GlobalAddress,
    ends_ptr: asc.GlobalAddress,
    tail: asc.ConstExpr[int],
):
    tile = asc.get_block_idx()
    src, rank_out, count_out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ids + tile * 256)
    rank_out.set_global_buffer(ranks + tile * 256)
    count_out.set_global_buffer(hist + tile * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (4096 B): 256 i64 selected routes (2048 B) + 256 i32 within-tile ranks + 256 i32 expert counts.
    pipe.init_buffer(buf, 4096)
    selected = buf.get(asc.int64)
    rank = buf.get(asc.int32)[512:]
    counts = rank[256:]
    # Record the number of tiles once, keeping the scan independent of the input length.
    if tile == 0:
        ends = asc.GlobalTensor()
        ends.set_global_buffer(ends_ptr)
        ends.set_value(256, asc.get_block_num())
    length = tile * 0 + 256
    if tail and tile == asc.get_block_num() - 1:
        length = tile * 0 + tail
    asc.data_copy(selected, src, count=length)
    asc.duplicate(counts, 0, count=256)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for route in asc.range(length):
        expert = selected.get_value(route).cast(asc.int32)
        preceding = counts.get_value(expert)
        rank.set_value(route, preceding)
        counts.set_value(expert, preceding + 1)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(count_out, counts, count=256)
    asc.data_copy(rank_out, rank, count=length)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scan(hist: asc.GlobalAddress, prefix: asc.GlobalAddress, ends: asc.GlobalAddress):
    src, dst, counts = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(hist)
    dst.set_global_buffer(prefix)
    counts.set_global_buffer(ends)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2048 B): 256 i32 running prefix sums (accum) + 256 i32 per-tile histogram (chunk).
    pipe.init_buffer(buf, 2048)
    accum = buf.get(asc.int32)
    chunk = accum[256:]
    asc.duplicate(accum, 0, count=256)
    # First scan each expert across tiles, then scan totals across experts.
    for tile in asc.range(counts.get_value(256)):
        asc.data_copy(chunk, src[tile * 256:], count=256)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dst[tile * 256:], accum, count=256)
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.add(accum, accum, chunk, count=256)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    row = asc.get_block_idx()
    for expert in asc.range(256):
        row = row + accum.get_value(expert)
        chunk.set_value(expert, row)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(counts, chunk, count=256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _dispatch_rows(
    x: asc.GlobalAddress,
    ids: asc.GlobalAddress,
    local: asc.GlobalAddress,
    prefix: asc.GlobalAddress,
    desc: asc.GlobalAddress,
    packed: asc.GlobalAddress,
    order: asc.GlobalAddress,
    width: asc.ConstExpr[int],
):
    token = asc.get_block_idx()
    src, selected, rank, base, ends, dst, inverse = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    src.set_global_buffer(x + token * width)
    selected.set_global_buffer(ids + token * 8)
    rank.set_global_buffer(local + token * 8)
    base.set_global_buffer(prefix + (token // 32) * 256)
    ends.set_global_buffer(desc)
    dst.set_global_buffer(packed)
    inverse.set_global_buffer(order + token * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (width*2 + 128 B): raw bf16 token row (2*w B) + 8 i64 slots + 8 i32 ranks + 8 i32 assigned rows.
    pipe.init_buffer(buf, width * 2 + 128)
    raw = buf.get(asc.bfloat16)
    slots = buf.get(asc.int64)[width // 4:]
    offsets = buf.get(asc.int32)[width // 2 + 16:]
    assigned = offsets[8:]
    asc.data_copy(raw, src, count=width)
    asc.data_copy(slots, selected, count=8)
    asc.data_copy(offsets, rank, count=8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    for i in asc.range(8):
        expert = slots.get_value(i).cast(asc.int32)
        row = base.get_value(expert) + offsets.get_value(i)
        if expert > 0:
            row = row + ends.get_value(expert - 1)
        assigned.set_value(i, row)
        asc.data_copy(dst[row * width:], raw, count=width)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(inverse, assigned, count=8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _dispatch_rows_persistent(
    x: asc.GlobalAddress,
    ids: asc.GlobalAddress,
    local: asc.GlobalAddress,
    prefix: asc.GlobalAddress,
    desc: asc.GlobalAddress,
    packed: asc.GlobalAddress,
    order: asc.GlobalAddress,
    tokens: int,
    width: asc.ConstExpr[int],
):
    src, selected, rank, base, ends, dst, inverse = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    ends.set_global_buffer(desc)
    dst.set_global_buffer(packed)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (width*4 + 3072 B): ping-pong raw(2*width bf16 = 4*width B), ends_ub(256 i32),
    # prefix_ub(256 i32), ping-pong slots(16 i64), ping-pong offsets(16 i32) & assigned(16 i32).
    pipe.init_buffer(buf, width * 4 + 3072)
    raw = buf.get(asc.bfloat16)
    ends_ub = buf.get(asc.int32)[width:]
    prefix_ub = ends_ub[256:]
    slots = buf.get(asc.int64)[width // 2 + 256:]
    offsets = buf.get(asc.int32)[width + 512 + 32:]
    assigned = offsets[16:]

    asc.data_copy(ends_ub, ends, count=256)
    asc.set_flag(asc.HardEvent.MTE2_S, 2)
    asc.wait_flag(asc.HardEvent.MTE2_S, 2)

    n_tiles = tokens.ceildiv(32)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    for tile in asc.range(bid, n_tiles, bnum):
        base.set_global_buffer(prefix + tile * 256)
        asc.data_copy(prefix_ub, base, count=256)
        asc.set_flag(asc.HardEvent.MTE2_S, 3)
        asc.wait_flag(asc.HardEvent.MTE2_S, 3)
        t0 = tile * 32
        t_cnt = (tokens - t0).min(32)
        for loc in asc.range(t_cnt):
            token = t0 + loc
            bank = loc % 2
            ro = bank * width
            co = bank * 8
            src.set_global_buffer(x + token * width)
            selected.set_global_buffer(ids + token * 8)
            rank.set_global_buffer(local + token * 8)
            inverse.set_global_buffer(order + token * 8)
            if loc >= 2:
                asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)
                asc.wait_flag(asc.HardEvent.S_MTE2, bank)
                asc.wait_flag(asc.HardEvent.MTE3_S, bank)
            asc.data_copy(raw[ro:], src, count=width)
            asc.data_copy(slots[co:], selected, count=8)
            asc.data_copy(offsets[co:], rank, count=8)
            asc.set_flag(asc.HardEvent.MTE2_S, bank)
            asc.wait_flag(asc.HardEvent.MTE2_S, bank)
            asc.set_flag(asc.HardEvent.MTE2_MTE3, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, bank)
            for i in asc.static_range(8):
                expert = slots.get_value(co + i).cast(asc.int32)
                row = prefix_ub.get_value(expert) + offsets.get_value(co + i)
                if expert > 0:
                    row = row + ends_ub.get_value(expert - 1)
                assigned.set_value(co + i, row)
                asc.data_copy(dst[row * width:], raw[ro:], count=width)
            if loc + 2 < t_cnt:
                asc.set_flag(asc.HardEvent.S_MTE2, bank)
            asc.set_flag(asc.HardEvent.S_MTE3, bank)
            asc.wait_flag(asc.HardEvent.S_MTE3, bank)
            asc.data_copy(inverse, assigned[co:], count=8)
            if loc + 2 < t_cnt:
                asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE3_S, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def dispatch(x, ids):
    routes = ids.numel()
    tiles = (routes + 255) // 256
    histogram = torch.empty((tiles, 256), device=x.device, dtype=torch.int32)
    ranks = histogram.new_empty(routes)
    prefix = torch.empty_like(histogram)
    # The first 256 entries are inclusive expert ends. The last holds the tile count.
    ends = histogram.new_empty(257)
    inverse = histogram.new_empty(routes)
    packed = x.new_empty((routes, x.size(-1)))
    launch(_histogram, tiles, (ids, ranks, histogram, ends), (routes % 256, ))
    launch(_scan, 1, (histogram, prefix, ends), ())
    if len(x) >= 112 and x.size(-1) % 16 == 0 and packed.numel() < (1 << 31):
        launch(_dispatch_rows_persistent, min(56, (len(x) + 31) // 32), (x, ids, ranks, prefix, ends, packed, inverse),
               (x.size(-1), ), dimensions=(len(x), ))
    else:
        launch(_dispatch_rows, len(x), (x, ids, ranks, prefix, ends, packed, inverse), (x.size(-1), ))
    return packed, inverse, ends
