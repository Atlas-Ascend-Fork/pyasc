# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Find a nucleus boundary from the largest 32 scores while retaining every tie at top-k."""

import asc
from asc.runtime import config

from ..runtime.launch import launch

_MASKED = -float("inf")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _count_equal(scores: asc.GlobalAddress, ranks: asc.GlobalAddress, mapping: asc.GlobalAddress,
                 top_k: asc.GlobalAddress, counts: asc.GlobalAddress, width: int, tiles: int, kth: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 1024
    n = (width - start).min(1024)
    src, thresholds, slots, ks, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    src.set_global_buffer(scores + row * width + start)
    out.set_global_buffer(counts + job)
    if kth:
        slots.set_global_buffer(mapping)
        ks.set_global_buffer(top_k)
        slot = slots.get_value(row).cast(asc.int32)
        thresholds.set_global_buffer(ranks + (row * 32 + ks.get_value(slot).cast(asc.int32) - 1))
    else:
        thresholds.set_global_buffer(ranks + row * 2)
    cutoff = thresholds.get_value(0)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16640 B; 1024-vocab tile): fp32 x/bound/zero/total(4x1024 = 16384 B) + u8 flags[16384:] (256 B).
    pipe.init_buffer(buf, 16640)
    x = buf.get(asc.float32)
    bound, zero, total = x[1024:], x[2048:], x[3072:]
    flags = buf.get(asc.uint8)[16384:]
    asc.data_copy_pad(x, src, asc.DataCopyExtParams(1, n * 4, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.duplicate(bound, cutoff, count=1024)
    asc.duplicate(zero, 0.0, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(flags, x, bound, asc.CMPMODE.EQ, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(bound, 1.0, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(x, flags, bound, zero, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(total, x, bound, count=n)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(out, total, asc.DataCopyExtParams(1, 4, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _compact_nucleus(ranks: asc.GlobalAddress, counts: asc.GlobalAddress, mapping: asc.GlobalAddress,
                     ks: asc.GlobalAddress, ps: asc.GlobalAddress, min_ps: asc.GlobalAddress, cuts: asc.GlobalAddress,
                     tiles: int):
    row = asc.get_block_idx()
    best, ties, slots, k, p, minimum, out = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                             asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                             asc.GlobalTensor())
    best.set_global_buffer(ranks + row * 32)
    ties.set_global_buffer(counts + row * tiles)
    slots.set_global_buffer(mapping)
    slot = slots.get_value(row).cast(asc.int32)
    k.set_global_buffer(ks + slot)
    p.set_global_buffer(ps + slot)
    minimum.set_global_buffer(min_ps + slot)
    out.set_global_buffer(cuts + row * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B = 2048 fp32): top-32 x(64), weights(64), tie counts numbers(640), scratch(640), result.
    pipe.init_buffer(buf, 8192)
    x = buf.get(asc.float32)
    weights, numbers, scratch, result = x[64:], x[128:], x[768:], x[1408:]
    asc.data_copy(x, best, count=32)
    asc.data_copy_pad(numbers, ties, asc.DataCopyExtParams(1, tiles * 4, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.reduce_sum(result, numbers, scratch, count=tiles)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    size = k.get_value(0).cast(asc.int32)
    floor = x.get_value(size - 1)
    cut = floor
    drop = row * 0
    high = x.get_value(0)
    prob = p.get_value(0)
    min_p = minimum.get_value(0)
    if high > _MASKED and (prob < 1.0 or min_p > 0.0):
        asc.adds(weights, x, 0.0 - high, count=32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(weights, weights, count=32)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        # Count the kth score once with its full vocabulary multiplicity.
        count = result.get_value(0)
        volumes = numbers
        for j in asc.range(size):
            w = weights.get_value(j)
            copies = 1.0 - (x.get_value(j) == floor).cast(asc.int32).cast(asc.float32)
            if j == size - 1:
                copies = count
            volumes.set_value(j, w * copies * (w >= min_p).cast(asc.int32).cast(asc.float32))
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.reduce_sum(result, volumes, scratch, count=size)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        target = (1.0 - prob) * result.get_value(0)
        prefix = high * 0.0
        selected = row * 0 - 1
        for j in asc.range(size):
            i = size - 1 - j
            volume = volumes.get_value(i)
            if selected < 0 and prefix + volume > target:
                selected = i
                if i == size - 1:
                    drop = ((target - prefix) / weights.get_value(i)).cast(
                        asc.int32).max(0).min(count.cast(asc.int32) - 1)
            prefix += volume
        selected = selected.max(0)
        cut = x.get_value(selected)
        if cut > floor:
            for i in asc.range(selected + 1, size):
                drop += (x.get_value(i) == cut).cast(asc.int32)
    result.set_value(0, cut)
    result.reinterpret_cast(asc.int32).set_value(1, drop)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(out, result, asc.DataCopyExtParams(1, 8, 0, 0, 0))


def compact_cutoff(scores, mapping, k, p, min_p, labels, rank_tiles):
    rows, width = scores.shape
    tiles = (width + 1023) // 1024
    ranks = scores
    while True:
        span = ranks.size(1)
        groups = (span + 1023) // 1024
        reduced = scores.new_empty((rows, groups * 32))
        launch(rank_tiles, rows * groups, (ranks, labels, reduced), (True, ), dimensions=(span, groups))
        ranks = reduced
        if groups == 1:
            break
    counts = scores.new_empty((rows, tiles))
    cuts = scores.new_empty((rows, 2))
    launch(_count_equal, rows * tiles, (scores, ranks, mapping, k, counts), (True, ), dimensions=(width, tiles))
    launch(_compact_nucleus, rows, (ranks, counts, mapping, k, p, min_p, cuts), (), dimensions=(tiles, ))
    launch(_count_equal, rows * tiles, (scores, cuts, mapping, k, counts), (False, ), dimensions=(width, tiles))
    return cuts, counts
