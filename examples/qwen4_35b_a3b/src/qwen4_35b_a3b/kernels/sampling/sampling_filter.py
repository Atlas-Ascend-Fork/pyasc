# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stable vocabulary ordering and cutoff selection for top-k and nucleus sampling."""
from functools import lru_cache
import asc
import torch
from asc.runtime import config
from ..runtime.launch import launch

_MASKED = -float("inf")


@lru_cache(maxsize=8)
def _labels(device):
    return torch.arange(1024, dtype=torch.int32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rank_tiles(scores: asc.GlobalAddress, labels: asc.GlobalAddress, sorted_pairs: asc.GlobalAddress, width: int,
                tiles: int, compact: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 1024
    n = (width - start).max(0).min(1024)
    src, ix, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * width + start)
    ix.set_global_buffer(labels)
    dst.set_global_buffer(sorted_pairs + job * (32 if compact else 2048))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (40960 B = 10240 words; 1024-vocab sort tile): fp32 x(1024), i32 ids(1024), fp32 pairs(2048)/tmp(6144).
    pipe.init_buffer(buf, 40960)
    x = buf.get(asc.float32)
    ids, pairs, tmp = x[1024:].reinterpret_cast(asc.int32), x[2048:], x[4096:]
    asc.data_copy(ids, ix, count=1024)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.adds(ids, ids, start, count=1024)
    asc.duplicate(x, _MASKED, count=1024)
    if n > 0:
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        asc.data_copy_pad(x, src, asc.DataCopyExtParams(1, n * 4, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        if not compact:
            asc.muls(x, x, -1.0, count=n)
        if n % 8:
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            for i in asc.range(n, n.ceildiv(8) * 8):
                x.set_value(i, _MASKED)
            asc.set_flag(asc.HardEvent.S_V, 0)
            asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sort(pairs, x, ids.reinterpret_cast(asc.uint32), tmp, 32, is_full_sort=True)
    if compact:
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adv.extract(x, ids.reinterpret_cast(asc.uint32), pairs, repeat_time=1)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if compact:
        asc.data_copy(dst, x, count=32)
    else:
        asc.data_copy(dst, pairs, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_ranks(source: asc.GlobalAddress, output: asc.GlobalAddress, tiles: int, run: int):
    job = asc.get_block_idx()
    row, tile = job // tiles, job % tiles
    base = tile * 1024 // (2 * run) * (2 * run)
    rank = tile * 1024 - base
    left, right, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    left.set_global_buffer(source + (row * tiles * 1024 + base) * 2)
    right.set_global_buffer(source + (row * tiles * 1024 + base + run) * 2)
    dst.set_global_buffer(output + job * 2048)
    low, high = (rank - run).max(0), rank.min(run)
    # Merge-path partition for this output tile. A Qwen4 row has fewer than 2**20 entries.
    for _ in asc.range(20):
        if low < high:
            mid = (low + high) // 2
            if left.get_value(mid * 2) >= right.get_value((rank - mid - 1) * 2):
                low = mid + 1
            else:
                high = mid
    a0, b0 = low, rank - low
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (32768 B = 8192 fp32): left run a(1024 pairs=2048), right run b(2048), merged output(4096).
    pipe.init_buffer(buf, 32768)
    a = buf.get(asc.float32)
    b, merged = a[2048:], a[4096:]
    asc.duplicate(a, _MASKED, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE2, 0)
    asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    for side in asc.static_range(2):
        start = a0 if side == 0 else b0
        size = (run - start).min(1024)
        local = a if side == 0 else b
        remote = left if side == 0 else right
        if size > 0:
            asc.data_copy_pad(local, remote[start * 2:], asc.DataCopyExtParams(1, size * 8, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        if size % 4:
            for i in asc.range(size, size.ceildiv(4) * 4):
                local.set_value(i * 2, _MASKED)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.mrg_sort(merged, asc.MrgSortSrcList(asc.float32, a, b, b, b),
                 asc.MrgSort4Info([1024, 1024, 0, 0], if_exhausted_suspension=False, valid_bit=3, repeat_times=1))
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, merged, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rank_mass(pairs: asc.GlobalAddress, mapping: asc.GlobalAddress, ks: asc.GlobalAddress, minimum: asc.GlobalAddress,
               masses: asc.GlobalAddress, sums: asc.GlobalAddress, width: int, tiles: int):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 1024
    n = (width - start).max(0).min(1024)
    table, slots, k, minp, out, dest = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor(), asc.GlobalTensor()
    table.set_global_buffer(pairs + row * tiles * 2048)
    slots.set_global_buffer(mapping)
    k.set_global_buffer(ks)
    minp.set_global_buffer(minimum)
    out.set_global_buffer(masses + job * 1024)
    dest.set_global_buffer(sums + job)
    slot = slots.get_value(row).cast(asc.int32)
    kth = (width - k.get_value(slot).cast(asc.int32)).max(0)
    high = 0.0 - table.get_value((width - 1) * 2)
    cut = 0.0 - table.get_value(kth * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (33792 B; 1024-pair tile): fp32 pair(2048)/x/ids/tmp/zero/bound(5x1024)/tot(256), u8 flags[29696:].
    pipe.init_buffer(buf, 33792)
    pair = buf.get(asc.float32)
    x, ids, tmp, zero, bound, tot = pair[2048:], pair[3072:].reinterpret_cast(
        asc.uint32), pair[4096:], pair[5120:], pair[6144:], pair[7168:]
    flags = buf.get(asc.uint8)[29696:]
    asc.duplicate(tot, 0.0, count=8)
    if n > 0 and high > _MASKED:
        asc.data_copy(pair, table[start * 2:], count=2048)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.adv.extract(x, ids, pair, repeat_time=32)
        asc.duplicate(zero, 0.0, count=1024)
        asc.duplicate(bound, cut, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(x, x, -1.0, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.compare(flags, x, bound, asc.CMPMODE.GE, count=1024)
        asc.adds(x, x, 0.0 - high, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(x, x, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(x, flags, x, zero, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=1024)
        pmin = minp.get_value(slot)
        if pmin > 0.0:
            asc.duplicate(bound, pmin, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.compare(flags, x, bound, asc.CMPMODE.GE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.select(x, flags, x, zero, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(tot, x, tmp, count=n)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(out, x, asc.DataCopyExtParams(1, n * 4, 0, 0, 0))
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(dest, tot, asc.DataCopyExtParams(1, 4, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _cutoff(pairs: asc.GlobalAddress, mapping: asc.GlobalAddress, ks: asc.GlobalAddress, ps: asc.GlobalAddress,
            minimum: asc.GlobalAddress, masses: asc.GlobalAddress, sums: asc.GlobalAddress, cuts: asc.GlobalAddress,
            width: int, tiles: int):
    row = asc.get_block_idx()
    slots, k, p, minp, table, weight, totals, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                     asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                     asc.GlobalTensor(), asc.GlobalTensor())
    slots.set_global_buffer(mapping)
    slot = slots.get_value(row).cast(asc.int32)
    k.set_global_buffer(ks)
    p.set_global_buffer(ps)
    minp.set_global_buffer(minimum)
    table.set_global_buffer(pairs + row * tiles * 2048)
    weight.set_global_buffer(masses + row * tiles * 1024)
    totals.set_global_buffer(sums + row * tiles)
    dst.set_global_buffer(cuts + row * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B): fp32 tile sums x(1024) + tmp(1024) + result(1024) for top-p/min-p cutoff search.
    pipe.init_buffer(buf, 12288)
    x = buf.get(asc.float32)
    tmp, result = x[1024:], x[2048:]
    index = (width - k.get_value(slot).cast(asc.int32)).max(0)
    cut = 0.0 - table.get_value(index * 2)
    label = row * 0
    prob = p.get_value(slot)
    if prob < 1.0 or minp.get_value(slot) > 0.0:
        asc.data_copy_pad(x, totals, asc.DataCopyExtParams(1, tiles * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.reduce_sum(result, x, tmp, count=tiles)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        target = (1.0 - prob) * result.get_value(0)
        prefix = target * 0.0
        tile = row * 0
        found = row * 0
        for i in asc.range(tiles):
            v = x.get_value(i)
            if not found and v > 0.0:
                tile = i
                if prefix + v > target:
                    found = row * 0 + 1
                else:
                    prefix += v
        n = (width - tile * 1024).min(1024)
        asc.data_copy_pad(x, weight[tile * 1024:], asc.DataCopyExtParams(1, n * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        found = row * 0
        index = width - 1
        for j in asc.range(n):
            prefix += x.get_value(j)
            if not found and prefix > target:
                index = tile * 1024 + j
                found = row * 0 + 1
        cut = 0.0 - table.get_value(index * 2)
        # Read the original ID without converting its bits through floating-point arithmetic.
        ids = asc.GlobalTensor()
        ids.set_global_buffer(pairs + row * tiles * 2048 + index * 2)
        asc.data_copy_pad(tmp, ids, asc.DataCopyExtParams(1, 8, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        label = tmp.reinterpret_cast(asc.int32).get_value(1)
    result.set_value(0, cut)
    result.reinterpret_cast(asc.int32).set_value(1, label)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, result, asc.DataCopyExtParams(1, 8, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _mask_logits(scores: asc.GlobalAddress, labels: asc.GlobalAddress, cuts: asc.GlobalAddress,
                 tie_counts: asc.GlobalAddress, width: int, tiles: int, compact: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 1024
    n = (width - start).min(1024)
    src, idx, threshold = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * width + start)
    idx.set_global_buffer(labels)
    threshold.set_global_buffer(cuts + row * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (26048 B; 1024-vocab tile): fp32 x/ids/bound/masked(4x1024)/lim(1024), u8[20800:] bits/equal/after.
    pipe.init_buffer(buf, 26048)
    x = buf.get(asc.float32)
    ids = x[1024:].reinterpret_cast(asc.int32)
    bound, masked, lim = x[2048:], x[3072:], x[4096:]
    bits = buf.get(asc.uint8)[20800:]
    equal, after = bits[128:], bits[256:]
    asc.data_copy_pad(x, src, asc.DataCopyExtParams(1, n * 4, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.data_copy(ids, idx, count=1024)
    asc.data_copy_pad(lim, threshold, asc.DataCopyExtParams(1, 8, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    cut = lim.get_value(0)
    label = lim.reinterpret_cast(asc.int32).get_value(1)
    if compact:
        # The compact cutoff stores the number of equal logits to discard in ascending token-ID order.
        drop = label
        label = row * 0
        if drop > 0:
            counts = asc.GlobalTensor()
            counts.set_global_buffer(tie_counts + row * tiles)
            tile = job % tiles
            asc.data_copy_pad(lim, counts, asc.DataCopyExtParams(1, (tile + 1) * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32))
            asc.set_flag(asc.HardEvent.MTE2_S, 0)
            asc.wait_flag(asc.HardEvent.MTE2_S, 0)
            here = lim.get_value(tile).cast(asc.int32)
            if tile > 0:
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.reduce_sum(masked, lim, bound, count=tile)
                asc.set_flag(asc.HardEvent.V_S, 0)
                asc.wait_flag(asc.HardEvent.V_S, 0)
                drop -= masked.get_value(0).cast(asc.int32)
            if drop >= here:
                label = width
            elif drop > 0:
                for j in asc.range(n):
                    if drop > 0 and x.get_value(j) == cut:
                        drop -= 1
                        label = start + j + 1
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.duplicate(bound, cut, count=1024)
    asc.duplicate(masked, _MASKED, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(bits, x, bound, asc.CMPMODE.GT, count=1024)
    asc.compare(equal, x, bound, asc.CMPMODE.EQ, count=1024)
    asc.cast(lim, ids, asc.RoundMode.CAST_NONE, count=1024)
    asc.duplicate(bound, (label - start).cast(asc.float32), count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(after, lim, bound, asc.CMPMODE.GE, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.bitwise_and(equal.reinterpret_cast(asc.uint16), equal.reinterpret_cast(asc.uint16),
                    after.reinterpret_cast(asc.uint16), count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.bitwise_or(bits.reinterpret_cast(asc.uint16), bits.reinterpret_cast(asc.uint16),
                   equal.reinterpret_cast(asc.uint16), count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(x, bits, x, masked, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=1024)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(src, x, asc.DataCopyExtParams(1, n * 4, 0, 0, 0))


def filter_logits(scores, mapping, top_k, top_p, min_p, *, small_k=False):
    rows, width = scores.shape
    live = (width + 1023) // 1024
    tiles = 1 << (live - 1).bit_length()
    chunk = 65535 // tiles
    labels = _labels(scores.device)
    for first in range(0, rows, chunk):
        x = scores[first:first + chunk]
        slots = mapping[first:first + len(x)]
        if small_k:
            from .sampling_topk import compact_cutoff

            cuts, counts = compact_cutoff(x, slots, top_k, top_p, min_p, labels, _rank_tiles)
            launch(_mask_logits, len(x) * live, (x, labels, cuts, counts), (True, ), dimensions=(width, live))
            continue
        pairs = x.new_empty((len(x), tiles, 2048))
        other = torch.empty_like(pairs)
        jobs = len(x) * tiles
        launch(_rank_tiles, jobs, (x, labels, pairs), (False, ), dimensions=(width, tiles))
        run = 1024
        while run < tiles * 1024:
            launch(_merge_ranks, jobs, (pairs, other), (), dimensions=(tiles, run))
            pairs, other = other, pairs
            run *= 2
        masses = x.new_empty((len(x), tiles, 1024))
        sums = x.new_empty((len(x), tiles))
        cuts = x.new_empty((len(x), 2))
        launch(_rank_mass, jobs, (pairs, slots, top_k, min_p, masses, sums), (), dimensions=(width, tiles))
        launch(_cutoff, len(x), (pairs, slots, top_k, top_p, min_p, masses, sums, cuts), (), dimensions=(width, tiles))
        launch(_mask_logits, len(x) * live, (x, labels, cuts, sums), (False, ), dimensions=(width, live))
    return scores
