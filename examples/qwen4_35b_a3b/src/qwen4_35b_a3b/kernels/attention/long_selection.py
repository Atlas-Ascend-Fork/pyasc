# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bound QSA group-selection scratch space independently of the cached context."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from .selection_merge import _sort_runs, merge_groups
from ..runtime.launch import launch

_MASKED = -float("inf")


@lru_cache(maxsize=4)
def _offsets(device):
    lane = torch.arange(512, dtype=torch.int32)
    return torch.cat((lane, lane * 8, lane * 8 + 4)).view(torch.uint32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _top_groups(scores: asc.GlobalAddress, metadata: asc.GlobalAddress, indices: asc.GlobalAddress,
                output: asc.GlobalAddress, queries: int, keys: int, query_start: int, rank_pitch: int, first: int,
                padded: asc.ConstExpr[bool], mapped: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    inp, aux, ix, dest = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(scores + row * keys)
    aux.set_global_buffer(metadata)
    ix.set_global_buffer(indices)
    dest.set_global_buffer(output + row * 514)
    b = row // queries
    p = query_start + row % queries
    pad = row * 0
    if padded:
        pad = aux.get_value(b).cast(asc.int32)
    stop = (p + 1 - pad).max(0)
    if mapped:
        stop = (aux.get_value(b * rank_pitch + p).cast(asc.int32) // 2 - 15).max(0)
    groups = stop // 4
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (53248 B = 13312 words; streaming top-512 over 4-token groups):
    #   fp32: data(1024), pairs(2048), scratch(6144); u32[9216..]: labels(1024), lane/values/ids(3x512), info(2).
    pipe.init_buffer(buf, 53248)
    data = buf.get(asc.float32)
    pairs, scratch = data[1024:], data[3072:]
    labels = buf.get(asc.uint32)[9216:]
    lane, values, ids = labels[1024:], labels[1536:], labels[2048:]
    info = labels[2560:].reinterpret_cast(asc.int32)
    asc.data_copy(lane, ix, count=1536)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if groups > 512:
        asc.data_copy(data, inp, count=512)
        asc.data_copy(labels, lane, count=512)
        for begin in asc.range(512, groups, 512):
            n = (groups - begin).min(512)
            asc.duplicate(data[512:], _MASKED, count=512)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            asc.data_copy_pad(data[512:], inp[begin:], asc.DataCopyExtParams(1, n * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
            asc.adds(labels[512:].reinterpret_cast(asc.int32), lane.reinterpret_cast(asc.int32), begin, count=512)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            if n % 8:
                asc.set_flag(asc.HardEvent.MTE2_S, 0)
                asc.wait_flag(asc.HardEvent.MTE2_S, 0)
                for i in asc.range(n, n.ceildiv(8) * 8):
                    data.set_value(512 + i, _MASKED)
                asc.set_flag(asc.HardEvent.S_V, 0)
                asc.wait_flag(asc.HardEvent.S_V, 0)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _sort_runs(data, labels, pairs, scratch, 2)
            halves = asc.MrgSortSrcList(asc.float32, pairs, pairs[1024:], pairs, pairs)
            asc.mrg_sort(scratch, halves,
                         asc.MrgSort4Info([512, 512, 0, 0], if_exhausted_suspension=False, valid_bit=3, repeat_times=1))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.gather(data, scratch, values, 0, count=512)
            asc.gather(labels.reinterpret_cast(asc.int32), scratch.reinterpret_cast(asc.int32), ids, 0, count=512)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        # Sort the selected IDs by logical key position for the window lookup.
        asc.cast(data, labels.reinterpret_cast(asc.int32), asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(data, data, -1.0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _sort_runs(data, labels, pairs, scratch, 1)
        asc.gather(labels.reinterpret_cast(asc.int32), pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(dest, labels.reinterpret_cast(asc.int32), asc.DataCopyExtParams(1, 2048, 0, 0, 0))
    info.set_value(0, stop)
    info.set_value(1, pad)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dest[512:], info, asc.DataCopyExtParams(1, 8, 0, 0, 0))


@asc.jit
def _first_group(groups, threshold, zero):
    lo = zero
    hi = zero + 512
    for _ in asc.range(10):
        if lo < hi:
            mid = (lo + hi) // 2
            if groups.get_value(mid) * 4 < threshold:
                lo = mid + 1
            else:
                hi = mid
    return lo


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _group_windows(selected: asc.GlobalAddress, result: asc.GlobalAddress, total: int, windows: int, first: int,
                   tile: asc.ConstExpr[int]):
    job = first + asc.get_block_idx()
    row, begin = job // windows, job % windows * tile
    n = (total - begin).min(tile)
    ix, out = asc.GlobalTensor(), asc.GlobalTensor()
    ix.set_global_buffer(selected + row * 514)
    out.set_global_buffer(result + row * total + begin)
    stop, pad = ix.get_value(512), ix.get_value(513)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*2 + 2176 B): bits (tile i16 mask; -129 = 0xFF7F = bf16 finfo.min) + 512 i32 groups (2048 B).
    pipe.init_buffer(buf, tile * 2 + 2176)
    bits = buf.get(asc.int16)
    groups = buf.get(asc.int32)[tile // 2 + 16:]
    asc.duplicate(bits, -129, count=tile)
    if stop // 4 > 512:
        asc.data_copy_pad(groups, ix, asc.DataCopyExtParams(1, 2048, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int32))
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    start = (pad - begin).max(0)
    if stop // 4 > 512:
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        # A four-token group can straddle a window when the input is left-padded.
        lower = _first_group(groups, begin - pad - 3, row * 0)
        upper = _first_group(groups, begin + n - pad, row * 0)
        for i in asc.range(lower, upper):
            pos = groups.get_value(i) * 4 + pad - begin
            for j in asc.static_range(4):
                if pos + j >= 0 and pos + j < n:
                    bits.set_value(pos + j, 0)
        start = (pad + stop // 4 * 4 - begin).max(0)
    end = (pad + stop - begin).min(n)
    if end > start:
        for j in asc.range(start, end):
            bits.set_value(j, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(out, bits, asc.DataCopyExtParams(1, n * 2, 0, 0, 0))


def long_selection(scores, total, query_start, left_padding, layout):
    batch, queries, keys = scores.shape
    offsets = _offsets(scores.device)
    # Partition only the visible prefix. Bound the first merge level to 16 MiB.
    tiles = (min(keys, (query_start + queries) // 4) + 511) // 512
    if (left_padding is None and layout is None and query_start >= 2048 and tiles >= 16
            and batch * queries * tiles <= 4096):
        groups = merge_groups(scores, offsets, query_start, tiles)
    else:
        groups = scores.new_empty((batch, queries, 514), dtype=torch.int32)
        meta = layout.lookup if layout is not None else (left_padding if left_padding is not None else offsets)
        for first in range(0, batch * queries, 65535):
            launch(_top_groups, min(65535, batch * queries - first), (scores, meta, offsets, groups),
                   (left_padding is not None, layout is not None),
                   dimensions=(queries, keys, query_start, 0 if layout is None else meta.stride(0), first))
    output = scores.new_empty((batch, queries, total), dtype=torch.bfloat16)
    tile = 8192 if batch * queries * ((total + 8191) // 8192) >= 28 else 2048
    windows = (total + tile - 1) // tile
    jobs = batch * queries * windows
    for first in range(0, jobs, 65535):
        launch(_group_windows, min(65535, jobs - first), (groups, output.view(torch.int16)), (tile, ),
               dimensions=(total, windows, first))
    return output
