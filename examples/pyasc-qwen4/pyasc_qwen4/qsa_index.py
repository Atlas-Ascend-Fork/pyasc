# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared PyAsc scoring and sparse KV selection for dense and paged Qwen4 caches."""

import ctypes

import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F

from .projection import chunk_matmul


def stream(x):
    return ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def sum_score_heads(dots: asc.GlobalAddress, scores: asc.GlobalAddress, stride: int, first: int,
                    one_group: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    tiles = stride // 64
    row = job // tiles
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(dots + row * 4 * stride + (job % tiles) * 64)
    dst.set_global_buffer(scores + job * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    x = buf.get(asc.float32)
    for h in asc.range(4):
        asc.data_copy(x[h * 64:], src[h * stride:], count=64)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.relu(x, x, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if one_group:
        # A singleton group gives the native reduction four contiguous head scores.
        asc.add(x, x, x[64:], count=64)
        asc.add(x[128:], x[128:], x[192:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, x[128:], count=64)
    else:
        asc.add(x, x, x[128:], count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, x[64:], count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, 0.08838834764831845, count=64)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=64)


def group_scores(q, k):
    batch, length, heads, width = q.shape
    n = k.size(1)
    rows = q.float().reshape(batch, length * heads, width)
    rows = F.pad(rows, (0, 0, 0, -rows.size(1) % 16))
    keys = F.pad(k.float(), (0, 0, 0, -n % 64))
    dots = chunk_matmul(rows, keys.transpose(-1, -2))[:, :length * heads].contiguous()
    stride = keys.size(1)
    scores = q.new_empty((batch, length, stride), dtype=torch.float32)
    jobs = batch * length * (stride // 64)
    for first in range(0, jobs, 65535):
        sum_score_heads[min(jobs - first, 65535), stream(q)](dots, scores, stride, first, n == 1)
    return scores


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def query_bounds(counts: asc.GlobalAddress, bounds: asc.GlobalAddress, length: int, columns: int):
    b = asc.get_block_idx()
    mask, out = asc.GlobalTensor(), asc.GlobalTensor()
    mask.set_global_buffer(counts + (b * columns + columns - length - 1))
    out.set_global_buffer(bounds + b * length * 8)
    start = b - b
    for t in asc.range(length):
        current = mask.get_value(t + 1)
        change = current - mask.get_value(t)
        if change > 1:
            start = (current - 1) // 4
        if change == 0:
            current = current - current
        out.set_value(t * 8, start)
        out.set_value(t * 8 + 1, current)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def rank_map(counts: asc.GlobalAddress, physical: asc.GlobalAddress, columns: int, stride: int, rounds: int,
             first: int):
    job = first + asc.get_block_idx()
    b = job // (stride // 64)
    src, base, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(counts + b * columns)
    base.set_global_buffer(counts)
    dst.set_global_buffer(physical + job * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 256)
    indices = buf.get(asc.int32)
    for i in asc.range(64):
        rank = (job % (stride // 64)) * 64 + i - 1
        lo = columns - columns
        hi = columns
        for _ in asc.range(rounds):
            if lo < hi:
                mid = (lo + hi) // 2
                if src.get_value(mid) <= rank:
                    lo = mid + 1
                else:
                    hi = mid
        indices.set_value(i, lo - 1 + base.get_value(0))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(dst, indices, count=64)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def select_groups(scores: asc.GlobalAddress, limits: asc.GlobalAddress, physical: asc.GlobalAddress,
                  output: asc.GlobalAddress, query: int, score_stride: int, candidates: int, map_stride: int,
                  query_offset: int, total_query: int, first: int):
    row = first + asc.get_block_idx()
    b = row // query
    t = row % query + query_offset
    source, bounds, mapping, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    source.set_global_buffer(scores + row * score_stride)
    bounds.set_global_buffer(limits + (b * total_query + t) * 8)
    mapping.set_global_buffer(physical + b * map_stride)
    dst.set_global_buffer(output + (b * total_query + t) * 2056)
    lo = bounds.get_value(0)
    if lo < 0:
        lo = lo - lo
    count = bounds.get_value(1)
    end = count // 4
    if end > candidates:
        end = candidates
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 36864)
    values = buf.get(asc.float32)
    ids = buf.get(asc.uint32)[1024:]
    pairs, tmp = values[2048:], values[4096:]
    result = buf.get(asc.int32)[6144:]
    asc.duplicate(values, -3.402823466e38, count=1024)
    asc.duplicate(ids, 0, count=1024)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for begin in asc.range(lo, end, 512):
        for j in asc.range(512):
            if begin + j < end:
                values.set_value(512 + j, source.get_value(begin + j))
                ids.set_value(512 + j, (begin + j).cast(asc.uint32))
            else:
                values.set_value(512 + j, -3.402823466e38)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.sort(pairs, values, ids, tmp, 32, is_full_sort=True)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adv.extract(values, ids, pairs, 32)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(result, mapping.get_value(0), count=2056)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    kept = end - lo
    if kept > 512:
        kept = kept - kept + 512
    # Large-row TopK on 950PR preserves ascending group ID for equal scores.
    # Rescan each tied run and the cutoff, including ties spanning two tiles.
    for j in asc.range(kept):
        val = values.get_value(j)
        before = (j > 0) and (values.get_value((j + 511) % 512) == val)
        after = (j + 1 < kept) and (values.get_value((j + 1) % 512) == val)
        cutoff = (j == kept - 1) and (end - lo > 512)
        if (not before) and (after or cutoff):
            stop = j + 1
            for p in asc.range(j + 1, kept):
                if (p == stop) and (values.get_value(p) == val):
                    stop = stop + 1
            write = j
            for candidate in asc.range(lo, end):
                if (write < stop) and (source.get_value(candidate) == val):
                    ids.set_value(write, candidate.cast(asc.uint32))
                    write = write + 1
    for j in asc.range(kept):
        group = ids.get_value(j).cast(asc.int32)
        if values.get_value(j) >= 0.0:
            for token in asc.range(4):
                result.set_value(j * 4 + token, mapping.get_value(1 + group * 4 + token))
    for offset in asc.range(3):
        rank = count // 4 * 4 + offset
        if rank < count:
            result.set_value(2048 + offset, mapping.get_value(rank + 1))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(dst, result, count=2056)


def sparse_indices(q, k, counts):
    batch, length = q.shape[:2]
    if (q.ndim != 4 or q.shape[2:] != (4, 128) or k.ndim != 3 or k.size(0) != batch or k.size(2) != 128 or not length
            or not k.size(1) or q.device.type != "npu" or q.dtype != torch.bfloat16 or k.device != q.device
            or k.dtype != q.dtype or counts.device != q.device or counts.dtype not in (torch.int32, torch.int64)
            or counts.ndim not in (1, 2) or counts.size(-1) < length + 1):
        raise ValueError("Expected BF16 Q [batch, tokens, 4, 128], K [batch, groups, 128] and cumulative counts")
    candidates = k.size(1)
    counts = counts.reshape(-1, counts.size(-1)).expand(batch, -1).int().contiguous()
    bounds = counts.new_empty((batch, length, 8))
    query_bounds[batch, stream(q)](counts, bounds, length, counts.size(1))
    # Index zero maps the masked rank -1. Full groups and up to three tail tokens follow.
    stride = ((candidates * 4 + 4 + 63) // 64) * 64
    mapping = counts.new_empty((batch, stride))
    jobs = mapping.numel() // 64
    for first in range(0, jobs, 65535):
        rank_map[min(jobs - first, 65535), stream(q)](counts, mapping, counts.size(1), stride,
                                                      counts.size(1).bit_length(), first)
    result = counts.new_empty((batch, length, 2056))
    # Bound the four-head FP32 score workspace independently of prompt length.
    tile = max(1, min(length, (1 << 20) // max(1, batch * candidates)))
    for start in range(0, length, tile):
        scores = group_scores(q[:, start:start + tile], k)
        rows = batch * scores.size(1)
        for first in range(0, rows, 65535):
            select_groups[min(rows - first, 65535), stream(q)](scores, bounds, mapping, result, scores.size(1),
                                                               scores.size(2), candidates, stride, start, length, first)
    return result[:, :, :2051]
