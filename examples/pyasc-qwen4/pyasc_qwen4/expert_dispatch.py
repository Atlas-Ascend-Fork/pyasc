# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stable counting sort, row packing and BF16 weighted expert accumulation."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def group_routes(ids: asc.GlobalAddress, offsets: asc.GlobalAddress, tokens: asc.GlobalAddress,
                 counts: asc.GlobalAddress, size: int, slots: int, experts: asc.ConstExpr[int]):
    src, indices, words, histogram = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ids)
    indices.set_global_buffer(offsets)
    words.set_global_buffer(tokens)
    histogram.set_global_buffer(counts)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, experts * 8)
    bins = buf.get(asc.int32)
    cursor = bins[experts:]
    for e in asc.range(experts):
        bins.set_value(e, 0)
    for i in asc.range(size):
        e = src.get_value(i)
        if e >= 0 and e < experts:
            bins.set_value(e, bins.get_value(e) + 1)
    cursor.set_value(0, 0)
    for e in asc.range(1, experts):
        cursor.set_value(e, cursor.get_value(e - 1) + bins.get_value(e - 1))
    for i in asc.range(size):
        e = src.get_value(i)
        if e >= 0 and e < experts:
            index = cursor.get_value(e)
            indices.set_value(i, index)
            words.set_value(index, i // slots)
            cursor.set_value(e, index + 1)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(histogram, bins, count=experts)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_hidden(src: asc.GlobalAddress, tokens: asc.GlobalAddress, dest: asc.GlobalAddress, start: int,
                width: asc.ConstExpr[int]):
    row = start + asc.get_block_idx()
    inp, ix, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    ix.set_global_buffer(tokens)
    out.set_global_buffer(dest + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 2)
    x = buf.get(asc.int16)
    asc.data_copy(x, inp[ix.get_value(row) * width:], count=width)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, x, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def combine_experts(src: asc.GlobalAddress, offsets: asc.GlobalAddress, ids: asc.GlobalAddress,
                    weights: asc.GlobalAddress, dest: asc.GlobalAddress, start: int, width: asc.ConstExpr[int],
                    slots: asc.ConstExpr[int]):
    row = start + asc.get_block_idx()
    inp, ix, expert, w, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    inp.set_global_buffer(src)
    ix.set_global_buffer(offsets + row * slots)
    expert.set_global_buffer(ids + row * slots)
    w.set_global_buffer(weights + row * slots)
    out.set_global_buffer(dest + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 10 + 256)
    acc = buf.get(asc.float32)
    value, factors = acc[width:], acc[2 * width:]
    order = buf.get(asc.int32)[2 * width + 16:]
    raw = buf.get(asc.bfloat16)[4 * width + 64:]
    bits = buf.get(asc.int16)[4 * width + 64 + width:]
    for i in asc.range(slots):
        rank = i - i
        for j in asc.range(slots):
            if expert.get_value(j) < expert.get_value(i) or (expert.get_value(j) == expert.get_value(i) and j < i):
                rank += 1
        order.set_value(rank, i)
        bits.set_value(i, w.get_value(i))
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.cast(factors, bits.reinterpret_cast(asc.bfloat16), asc.RoundMode.CAST_NONE, count=slots)
    asc.duplicate(acc, 0.0, count=width)
    for i in asc.range(slots):
        slot = order.get_value(i)
        asc.data_copy(raw, inp[ix.get_value(slot) * width:], count=width)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        asc.muls(value, value, factors.get_value(slot), count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc, acc, value, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(acc, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.data_copy(out, raw, count=width)


def packed_routes(hidden, ids, experts):
    ids = ids.contiguous()
    count, slots = ids.shape
    width = hidden.size(-1)
    if (hidden.shape != (count, width) or width not in (128, 2048) or slots != 8 or experts not in (16, 256)
            or hidden.dtype != torch.bfloat16 or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected Qwen4 BF16 hidden rows and eight expert indices per token")
    hidden = hidden.contiguous()
    offsets = ids.new_empty(ids.shape, dtype=torch.int32)
    tokens = torch.empty_like(offsets)
    counts = offsets.new_empty(experts)
    words = hidden.new_empty((count * slots, width))
    stream = ctypes.c_void_p(torch.npu.current_stream(ids.device).npu_stream)
    group_routes[1, stream](ids, offsets, tokens, counts, ids.numel(), slots, experts)
    bins = counts.tolist()
    if sum(bins) != ids.numel():
        raise IndexError("Expert index outside the loaded expert table")
    for start in range(0, ids.numel(), 65535):
        pack_hidden[min(ids.numel() - start, 65535), stream](hidden.view(torch.int16), tokens, words.view(torch.int16),
                                                             start, width)
    groups = [(e, n) for e, n in enumerate(bins) if n]
    return words, groups, offsets


def reduce_routes(packed, offsets, ids, weights):
    rows, slots = ids.shape
    width = packed.size(-1)
    out = packed.new_empty((rows, width))
    ids, weights = ids.contiguous(), weights.contiguous().view(torch.int16)
    stream = ctypes.c_void_p(torch.npu.current_stream(ids.device).npu_stream)
    for start in range(0, rows, 65535):
        combine_experts[min(rows - start, 65535), stream](packed, offsets, ids, weights, out, start, width, slots)
    return out
