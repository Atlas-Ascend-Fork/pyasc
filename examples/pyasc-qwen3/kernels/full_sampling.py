# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""General top-k/top-p with stable IEEE radix order and exponential-race sampling."""
import ctypes
import asc
import asc.runtime.config as config
import torch
from .sampling import radix_pass


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def cast_logits(src: asc.GlobalAddress, dst: asc.GlobalAddress, size: int):
    # Load the odd final DMA block as 16-bit words, preserving every BF16 bit.
    x, y = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src)
    y.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 6144)
    raw = buf.get(asc.int16)
    values = buf.get(asc.float32)[512:]
    for first in asc.range(asc.get_block_idx() * 1024, size, asc.get_block_num() * 1024):
        count = size - first
        if count > 1024:
            count = first - first + 1024
        bulk = count // 16 * 16
        if bulk:
            asc.data_copy(raw, x[first:], count=bulk)
        for i in asc.range(bulk, count):
            raw.set_value(i, x.get_value(first + i))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.cast(values, raw.reinterpret_cast(asc.bfloat16), asc.RoundMode.CAST_NONE, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(y[first:], values, count=(count + 7) // 8 * 8)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def float_logits(x):
    if x.dtype == torch.float32:
        return x
    size = x.numel()
    storage = x.new_empty((size + 7) // 8 * 8, dtype=torch.float32)
    if size:
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        cast_logits[min(40, (size + 1023) // 1024), stream](x.view(torch.int16), storage, size)
    return storage[:size].view_as(x)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def draw_rows(logits: asc.GlobalAddress, indices: asc.GlobalAddress, exps: asc.GlobalAddress, ks: asc.GlobalAddress,
              ps: asc.GlobalAddress, workspace: asc.GlobalAddress, output: asc.GlobalAddress,
              distribution: asc.GlobalAddress, vocab: int, stride: int, mode: asc.ConstExpr[int],
              ordered: asc.ConstExpr[bool]):
    row = asc.get_block_idx()
    x, order, noise, k, p = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                             asc.GlobalTensor())
    scratch, token, processed = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(logits + row * vocab)
    noise.set_global_buffer(exps + row * vocab)
    order.set_global_buffer(indices + row * stride)
    k.set_global_buffer(ks)
    p.set_global_buffer(ps)
    token.set_global_buffer(output + row * 16)
    processed.set_global_buffer(distribution + row * stride)
    scratch.set_global_buffer(workspace + row * stride)
    limit = k.get_value(row)
    if limit <= 0 or limit > vocab:
        limit = row - row + vocab
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    tile = buf.get(asc.float32)
    high = x.get_value(0).cast(asc.float32)
    if ordered:
        high = x.get_value(order.get_value(0)).cast(asc.float32)
    else:
        for i in asc.range(1, vocab):
            value = x.get_value(i).cast(asc.float32)
            if value > high:
                high = value
    total = high * 0.0
    for start in asc.range(0, limit, 256):
        count = limit - start
        if count > 256:
            count = start - start + 256
        for j in asc.range(count):
            index = start + j
            if ordered:
                index = order.get_value(index)
            tile.set_value(j, x.get_value(index).cast(asc.float32) - high)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.exp(tile, tile, count=count)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for j in asc.range(count):
            value = tile.get_value(j)
            scratch.set_value(start + j, value)
            total += value
    top_p = p.get_value(row)
    threshold = top_p * total
    mass = total * 0.0
    keep = row - row
    winner = row - row
    best = high * 0.0 - 1.0
    for i in asc.range(limit):
        if (i == 0 or top_p >= 1.0) or mass < threshold:
            index = i
            if ordered:
                index = order.get_value(i)
            value = scratch.get_value(i)
            race = value / noise.get_value(index)
            if race > best or (race == best and index < winner):
                winner = index
                best = race
            keep = i + 1
            mass += value
    token.set_value(0, winner.cast(token.dtype))
    if mode:
        offset = high * 0.0
        if mode == 2:
            tile.set_value(0, mass)
            asc.set_flag(asc.HardEvent.S_V, 0)
            asc.wait_flag(asc.HardEvent.S_V, 0)
            asc.ln(tile, tile, count=1)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            offset = tile.get_value(0) + high
        for i in asc.range(vocab):
            index = i
            if ordered:
                index = order.get_value(i)
            if i < keep:
                processed.set_value(index, x.get_value(index).cast(asc.float32) - offset)
            else:
                processed.set_value(index, -float("inf"))


def sample_rows(logits, k, p, noise, *, mode, filtered):
    """Return a sampled token and, on request, the filtered FP32 distribution."""
    batch, vocab = logits.shape
    if logits.dtype not in (torch.float32,
                            torch.bfloat16) or noise.shape != logits.shape or noise.dtype != torch.float32:
        raise ValueError("Expected BF16 or FP32 logits with one FP32 exponential draw per token")
    stride = (vocab + 15) // 16 * 16
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    order = logits.new_empty((batch, stride), dtype=torch.int32)
    out = order.new_empty((batch, 16), dtype=torch.int64)
    work = logits.new_empty((batch, stride), dtype=torch.float32)
    processed = torch.empty_like(work) if mode else work
    if batch:
        if filtered:
            scratch = torch.empty_like(order)
            wide = logits.dtype == torch.float32
            bits = logits.view(torch.int32 if wide else torch.uint16)
            for shift in range(0, 32 if wide else 16, 8):
                radix_pass[batch, stream](bits, order, scratch, vocab, shift, wide)
                scratch, order = order, scratch
        draw_rows[batch, stream](float_logits(logits), order, noise, k, p, work, out, processed, vocab, stride, mode,
                                 filtered)
    return out[:, 0].contiguous(), processed[:, :vocab] if mode else None
