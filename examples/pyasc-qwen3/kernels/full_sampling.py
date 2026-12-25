# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    # UB layout (6144 B; 1024-elem tile): i16 raw[0..1024) = 2048 B (= 512 fp32), fp32 values[512..1536) = 4096 B.
    pipe.init_buffer(buf, 6144)
    raw = buf.get(asc.int16)
    values = buf.get(asc.float32)[512:]
    for first in asc.range(asc.get_block_idx() * 1024, size, asc.get_block_num() * 1024):
        count = size - first
        if count > 1024:
            count = first - first + 1024
        # 16 int16 = 32 B DMA block; copy any remaining unaligned tail elements via scalar load/store.
        bulk = count // 16 * 16
        if bulk:
            asc.data_copy(raw, x[first:], count=bulk)
        for i in asc.range(bulk, count):
            raw.set_value(i, x.get_value(first + i))
        # Sync MTE2 -> V and S -> V on HardEvent ID 0 before widening BF16 -> FP32.
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.cast(values, raw.reinterpret_cast(asc.bfloat16), asc.RoundMode.CAST_NONE, count=count)
        # Sync V -> MTE3 on HardEvent ID 0; round store up to 8 fp32 (32 B DMA block).
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(y[first:], values, count=(count + 7) // 8 * 8)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def float_logits(x):
    if x.dtype == torch.float32:
        return x
    size = x.numel()
    # Pad to 8 fp32 (32 B DMA block); cap grid at 40 AIV cores (Ascend 910B4) with 1024-elem tiles.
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
    # 16-int64 (128 B = 2 x 64 B cache lines) row stride avoids false sharing on scalar GM stores.
    token.set_global_buffer(output + row * 16)
    processed.set_global_buffer(distribution + row * stride)
    scratch.set_global_buffer(workspace + row * stride)
    limit = k.get_value(row)
    if limit <= 0 or limit > vocab:
        limit = row - row + vocab
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (1024 B): fp32 tile[0..256) (4 vector repeats of 64 fp32) for batched exp() and scalar ln().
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
        # Sync S -> V and V -> S on HardEvent ID 0 around 256-elem exp() chunk.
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
    # Sentinel -1.0 is strictly below every non-negative exponential-race score exp(x - high) / Exp(1).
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
    # mode: 0 = token only, 1 = processed_logits, 2 = processed_logprobs (subtract ln(mass) + high).
    if mode:
        offset = high * 0.0
        if mode == 2:
            tile.set_value(0, mass)
            # Sync S -> V and V -> S on HardEvent ID 0 around scalar ln(mass).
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
    # 16 x 4 B = 64 B cache-line row stride for scalar GM writes; out uses 16 int64 (128 B) per row.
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
            # 8-bit LSD radix passes: 4 passes (32 bits) for FP32, 2 passes (16 bits) for BF16.
            for shift in range(0, 32 if wide else 16, 8):
                radix_pass[batch, stream](bits, order, scratch, vocab, shift, wide)
                scratch, order = order, scratch
        draw_rows[batch, stream](float_logits(logits), order, noise, k, p, work, out, processed, vocab, stride, mode,
                                 filtered)
    return out[:, 0].contiguous(), processed[:, :vocab] if mode else None
