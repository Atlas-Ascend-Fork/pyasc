# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 token selection with stable two-pass radix ordering for nucleus sampling."""

import ctypes
import math

import asc
import asc.runtime.config as config
import torch
from .topk_sampling import sample_top32


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def tile_argmax(source: asc.GlobalAddress, partial: asc.GlobalAddress, n: int, tiles: int, width: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    tile = job % tiles
    valid = n - tile * width
    if valid > width:
        valid = job - job + width
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + job // tiles * n + tile * width)
    dst.set_global_buffer(partial + job * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 12 + 32)
    x = buf.get(asc.float32)
    scratch = x[width:]
    result = x[2 * width:]
    if src.dtype == asc.float32:
        asc.data_copy(x, src, count=valid)
    else:
        raw = buf.get(src.dtype)[4 * width + 16:]
        asc.data_copy(raw, src, count=valid)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if src.dtype != asc.float32:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=valid)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_max(result, x, shared_tmp_buffer=scratch, count=valid, cal_index=True)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, result, count=8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def finish_argmax(partial: asc.GlobalAddress, output: asc.GlobalAddress, tiles: asc.ConstExpr[int],
                  width: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(partial + row * tiles * 8)
    # Scalar GM stores use the data cache. Two cores must never modify the
    # same 64-byte line, even when their 32-bit token slots do not overlap.
    dst.set_global_buffer(output + row * (64 // output.dtype.sizeof()))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tiles * 32)
    x = buf.get(asc.float32)
    asc.data_copy(x, src, count=tiles * 8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    best = x.get_value(0)
    win = row - row
    for i in asc.range(1, tiles):
        val = x.get_value(i * 8)
        if val > best:
            win = i
            best = val
    dst.set_value(0, (win * width + x.reinterpret_cast(asc.int32).get_value(win * 8 + 1)).cast(dst.dtype))


def greedy(logits, *, output_dtype=torch.int32):
    batch, vocab = logits.shape
    if vocab == 0 or output_dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a nonempty vocabulary and an integer token dtype")
    # Align just the final DMA block. The Qwen vocabulary needs no padding.
    align = 32 // logits.element_size()
    if vocab % align:
        logits = torch.nn.functional.pad(logits, (0, -vocab % align), value=-torch.inf)
    vocab = logits.shape[1]
    width = 128 if vocab <= 1024 else (4096 if batch == 1 else 8192)
    tiles = (vocab + width - 1) // width
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    stride = 16 if output_dtype == torch.int32 else 8
    out = logits.new_empty((batch, stride), dtype=output_dtype)
    rows_per_launch = max(1, 65535 // tiles)
    for offset in range(0, batch, rows_per_launch):
        x = logits[offset:offset + rows_per_launch]
        partial = x.new_empty((len(x), tiles, 8), dtype=torch.float32)
        tile_argmax[len(x) * tiles, stream](x, partial, vocab, tiles, width)
        finish_argmax[len(x), stream](partial, out[offset:], tiles, width)
    return out[:, 0].contiguous()


@asc.jit
def digit(bits, shift: asc.ConstExpr[int]):
    # Increasing key corresponds to decreasing BF16 numerical value.
    key = bits.cast(asc.int32)
    if key == 32768:
        key = key - key
    if key >= 32768:
        key = key
    else:
        key = 32767 - key
    return (key >> shift) & 255


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def radix_pass(
    logit_bits: asc.GlobalAddress,
    source: asc.GlobalAddress,
    dest: asc.GlobalAddress,
    vocab: int,
    shift: asc.ConstExpr[int],
):
    row = asc.get_block_idx()
    bits, before, after = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bits.set_global_buffer(logit_bits + row * vocab)
    stride = (vocab + 15) // 16 * 16
    before.set_global_buffer(source + row * stride)
    after.set_global_buffer(dest + row * stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    counts = buf.get(asc.int32)
    asc.duplicate(counts, 0, count=256)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(vocab):
        bucket = digit(bits.get_value(i), shift)
        counts.set_value(bucket, counts.get_value(bucket) + 1)
    cumulative = row - row
    for bucket in asc.range(256):
        count = counts.get_value(bucket)
        counts.set_value(bucket, cumulative)
        cumulative += count
    for i in asc.range(vocab):
        token = i
        if shift == 8:
            token = before.get_value(i)
        bucket = digit(bits.get_value(token), shift)
        offset = counts.get_value(bucket)
        after.set_value(offset, token)
        counts.set_value(bucket, offset + 1)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def select_sample(logits: asc.GlobalAddress, order: asc.GlobalAddress, uniforms: asc.GlobalAddress,
                  probability: asc.GlobalAddress, result: asc.GlobalAddress, vocab: int, top_k: int, inv_temp: float,
                  top_p: float):
    row = asc.get_block_idx()
    x, ids, u, prefix, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    x.set_global_buffer(logits + row * vocab)
    ids.set_global_buffer(order + row * ((vocab + 15) // 16 * 16))
    prefix.set_global_buffer(probability + row * ((top_k + 15) // 16 * 16))
    u.set_global_buffer(uniforms)
    out.set_global_buffer(result + row * 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    tile = buf.get(asc.float32)
    high = x.get_value(ids.get_value(0))
    total = high * 0.0
    for start in asc.range(0, top_k, 256):
        width = top_k - start
        if width > 256:
            width = row - row + 256
        for j in asc.range(width):
            tile.set_value(j, (x.get_value(ids.get_value(start + j)) - high) * inv_temp)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.exp(tile, tile, count=256)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for j in asc.range(width):
            total += tile.get_value(j)
            prefix.set_value(start + j, total)
    threshold = total * top_p
    cutoff = row - row
    for i in asc.range(top_k - 1):
        if prefix.get_value(i) < threshold:
            cutoff = i + 1
    target = u.get_value(row) * prefix.get_value(cutoff)
    choice = row - row
    for i in asc.range(cutoff):
        if prefix.get_value(i) <= target:
            choice = i + 1
    out.set_value(0, ids.get_value(choice))


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, *, uniforms=None):
    """Return one token per BF16 row. uniforms can supply fixed draws for reproducibility."""
    if logits.ndim != 2 or logits.dtype != torch.bfloat16 or logits.device.type != "npu":
        raise ValueError("Expected BF16 NPU logits [batch, vocab]")
    batch, vocab = logits.shape
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1 or not 0 <= top_k <= vocab or not vocab:
        raise ValueError("Invalid sampling parameters")
    logits = logits.contiguous()
    if temperature == 0 or top_k == 1:
        return greedy(logits)
    if uniforms is None:
        uniforms = torch.rand(batch, device=logits.device, dtype=torch.float32)
    if uniforms.shape != (batch, ) or uniforms.device != logits.device or uniforms.dtype != torch.float32:
        raise ValueError("Expected one FP32 random draw per request")
    if 1 < top_k <= 32:
        ks = torch.full((batch, ), top_k, dtype=torch.int32, device=logits.device)
        ps = torch.full_like(uniforms, top_p)
        return sample_top32(logits, ks, ps, uniforms.contiguous(), inv_temp=1.0 / temperature)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Each row's radix scatter uses scalar stores and needs a private cache line.
    order = logits.new_empty((batch, (vocab + 15) // 16 * 16), dtype=torch.int32)
    scratch = torch.empty_like(order)
    if batch:
        radix_pass[batch, stream](logits.view(torch.uint16), order, scratch, vocab, 0)
        radix_pass[batch, stream](logits.view(torch.uint16), scratch, order, vocab, 8)
    k = top_k or vocab
    cdf = logits.new_empty((batch, (k + 15) // 16 * 16), dtype=torch.float32)
    out = logits.new_empty((batch, 16), dtype=torch.int32)
    if batch:
        select_sample[batch, stream](logits.float(), order, uniforms.contiguous(), cdf, out, vocab, k,
                                     1.0 / temperature, top_p)
    return out[:, 0].contiguous()
