# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    _reduce_tile(source, partial, job, n, tiles, width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _active_tiles(source: asc.GlobalAddress, partial: asc.GlobalAddress, meta: asc.GlobalAddress, n: int, tiles: int,
                  width: asc.ConstExpr[int]):
    header = asc.GlobalTensor()
    header.set_global_buffer(meta)
    job = asc.get_block_idx()
    # header[1] holds the active row count in the 4-int32 verify group header.
    if job // tiles < header.get_value(1):
        _reduce_tile(source, partial, job, n, tiles, width)


@asc.jit
def _reduce_tile(source, partial, job, n, tiles, width: asc.ConstExpr[int]):
    tile = job % tiles
    valid = n - tile * width
    if valid > width:
        valid = job - job + width
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + job // tiles * n + tile * width)
    # 8 fp32 = 32 B (1 DMA block) per tile partial: [0] = fp32 max, [1] = int32 local winner.
    dst.set_global_buffer(partial + job * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8*width + 2048 B): fp32 x[0..width) (4*width B); scratch = fp32[width..width+280) (1120 B:
    # [0..128) group maxes, [144..168) pair/second/last 32 B slots, [272..280) result 32 B slot);
    # raw = scratch[280:] (reinterpreted as src.dtype for non-fp32; fits 2*width B bf16 with margin).
    pipe.init_buffer(buf, width * 8 + 2048)
    x = buf.get(asc.float32)
    scratch = x[width:]
    result = scratch[272:]
    if src.dtype == asc.float32:
        asc.data_copy(x, src, count=valid)
    else:
        raw = scratch[280:].reinterpret_cast(src.dtype)
        asc.data_copy(raw, src, count=valid)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if src.dtype != asc.float32:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=valid)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    full = valid // 64
    tail = valid % 64
    # Reduce complete groups to values, select the best group, then recover
    # its original lane. Strict comparisons keep the lower token ID on ties.
    # 64 fp32 lanes = 1 repeat (256 B); pair/second/last are 32 B-aligned (8 fp32) reduction slots.
    # whole_reduce_max(..., 1, 1, 8): dst_rep_stride=1, src_blk_stride=1 (32 B), src_rep_stride=8 (256 B).
    pair = scratch[144:]
    second = scratch[152:]
    last = scratch[160:]
    if full:
        asc.whole_reduce_max(scratch, x, 64, full, 1, 1, 8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
    if tail:
        asc.whole_reduce_max(last, x[full * 64:], tail, 1, 1, 1, 8, order=asc.ReduceOrder.ORDER_VALUE_INDEX)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if full:
        first = full
        if first > 64:
            first = tile - tile + 64
        asc.whole_reduce_max(pair, scratch, first, 1, 1, 1, 8, order=asc.ReduceOrder.ORDER_VALUE_INDEX)
        # Split >64 groups into two 64-lane reductions (supports up to 128 groups = width 8192).
        if full > 64:
            asc.whole_reduce_max(second, scratch[64:], full - 64, 1, 1, 1, 8, order=asc.ReduceOrder.ORDER_VALUE_INDEX)
    # Sync V -> S on HardEvent ID 0 before scalar tie-breaking (and again inside `if full:` below).
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    winner = tile - tile
    best = x.get_value(0)
    if full:
        group = pair.reinterpret_cast(asc.int32).get_value(1)
        best = pair.get_value(0)
        if full > 64 and second.get_value(0) > best:
            group = 64 + second.reinterpret_cast(asc.int32).get_value(1)
            best = second.get_value(0)
        asc.whole_reduce_max(pair, x[group * 64:], 64, 1, 1, 1, 8, order=asc.ReduceOrder.ORDER_VALUE_INDEX)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        winner = group * 64 + pair.reinterpret_cast(asc.int32).get_value(1)
    if tail:
        high = last.get_value(0)
        if full == 0 or high > best:
            winner = full * 64 + last.reinterpret_cast(asc.int32).get_value(1)
            best = high
    result.set_value(0, best)
    result.reinterpret_cast(asc.int32).set_value(1, winner)
    # Sync S -> MTE3 and V -> MTE3 on HardEvent ID 0, then write the 8-fp32 (32 B) partial slot.
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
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
    # UB layout (tiles * 32 B): fp32 x[0..8*tiles) holding `tiles` 32 B partial slots; sync MTE2 -> S (event 0).
    pipe.init_buffer(buf, tiles * 32)
    x = buf.get(asc.float32)
    asc.data_copy(x, src, count=tiles * 8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    dst.set_value(0, _winning_id(x, row, tiles, width).cast(dst.dtype))


@asc.jit
def _winning_id(x, row, tiles: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    best = x.get_value(0)
    win = row - row
    # Each 8-fp32 (32 B) partial slot stores max value at [i*8] and int32 local index at [i*8+1].
    for i in asc.range(1, tiles):
        val = x.get_value(i * 8)
        if val > best:
            win = i
            best = val
    return win * width + x.reinterpret_cast(asc.int32).get_value(win * 8 + 1)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _active_ids(partial: asc.GlobalAddress, output: asc.GlobalAddress, meta: asc.GlobalAddress,
                tiles: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    # One aligned 32-byte write per eight IDs. No scalar GM cache-line sharing.
    first = asc.get_block_idx() * 8
    src, dst, header = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    header.set_global_buffer(meta)
    src.set_global_buffer(partial + first * tiles * 8)
    dst.set_global_buffer(output + first)
    # header[1] holds the active row count; clamp this block's share to at most 8 rows (32 B).
    rows = header.get_value(1).cast(asc.int32) - first
    if rows > 8:
        rows = first - first + 8
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8*tiles*32 + 32 B): fp32 x[0..64*tiles) (<=8 rows' partials) + i32 ids[64*tiles..64*tiles+8) (32 B).
    pipe.init_buffer(buf, 8 * tiles * 32 + 32)
    x = buf.get(asc.float32)
    ids = buf.get(asc.int32)[8 * tiles * 8:]
    if rows > 0:
        asc.data_copy(x, src, count=rows * tiles * 8)
        # Sync MTE2 -> S on HardEvent ID 0 before selecting per-row winners; S -> MTE3 (event 0) before store.
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        for row in asc.range(rows):
            ids.set_value(row, _winning_id(x[row * tiles * 8:], row, tiles, width))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy(dst, ids, count=8)


def greedy_active(logits, meta):
    """Same low-ID tie rule as greedy. Never read inactive logits or partials."""
    batch, vocab = logits.shape
    # Max bucket = 512, Qwen3-8B vocab = 151936 (ceil(151936/8192) = 19 tiles); 8 fp32/partial, 8 int32/32 B output.
    if (not 0 < batch <= 512 or vocab != 151936 or logits.dtype != torch.bfloat16 or not logits.is_contiguous()
            or meta.dtype != torch.int32 or meta.numel() < 2 or meta.device != logits.device
            or not meta.is_contiguous()):
        raise ValueError("Expected a contiguous Qwen3-8B logits bucket and int32 group header")
    width = 8192
    tiles = (vocab + width - 1) // width
    partial = logits.new_empty((batch, tiles, 8), dtype=torch.float32)
    out = logits.new_empty((batch + 7) // 8 * 8, dtype=torch.int32)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    _active_tiles[batch * tiles, stream](logits, partial, meta, vocab, tiles, width)
    _active_ids[len(out) // 8, stream](partial, out, meta, tiles, width)
    return out[:batch]


def greedy(logits, *, output_dtype=torch.int32, compact=True):
    batch, vocab = logits.shape
    if vocab == 0 or output_dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a nonempty vocabulary and an integer token dtype")
    # Align just the final DMA block. The Qwen vocabulary needs no padding.
    align = 32 // logits.element_size()
    if vocab % align:
        logits = torch.nn.functional.pad(logits, (0, -vocab % align), value=-torch.inf)
    vocab = logits.shape[1]
    # Tile width: 128 (small vocab <=1024), 4096 (batch=1, 38 tiles for 151936), 8192 (batch>1, 19 tiles).
    width = 128 if vocab <= 1024 else (4096 if batch == 1 else 8192)
    tiles = (vocab + width - 1) // width
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # 64 B cache-line stride (16 int32 or 8 int64); cap launch grid at 16-bit max blockDim (65535).
    stride = 16 if output_dtype == torch.int32 else 8
    out = logits.new_empty((batch, stride), dtype=output_dtype)
    rows_per_launch = max(1, 65535 // tiles)
    for offset in range(0, batch, rows_per_launch):
        x = logits[offset:offset + rows_per_launch]
        partial = x.new_empty((len(x), tiles, 8), dtype=torch.float32)
        tile_argmax[len(x) * tiles, stream](x, partial, vocab, tiles, width)
        finish_argmax[len(x), stream](partial, out[offset:], tiles, width)
    # The verifier's commit kernel can read the cache-line-strided IDs in place.
    return out[:, 0].contiguous() if compact else out[:, 0]


@asc.jit
def digit(bits, shift: asc.ConstExpr[int], wide: asc.ConstExpr[bool] = False):
    # Map IEEE bits to a radix key increasing in descending numerical order.
    key = bits.cast(asc.int32)
    if wide:
        # FP32: map -0.0 (0x80000000 = -2147483648) -> +0.0 key 0x7FFFFFFF; flip non-neg; keep neg bytes 0x80..0xFF.
        if key == -2147483648:
            key = key - key + 2147483647
        elif key >= 0:
            key = 2147483647 - key
    else:
        # BF16 (zero-extended u16): map -0.0 (0x8000 = 32768) -> 0; flip <0x8000 via 0x7FFF - key; keep >0x8000.
        if key == 32768:
            key = key - key
        if key < 32768:
            key = 32767 - key
    # Extract unsigned 8-bit (0xFF = 255) radix digit (256 buckets).
    return (key >> shift) & 255


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def radix_pass(
    logit_bits: asc.GlobalAddress,
    source: asc.GlobalAddress,
    dest: asc.GlobalAddress,
    vocab: int,
    shift: asc.ConstExpr[int],
    wide: asc.ConstExpr[bool] = False,
):
    row = asc.get_block_idx()
    bits, before, after = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bits.set_global_buffer(logit_bits + row * vocab)
    # 16 int32 = 64 B cache-line row stride to avoid false sharing on scalar GM scatters.
    stride = (vocab + 15) // 16 * 16
    before.set_global_buffer(source + row * stride)
    after.set_global_buffer(dest + row * stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (1024 B): i32 counts[0..256) histogram/prefix sums (256 * 4 B); sync V -> S on HardEvent ID 0.
    pipe.init_buffer(buf, 1024)
    counts = buf.get(asc.int32)
    asc.duplicate(counts, 0, count=256)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(vocab):
        bucket = digit(bits.get_value(i), shift, wide)
        counts.set_value(bucket, counts.get_value(bucket) + 1)
    cumulative = row - row
    for bucket in asc.range(256):
        count = counts.get_value(bucket)
        counts.set_value(bucket, cumulative)
        cumulative += count
    for i in asc.range(vocab):
        token = i
        if shift:
            token = before.get_value(i)
        bucket = digit(bits.get_value(token), shift, wide)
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
    # 16 x 4 B = 64 B cache-line row stride for scalar GM writes to ids, prefix, and out.
    ids.set_global_buffer(order + row * ((vocab + 15) // 16 * 16))
    prefix.set_global_buffer(probability + row * ((top_k + 15) // 16 * 16))
    u.set_global_buffer(uniforms)
    out.set_global_buffer(result + row * 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (1024 B): fp32 tile[0..256) (4 vector repeats of 64 fp32) for exp(); sync S -> V / V -> S (event 0).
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
    # Fast hardware sort32/mrg_sort path supports top_k <= 32.
    if 1 < top_k <= 32:
        ks = torch.full((batch, ), top_k, dtype=torch.int32, device=logits.device)
        ps = torch.full_like(uniforms, top_p)
        return sample_top32(logits, ks, ps, uniforms.contiguous(), inv_temp=1.0 / temperature)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Each row's radix scatter uses scalar stores and needs a private cache line.
    order = logits.new_empty((batch, (vocab + 15) // 16 * 16), dtype=torch.int32)
    scratch = torch.empty_like(order)
    if batch:
        # Two 8-bit LSD radix passes (low byte shift=0, high byte shift=8) sort 16-bit BF16 keys.
        radix_pass[batch, stream](logits.view(torch.uint16), order, scratch, vocab, 0)
        radix_pass[batch, stream](logits.view(torch.uint16), scratch, order, vocab, 8)
    k = top_k or vocab
    cdf = logits.new_empty((batch, (k + 15) // 16 * 16), dtype=torch.float32)
    out = logits.new_empty((batch, 16), dtype=torch.int32)
    if batch:
        from .full_sampling import float_logits

        select_sample[batch, stream](float_logits(logits), order, uniforms.contiguous(), cdf, out, vocab, k,
                                     1.0 / temperature, top_p)
    return out[:, 0].contiguous()
