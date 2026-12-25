# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged four-query GQA. Each block streams a deterministic span of the KV cache."""

import ctypes

import asc
import asc.runtime.config as config
import torch
from .prefill_flash_attn import tiled_partial


@asc.jit
def fence(event: asc.ConstExpr):
    asc.set_flag(event, 0)
    asc.wait_flag(event, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def partial_kernel(query: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                   pages: asc.GlobalAddress, owners: asc.GlobalAddress, ends: asc.GlobalAddress,
                   partial: asc.GlobalAddress, page_size: asc.ConstExpr[int], stride: int, splits: asc.ConstExpr[int]):
    lane = asc.get_block_idx()
    # 8 KV heads per query row, each split into `splits` KV spans.
    row = lane // (8 * splits)
    head = lane // splits % 8
    split = lane % splits
    q, k, v = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    owner, table, end = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    dst = asc.GlobalTensor()
    # 512 = 4 GQA Q heads/KV head x head_dim=128.
    q.set_global_buffer(query + (row * 8 + head) * 512)
    k.set_global_buffer(keys)
    v.set_global_buffer(values)
    owner.set_global_buffer(owners)
    table.set_global_buffer(pages + owner.get_value(row) * stride)
    end.set_global_buffer(ends)
    # 4 Q heads/KV head; each partial record is 136 fp32 (544 B): 128 numerator + 8 (32B block) for [max, sum].
    dst.set_global_buffer(partial + lane * 4 * 136)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B = 12 KiB = 3072 fp32): x fp32[0..512) (2048 B, 4x128 Q), key [512..640) (512 B),
    # val [640..768) (512 B), acc [768..1280) (2048 B, 4x128), tmp [1280..1408) (512 B),
    # reduced [1408..1440) (128 B), scratch [1440..1600) (640 B), factors [1600..1632) (128 B),
    # state [1632..1648) (64 B: [0..4) max, [8..12) sum), raw bf16[4096..4608) = byte [8192..9216) (1024 B).
    pipe.init_buffer(buf, 12288)
    x = buf.get(asc.float32)
    key = x[512:]
    val = x[640:]
    acc = x[768:]
    tmp = x[1280:]
    reduced = x[1408:]
    scratch = x[1440:]
    factors = x[1600:]
    state = x[1632:]
    raw = buf.get(q.dtype)[4096:]
    asc.data_copy(raw, q, count=512)
    fence(asc.HardEvent.MTE2_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=512)
    asc.duplicate(acc, 0.0, count=512)
    # -1e30 sentinel for initial running max (avoids NaN on empty splits); 8 fp32 = one 32B block.
    asc.duplicate(state, -1e30, count=8)
    asc.duplicate(state[8:], 0.0, count=8)
    fence(asc.HardEvent.V_S)
    length = end.get_value(row)
    for pos in asc.range(length * split // splits, length * (split + 1) // splits):
        physical = table.get_value(pos // page_size) * page_size + pos % page_size
        offset = (physical * 8 + head) * 128
        asc.data_copy(raw, k[offset:], count=128)
        asc.data_copy(raw[128:], v[offset:], count=128)
        fence(asc.HardEvent.MTE2_V)
        asc.cast(key, raw, asc.RoundMode.CAST_NONE, count=128)
        asc.cast(val, raw[128:], asc.RoundMode.CAST_NONE, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for h in asc.static_range(4):
            asc.mul(tmp, x[h * 128:], key, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Two-stage reduction of 128 fp32: 2 x 64-lane repeats (src_rep_stride=8 x 32B blocks), then mask=2.
            asc.whole_reduce_sum(scratch, tmp, mask=64, repeat_time=2, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(reduced, scratch, mask=2, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            fence(asc.HardEvent.V_S)
            # Attention scale 1 / sqrt(128) for head_dim=128.
            score = reduced.get_value(0) * 0.08838834764831845
            high = state.get_value(h)
            new_high = high
            if score > high:
                new_high = score
            factors.set_value(0, high - new_high)
            factors.set_value(1, score - new_high)
            fence(asc.HardEvent.S_V)
            # 32B-aligned 8-fp32 vector exp covering [high - new_high, score - new_high] in lanes 0..1.
            asc.exp(factors, factors, count=8)
            fence(asc.HardEvent.V_S)
            alpha = factors.get_value(0)
            beta = factors.get_value(1)
            state.set_value(h, new_high)
            state.set_value(8 + h, state.get_value(8 + h) * alpha + beta)
            asc.muls(acc[h * 128:], acc[h * 128:], alpha, count=128)
            asc.muls(tmp, val, beta, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(acc[h * 128:], acc[h * 128:], tmp, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        fence(asc.HardEvent.V_MTE2)
    for h in asc.static_range(4):
        fence(asc.HardEvent.V_MTE3)
        asc.data_copy(dst[h * 136:], acc[h * 128:], count=128)
        factors.set_value(0, state.get_value(h))
        factors.set_value(1, state.get_value(8 + h))
        fence(asc.HardEvent.S_MTE3)
        # Write trailing 32B block (8 fp32) holding [max, sum] after the 128-fp32 numerator.
        asc.data_copy(dst[h * 136 + 128:], factors, count=8)
        fence(asc.HardEvent.MTE3_S)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def merge_kernel(partial: asc.GlobalAddress, out: asc.GlobalAddress, splits: asc.ConstExpr[int]):
    lane = asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    # One AIV per (row, Q head); 4 Q heads/KV head, 136 fp32/partial record, head_dim=128.
    src.set_global_buffer(partial + (lane // 4 * splits * 4 + lane % 4) * 136)
    dst.set_global_buffer(out + lane * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2048 B = 2 KiB = 512 fp32): acc fp32[0..128) (512 B), tmp [128..264) (544 B, 136-fp32 record),
    # 32B-aligned f [272..320) (192 B, exp scratch), raw bf16[640..768) = byte [1280..1536) (256 B).
    pipe.init_buffer(buf, 2048)
    acc = buf.get(asc.float32)
    tmp = acc[128:]
    f = acc[272:]
    raw = buf.get(dst.dtype)[640:]
    asc.duplicate(acc, 0.0, count=128)
    f.set_value(0, -1e30)
    high = f.get_value(0)
    denom = high * 0.0
    for split in asc.range(splits):
        # 544 = 4 Q heads x 136 fp32 stride between splits of the same Q head.
        asc.data_copy(tmp, src[split * 544:], count=136)
        fence(asc.HardEvent.MTE2_S)
        m = tmp.get_value(128)
        row_sum = tmp.get_value(129)
        new_high = high
        if m > high:
            new_high = m
        f.set_value(0, high - new_high)
        f.set_value(1, m - new_high)
        fence(asc.HardEvent.S_V)
        asc.exp(f, f, count=8)
        fence(asc.HardEvent.V_S)
        alpha = f.get_value(0)
        beta = f.get_value(1)
        high = new_high
        denom = denom * alpha + row_sum * beta
        asc.muls(acc, acc, alpha, count=128)
        asc.muls(tmp, tmp, beta, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc, acc, tmp, count=128)
        fence(asc.HardEvent.V_MTE2)
    if denom > 0.0:
        asc.muls(acc, acc, 1.0 / denom, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=128)
    fence(asc.HardEvent.V_MTE3)
    asc.data_copy(dst, raw, count=128)


def paged_attention(query, key, value, table, owners, ends, splits=4):
    """ends gives the causal length including each query; owners indexes table rows."""
    # Qwen3-8B layout: query (rows, 32 Q heads, 128), key/value (pages, page_size, 8 KV heads, 128).
    if query.ndim != 3 or query.shape[1:] != (32, 128) or key.ndim != 4 or key.shape[2:] != (
            8, 128) or value.shape != key.shape:
        raise ValueError("Expected Qwen3-8B heads and page-major KV")
    if splits not in (1, 2, 4, 8,
                      16) or table.ndim != 2 or owners.shape != query.shape[:1] or ends.shape != owners.shape:
        raise ValueError("Invalid paged attention metadata")
    if any(t.device != query.device or not t.is_contiguous() for t in (query, key, value, table, owners, ends)):
        raise ValueError("All operands must be contiguous on the same device")
    if query.device.type != "npu" or any(t.dtype != torch.bfloat16 for t in (query, key, value)):
        raise ValueError("Expected BF16 NPU activations")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (table, owners, ends)):
        raise ValueError("Expected integer metadata")
    out = torch.empty_like(query)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Cap launch grid to uint16 max (65535 blocks); each row uses 32 merge blocks or 8 * splits partial blocks.
    chunk = 65535 // max(32, 8 * splits)
    for start in range(0, query.shape[0], chunk):
        q = query[start:start + chunk]
        part = q.new_empty((len(q), 8, splits, 4, 136), dtype=torch.float32)
        # 16-token minimum matches 32B BF16 alignment; use 64-token tile when divisible and split.
        aligned = key.shape[1] % 16 == 0
        kernel = tiled_partial if aligned else partial_kernel
        tile = (64 if key.shape[1] % 64 == 0 and splits > 1 else 16, )
        extra = tile if aligned else ()
        kernel[len(q) * 8 * splits, stream](q, key, value, table, owners[start:], ends[start:], part, key.shape[1],
                                            table.shape[1], splits, *extra)
        merge_kernel[len(q) * 32, stream](part, out[start:], splits)
    return out
