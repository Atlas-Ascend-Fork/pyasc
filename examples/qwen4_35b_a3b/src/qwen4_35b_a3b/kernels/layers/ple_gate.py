# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 per-layer embedding gate, convolution normalization and residual addition."""

import math

import asc
import torch
from asc.runtime import config

from .group_norm import _normalize, _row_sum
from ..runtime.launch import launch
from .norm_tiling import reduction_plan

# Up to this many stream rows the one-row kernels are as fast: decode-sized inputs are latency-bound.
_ROW_KERNEL_MAX_ROWS = 448
_RESIDUAL_ROW_KERNEL_MAX_ROWS = 256


def gate_table(device):
    # Index by the bit representation of the rounded BF16 dot product.
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16).to(device)
    scaled = words.view(torch.bfloat16) / math.sqrt(2048)
    return (scaled.abs().clamp_min(1e-6).sqrt() * scaled.sign()).sigmoid().view(torch.int16)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _gate(query: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress, table: asc.GlobalAddress,
          scale: asc.GlobalAddress, mask: asc.GlobalAddress, gated: asc.GlobalAddress, normed: asc.GlobalAddress,
          first: int, value_pitch: int, masked: asc.ConstExpr[bool], family: asc.ConstExpr[int],
          span: asc.ConstExpr[int], tile: asc.ConstExpr[int], levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    row = first + asc.get_block_idx()
    q, k, v, lookup = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    weight, out, norm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    q.set_global_buffer(query + row * 2048)
    k.set_global_buffer(key + row * 2048)
    v.set_global_buffer(value + (row // 4) * value_pitch)
    lookup.set_global_buffer(table)
    weight.set_global_buffer(scale + row % 4 * 2048)
    out.set_global_buffer(gated + row * 2048)
    norm.set_global_buffer(normed + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 57344)
    data = buf.get(asc.float32)
    work, learned, sums = data[2048:], data[4096:], data[6144:]
    raw = buf.get(asc.bfloat16)[16384:]
    raw_key, raw_val, normalized = raw[2048:], raw[4096:], raw[6144:]
    asc.data_copy(raw, q, count=2048)
    asc.data_copy(raw_key, k, count=2048)
    asc.data_copy(raw_val, v, count=2048)
    asc.data_copy(learned, weight, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.mul(raw, raw, raw_key, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(work, raw, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    dot = _row_sum(work, sums, family, span, tile, levels)
    sums.set_value(0, dot)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.cast(raw, sums, asc.RoundMode.CAST_RINT, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    index = raw.reinterpret_cast(asc.uint16).get_value(0).cast(asc.int32)
    asc.duplicate(raw.reinterpret_cast(asc.int16), lookup.get_value(index), count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(raw_val, raw_val, raw, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(data, raw_val, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize(data, work, sums, family, span, tile, levels, eps)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(data, data, learned, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(normalized, data, asc.RoundMode.CAST_RINT, count=2048)
    if masked:
        keep = asc.GlobalTensor()
        keep.set_global_buffer(mask)
        if keep.get_value(row // 4) == 0:
            asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(raw_val, raw_val, raw, count=2048)
            asc.mul(normalized, normalized, raw, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw_val, count=2048)
    asc.data_copy(norm, normalized, count=2048)


@asc.jit
def _gate_row(data, weight, value, dot, sums, product, gated, normed, table: asc.GlobalAddress,
              family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
              levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    """The per-row arithmetic of `_gate`, unchanged: q*k, gate lookup, v*gate, RMS norm, scale."""
    lookup = asc.GlobalTensor()
    lookup.set_global_buffer(table)
    asc.mul(product, data, data[2048:], count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(dot, product, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    total = _row_sum(dot, sums, family, span, tile, levels)
    sums.set_value(0, total)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.cast(product, sums, asc.RoundMode.CAST_RINT, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    index = product.reinterpret_cast(asc.uint16).get_value(0).cast(asc.int32)
    asc.duplicate(product.reinterpret_cast(asc.int16), lookup.get_value(index), count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(gated, data[4096:], product, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(value, gated, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize(value, dot, sums, family, span, tile, levels, eps)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(value, value, weight, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(normed, value, asc.RoundMode.CAST_RINT, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _gate_rows(query: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress, table: asc.GlobalAddress,
               scale: asc.GlobalAddress, mask: asc.GlobalAddress, gated: asc.GlobalAddress, normed: asc.GlobalAddress,
               first: int, value_pitch: int, rows: int, per_block: int, masked: asc.ConstExpr[bool],
               family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
               levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], depth: asc.ConstExpr[int]):
    """`_gate` with `per_block` stream rows per block and pipelined row copies (arithmetic unchanged)."""
    base = first + asc.get_block_idx() * per_block
    q, k, v, weight, out, norm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), \
        asc.GlobalTensor(), asc.GlobalTensor()
    q.set_global_buffer(query)
    k.set_global_buffer(key)
    v.set_global_buffer(value)
    weight.set_global_buffer(scale)
    out.set_global_buffer(gated)
    norm.set_global_buffer(normed)
    pipe = asc.TPipe()
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=12288)
    pipe.init_buffer(que=outbox, num=depth, len=16384)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # The scales of all four streams are loaded once per block: 4 * 2048 FP32, then one row's
    # activation (value), reduction workspace (dot), sums, and two BF16 scratch vectors.
    pipe.init_buffer(buf, 65536)
    calc = buf.get(asc.float32)
    scales, value_fp, dot, sums = calc, calc[8192:], calc[10240:], calc[12288:]
    scratch = buf.get(asc.bfloat16)[28672:]
    product, zeros = scratch, scratch[2048:]
    asc.data_copy(scales, weight, count=8192)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for index in asc.range(per_block):
        row = base + index
        if row < rows:
            raw = inbox.alloc_tensor(asc.bfloat16)
            asc.data_copy(raw, q[row * 2048:], count=2048)
            asc.data_copy(raw[2048:], k[row * 2048:], count=2048)
            asc.data_copy(raw[4096:], v[(row // 4) * value_pitch:], count=2048)
            inbox.enque(raw)
            data = inbox.deque(asc.bfloat16)
            result = outbox.alloc_tensor(asc.bfloat16)
            _gate_row(data, scales[(row % 4) * 2048:], value_fp, dot, sums, product, result, result[2048:], table,
                      family, span, tile, levels, eps)
            if masked:
                keep = asc.GlobalTensor()
                keep.set_global_buffer(mask)
                if keep.get_value(row // 4) == 0:
                    asc.duplicate(zeros.reinterpret_cast(asc.int32), 0, count=1024)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.mul(result, result, zeros, count=2048)
                    asc.mul(result[2048:], result[2048:], zeros, count=2048)
            outbox.enque(result)
            inbox.free_tensor(data)
            done = outbox.deque(asc.bfloat16)
            asc.data_copy(out[row * 2048:], done, count=2048)
            asc.data_copy(norm[row * 2048:], done[2048:], count=2048)
            outbox.free_tensor(done)


def gate_values(query, key, value, table, norm, mask=None):
    tokens = query.numel() // 8192
    value = value.reshape(-1, 2048)
    if value.stride(-1) != 1:
        value = value.contiguous()
    output, normalized = torch.empty_like(query), torch.empty_like(query)
    padding = query if mask is None else mask.contiguous()
    constants = (mask is not None, *reduction_plan(tokens), norm.eps)
    rows = tokens * 4
    if rows <= _ROW_KERNEL_MAX_ROWS:
        if rows:
            launch(_gate, rows, (query, key, value, table, norm.pyasc_scale, padding, output, normalized), constants,
                   dimensions=(0, value.stride(0)))
        return output, normalized
    depth = 2
    for first in range(0, rows, 65535):
        count = min(rows - first, 65535)
        per_block = max(1, -(-count // 448))
        launch(_gate_rows, -(-count // per_block),
               (query, key, value, table, norm.pyasc_scale, padding, output, normalized), (*constants, depth),
               dimensions=(first, value.stride(0), rows, per_block))
    return output, normalized


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _residual(base: asc.GlobalAddress, value: asc.GlobalAddress, conv: asc.GlobalAddress, output: asc.GlobalAddress,
              first: int):
    row = first + asc.get_block_idx()
    x, v, c, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(base + row * 2048)
    v.set_global_buffer(value + row * 2048)
    c.set_global_buffer(conv + row * 2048)
    out.set_global_buffer(output + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 12288)
    raw = buf.get(asc.bfloat16)
    asc.data_copy(raw, x, count=2048)
    asc.data_copy(raw[2048:], v, count=2048)
    asc.data_copy(raw[4096:], c, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.add(raw[2048:], raw[2048:], raw[4096:], count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(raw, raw, raw[2048:], count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _residual_rows(base: asc.GlobalAddress, value: asc.GlobalAddress, conv: asc.GlobalAddress,
                   output: asc.GlobalAddress, first: int, rows: int, per_block: int, depth: asc.ConstExpr[int]):
    """`_residual` with `per_block` rows per block and pipelined row copies (arithmetic unchanged)."""
    start = first + asc.get_block_idx() * per_block
    x, v, c, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(base)
    v.set_global_buffer(value)
    c.set_global_buffer(conv)
    out.set_global_buffer(output)
    pipe = asc.TPipe()
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=12288)
    pipe.init_buffer(que=outbox, num=depth, len=4096)
    for index in asc.range(per_block):
        row = start + index
        if row < rows:
            raw = inbox.alloc_tensor(asc.bfloat16)
            asc.data_copy(raw, x[row * 2048:], count=2048)
            asc.data_copy(raw[2048:], v[row * 2048:], count=2048)
            asc.data_copy(raw[4096:], c[row * 2048:], count=2048)
            inbox.enque(raw)
            data = inbox.deque(asc.bfloat16)
            result = outbox.alloc_tensor(asc.bfloat16)
            asc.add(result, data[2048:], data[4096:], count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(result, data, result, count=2048)
            outbox.enque(result)
            inbox.free_tensor(data)
            done = outbox.deque(asc.bfloat16)
            asc.data_copy(out[row * 2048:], done, count=2048)
            outbox.free_tensor(done)


def add_residual(base, value, conv):
    base, conv = base.contiguous(), conv.contiguous()
    output = torch.empty_like(base)
    rows = base.numel() // 2048
    if rows <= _RESIDUAL_ROW_KERNEL_MAX_ROWS:
        for first in range(0, rows, 65535):
            launch(_residual, min(rows - first, 65535), (base, value, conv, output), (), dimensions=(first, ))
        return output
    depth = 2
    for first in range(0, rows, 65535):
        count = min(rows - first, 65535)
        per_block = max(1, -(-count // 448))
        launch(_residual_rows, -(-count // per_block), (base, value, conv, output), (depth, ),
               dimensions=(first, rows, per_block))
    return output
