# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Explicit HF-style BF16 operator boundaries implemented by PyAsc kernels.

The HF numerical mode rounds intermediate tensors to BF16 at the model's
operator boundaries. Torch supplies tensor allocation and metadata.
"""

import math

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch

_TILE = 256
_MAX_BLOCKS = 32
_UB_BYTES = 192 * 1024


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_rmsnorm_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                              delta: asc.GlobalAddress, residual: asc.GlobalAddress, rows: int,
                              hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                              input_bf16: asc.ConstExpr[bool], gamma_bf16: asc.ConstExpr[bool],
                              raw_rsqrt: asc.ConstExpr[bool], add_residual: asc.ConstExpr[bool],
                              packed_output: asc.ConstExpr[bool]):
    x_gm, gamma_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    out_gm.set_global_buffer(output)
    delta_gm, residual_gm = asc.GlobalTensor(), asc.GlobalTensor()
    delta_gm.set_global_buffer(delta)
    residual_gm.set_global_buffer(residual)
    input_bytes = hidden * x.dtype.sizeof()
    gamma_bytes = hidden * gamma.dtype.sizeof()
    raw = asc.LocalTensor(x.dtype, asc.TPosition.VECIN, 0, hidden)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes, hidden)
    gamma_raw = asc.LocalTensor(gamma.dtype, asc.TPosition.VECIN, input_bytes + 4 * hidden, hidden)
    gamma_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 4 * hidden + gamma_bytes, hidden)
    normalized = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 8 * hidden + gamma_bytes, hidden)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, input_bytes + 12 * hidden + gamma_bytes, hidden)
    restored = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 14 * hidden + gamma_bytes, hidden)
    tail = input_bytes + 18 * hidden + gamma_bytes
    squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail, chunk)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 4 * chunk, chunk)
    variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk, 8)
    inverse = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk + 32, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk + 64, 8)

    if gamma_bf16:
        asc.data_copy(gamma_raw, gamma_gm, count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(gamma_fp32, gamma_raw, asc.RoundMode.CAST_NONE, count=hidden)
    else:
        asc.data_copy(gamma_fp32, gamma_gm, count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        # The loader stores HF BF16 norm weights in FP32. Make that BF16
        # interpretation explicit even if a caller supplied wider values.
        asc.cast(rounded, gamma_fp32, asc.RoundMode.CAST_RINT, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(gamma_fp32, rounded, asc.RoundMode.CAST_NONE, count=hidden)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        if input_bf16:
            asc.data_copy(raw, x_gm[row * hidden:], count=hidden)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if add_residual:
                asc.set_flag(asc.HardEvent.V_MTE2)
                asc.wait_flag(asc.HardEvent.V_MTE2)
                asc.data_copy(raw, delta_gm[row * hidden:], count=hidden)
                asc.set_flag(asc.HardEvent.MTE2_V)
                asc.wait_flag(asc.HardEvent.MTE2_V)
                asc.cast(restored, raw, asc.RoundMode.CAST_NONE, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(normalized, source, restored, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
                asc.data_copy(residual_gm[row * hidden:], rounded, count=hidden)
                asc.set_flag(asc.HardEvent.MTE3_V)
                asc.wait_flag(asc.HardEvent.MTE3_V)
                asc.cast(source, rounded, asc.RoundMode.CAST_NONE, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            asc.data_copy(source, x_gm[row * hidden:], count=hidden)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
        total = row.cast(asc.float32) * 0.0
        if hidden == 5120:
            # Process the twenty 256-element groups together. The additions
            # within a group and the scalar sum of the partials retain their order.
            asc.mul(normalized, source, source, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            groups = asc.BinaryRepeatParams(1, 1, 1, 8, 32, 32)
            asc.add(restored, normalized, normalized[64:], 64, 20, groups)
            asc.add(restored[1280:], normalized[128:], normalized[192:], 64, 20, groups)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[1280:], count=1280)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(squares, restored, mask=64, repeat_time=20, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            for group in asc.range(20):
                total = total + squares.get_value(group)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
        else:
            for column in asc.range(0, hidden, chunk):
                asc.mul(squares, source[column:], source[column:], count=chunk)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                if chunk == 256:
                    asc.add(scratch, squares, squares[64:], count=64)
                    asc.add(scratch[64:], squares[128:], squares[192:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.add(scratch, scratch, scratch[64:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                         src_rep_stride=8)
                elif chunk == 128:
                    asc.add(scratch, squares, squares[64:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                         src_rep_stride=8)
                else:
                    asc.whole_reduce_sum(variance, squares, mask=chunk, repeat_time=1, dst_rep_stride=1,
                                         src_blk_stride=1, src_rep_stride=8)
                asc.set_flag(asc.HardEvent.V_S)
                asc.wait_flag(asc.HardEvent.V_S)
                total = total + variance.get_value(0)
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
        asc.duplicate(variance, total, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(variance, variance, 1.0 / hidden, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(variance, variance, eps, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if raw_rsqrt:
            asc.rsqrt(inverse, variance, count=8)
        else:
            asc.sqrt(variance, variance, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(ones, 1.0, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inverse, ones, variance, count=8)
        asc.set_flag(asc.HardEvent.V_S)
        asc.wait_flag(asc.HardEvent.V_S)
        factor = inverse.get_value(0)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.muls(normalized, source, factor, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # HF RMSNorm converts normalized FP32 values back to the input BF16
        # dtype before its BF16 norm-weight multiplication.
        asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(restored, rounded, asc.RoundMode.CAST_NONE, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(normalized, restored, gamma_fp32, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        if packed_output:
            asc.data_copy(out_gm[row * 16:], rounded, asc.DataCopyParams(hidden // 16, 1, 0, rows - 1))
        else:
            asc.data_copy(out_gm[row * hidden:], rounded, count=hidden)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_add_kernel(x: asc.GlobalAddress, delta: asc.GlobalAddress, output: asc.GlobalAddress, elements: int,
                          tile: asc.ConstExpr[int]):
    x_gm, delta_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    delta_gm.set_global_buffer(delta)
    out_gm.set_global_buffer(output)
    a = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 0, tile)
    b = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 2 * tile, tile)
    a32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * tile, tile)
    b32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * tile, tile)
    result = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 12 * tile, tile)
    for offset in asc.range(asc.get_block_idx() * tile, elements, asc.get_block_num() * tile):
        count = (elements - offset).min(tile)
        asc.data_copy(a, x_gm[offset:], count=count)
        asc.data_copy(b, delta_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(a32, a, asc.RoundMode.CAST_NONE, count=count)
        asc.cast(b32, b, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(a32, a32, b32, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result, a32, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_swiglu_kernel(gate: asc.GlobalAddress, up: asc.GlobalAddress, output: asc.GlobalAddress, elements: int,
                             tile: asc.ConstExpr[int], joined_width: asc.ConstExpr[int] = 0):
    gate_gm, up_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate_gm.set_global_buffer(gate)
    up_gm.set_global_buffer(up)
    out_gm.set_global_buffer(output)
    gate_raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 0, tile)
    up_raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 2 * tile, tile)
    gate32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * tile, tile)
    up32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * tile, tile)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * tile, tile)
    result32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 16 * tile, tile)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 20 * tile, tile)
    tasks = (elements + tile - 1) // tile
    if joined_width:
        tasks = elements // joined_width * ((joined_width + tile - 1) // tile)
    for task in asc.range(asc.get_block_idx(), tasks, asc.get_block_num()):
        offset = task * tile
        count = (elements - offset).min(tile)
        gate_offset = offset
        up_offset = offset
        if joined_width:
            tiles_per_row = (joined_width + tile - 1) // tile
            row = task // tiles_per_row
            column = (task % tiles_per_row) * tile
            offset = row * joined_width + column
            count = (joined_width - column).min(tile)
            gate_offset = row * (2 * joined_width) + column
            up_offset = gate_offset + joined_width
        asc.data_copy(gate_raw, gate_gm[gate_offset:], count=count)
        asc.data_copy(up_raw, up_gm[up_offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(gate32, gate_raw, asc.RoundMode.CAST_NONE, count=count)
        asc.cast(up32, up_raw, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(denominator, gate32, -1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # HF SiLU divides directly. Reciprocal followed by multiplication
        # crosses the BF16 rounding midpoint for the finite input 5.9375.
        asc.div(result32, gate32, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # F.silu(gate_bf16) produces BF16 before the separate up multiplication.
        asc.cast(rounded, result32, asc.RoundMode.CAST_RINT, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result32, rounded, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result32, result32, up32, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, result32, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], rounded, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_rope_kernel(x: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
                           positions: asc.GlobalAddress, output: asc.GlobalAddress, tokens: asc.ConstExpr[int],
                           heads: asc.ConstExpr[int], dim: asc.ConstExpr[int], position_count: asc.ConstExpr[int]):
    x_gm, cos_gm, sin_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    pos_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    cos_gm.set_global_buffer(cos)
    sin_gm.set_global_buffer(sin)
    pos_gm.set_global_buffer(positions)
    out_gm.set_global_buffer(output)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, pos_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 0, dim)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2 * dim, dim)
    cos32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 6 * dim, dim)
    sin32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10 * dim, dim)
    rounded_cos = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 14 * dim, dim)
    rounded_sin = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 16 * dim, dim)
    cosine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 18 * dim, dim)
    sine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 22 * dim, dim)
    rotated = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 26 * dim, dim)
    left = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 30 * dim, dim)
    right = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 34 * dim, dim)
    rounded_product = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 38 * dim, dim)
    result = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 40 * dim, dim)
    half = dim // 2
    for row in asc.range(asc.get_block_idx(), tokens * heads, asc.get_block_num()):
        token = row // heads
        position = pos_gm.get_value(token)
        asc.set_flag(asc.HardEvent.S_MTE2)
        asc.wait_flag(asc.HardEvent.S_MTE2)
        if position >= 0 and position < position_count:
            asc.data_copy(raw, x_gm[row * dim:], count=dim)
            asc.data_copy(cos32, cos_gm[position * dim:], count=dim)
            asc.data_copy(sin32, sin_gm[position * dim:], count=dim)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=dim)
            asc.cast(rounded_cos, cos32, asc.RoundMode.CAST_RINT, count=dim)
            asc.cast(rounded_sin, sin32, asc.RoundMode.CAST_RINT, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(cosine, rounded_cos, asc.RoundMode.CAST_NONE, count=dim)
            asc.cast(sine, rounded_sin, asc.RoundMode.CAST_NONE, count=dim)
            asc.muls(rotated, source[half:], -1.0, count=half)
            asc.muls(rotated[half:], source, 1.0, count=half)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(left, source, cosine, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rounded_product, left, asc.RoundMode.CAST_RINT, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(left, rounded_product, asc.RoundMode.CAST_NONE, count=dim)
            asc.mul(right, rotated, sine, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rounded_product, right, asc.RoundMode.CAST_RINT, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(right, rounded_product, asc.RoundMode.CAST_NONE, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(left, left, right, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(result, left, asc.RoundMode.CAST_RINT, count=dim)
        else:
            # Normal model metadata is checked before dispatch. Keep a bad
            # device-side position from reading outside either RoPE table.
            asc.duplicate(result, 0.0, count=dim)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[row * dim:], result, count=dim)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _tensor(value, name, *, bf16_only=False):
    if not isinstance(value, torch.Tensor):
        raise TypeError('%s must be a Tensor' % name)
    allowed = (torch.bfloat16, ) if bf16_only else (torch.bfloat16, torch.float32)
    if value.dtype not in allowed:
        raise TypeError('%s has an unsupported dtype' % name)
    if value.device.type != 'npu' or not value.is_contiguous() or value.numel() == 0:
        raise ValueError('%s must be a nonempty contiguous NPU tensor' % name)


def _output(operation, name, shape, device, *, carry=False, avoid=()):
    if not isinstance(name, str) or not name:
        raise ValueError('name must be a nonempty role identifier')
    result = decode_empty(('hf_bf16', operation, name), shape, dtype=torch.bfloat16, device=device, carry=carry)
    if any(result.data_ptr() == value.data_ptr() for value in avoid):
        result = decode_empty(('hf_bf16', operation, name, 'alternate'), shape, dtype=torch.bfloat16, device=device,
                              carry=carry)
        if any(result.data_ptr() == value.data_ptr() for value in avoid):
            raise RuntimeError('HF BF16 arena output aliases a live input; use distinct role names')
    return result


def canonical_rmsnorm(x, gamma, eps=1e-6, *, name='norm', raw_rsqrt=False, residual_delta=None, packed_output=False):
    """Return BF16 ``BF16(x * inverse_rms) * BF16(gamma)``.

    Variance and normalization use FP32. The inverse uses sqrt/div by default;
    raw_rsqrt selects the unrefined hardware rsqrt explicitly. FP32 input is
    accepted for diagnostic entry points, but output boundaries remain BF16.
    With residual_delta, return the BF16 residual sum and its normalized result.
    """
    _tensor(x, 'x')
    _tensor(gamma, 'gamma')
    if x.ndim < 1 or gamma.ndim != 1 or gamma.shape[0] != x.shape[-1] or x.device != gamma.device:
        raise ValueError('Require x[...,H] and gamma[H] on one device')
    if not math.isfinite(eps) or eps <= 0 or type(raw_rsqrt) is not bool:
        raise ValueError('eps must be finite/positive and raw_rsqrt must be bool')
    hidden = x.shape[-1]
    chunk = min(hidden, _TILE)
    if hidden % 16 or hidden % chunk:
        raise ValueError('RMSNorm width must be 16-aligned and divisible by min(H,256)')
    ub_bytes = hidden * (x.element_size() + gamma.element_size() + 18) + chunk * 8 + 96
    if ub_bytes >= _UB_BYTES:
        raise ValueError('Canonical RMSNorm local buffers exceed 192 KiB')
    rows = x.numel() // hidden
    if packed_output and (x.ndim != 2 or rows % 16 or rows > 65536):
        raise ValueError('Packed BF16 RMSNorm requires complete 16-row fragments and a representable DMA stride')
    add_residual = residual_delta is not None
    if add_residual:
        _tensor(residual_delta, 'residual_delta', bf16_only=True)
        if x.dtype != torch.bfloat16 or residual_delta.shape != x.shape or residual_delta.device != x.device:
            raise ValueError('Fused residual addition requires equal BF16 shapes and devices')
        residual = _output('add', name + '.residual', x.shape, x.device, carry=True, avoid=(x, residual_delta))
    avoid = (x, gamma, residual_delta, residual) if add_residual else (x, gamma)
    result = _output('norm', name, x.shape, x.device, avoid=avoid)
    launch(_canonical_rmsnorm_kernel, min(_MAX_BLOCKS, rows), x.device, x, gamma,
           result, residual_delta if add_residual else x, residual if add_residual else result, rows, hidden, chunk,
           float(eps), x.dtype == torch.bfloat16, gamma.dtype == torch.bfloat16, raw_rsqrt, add_residual, packed_output)
    return (residual, result) if add_residual else result


def canonical_add(x, delta, *, name='residual', carry=True):
    """Return BF16 addition, with explicit role names and two carry slots."""
    _tensor(x, 'x', bf16_only=True)
    _tensor(delta, 'delta', bf16_only=True)
    if x.shape != delta.shape or x.device != delta.device or x.numel() % 16:
        raise ValueError('BF16 addition requires equal shapes/device and a 16-aligned element count')
    if type(carry) is not bool:
        raise TypeError('carry must be bool')
    result = _output('add', name, x.shape, x.device, carry=carry, avoid=(x, delta))
    elements = x.numel()
    tile = _TILE
    if elements >= _MAX_BLOCKS * 8192:
        tile = 8192
    elif elements >= 5120:
        tile = 1024
    blocks = min(_MAX_BLOCKS, (elements + tile - 1) // tile)
    launch(_canonical_add_kernel, blocks, x.device, x, delta, result, elements, tile)
    return result


def canonical_swiglu(gate, up=None, *, name='swiglu'):
    """Return ``BF16(BF16(silu(gate_bf16)) * up_bf16)``."""
    _tensor(gate, 'gate', bf16_only=True)
    joined_width = 0
    if up is None:
        if gate.ndim != 2 or gate.shape[1] < 32 or gate.shape[1] % 32:
            raise ValueError('Joined SwiGLU requires two equal 16-aligned projections per row')
        joined_width = gate.shape[1] // 2
        up = gate
        shape = (gate.shape[0], joined_width)
    else:
        _tensor(up, 'up', bf16_only=True)
        if gate.shape != up.shape or gate.device != up.device or gate.numel() % 16:
            raise ValueError('BF16 SwiGLU requires equal shapes/device and a 16-aligned element count')
        shape = gate.shape
    result = _output('swiglu', name, shape, gate.device, avoid=(gate, up))
    elements = result.numel()
    if not joined_width and gate.ndim == 2 and gate.shape[1] == 17408 and len(gate) >= 128 and elements % 8192 == 0:
        from qwen3_pyasc.kernels.mlp.packed_swiglu import packed_swiglu
        launch(packed_swiglu, 40, gate.device, gate, up, result, elements, 8192)
        return result
    # Each element uses 22 bytes of UB including the explicitly rounded SiLU.
    # Full prefill tensors can use an 8192-element tile (176 KiB per vector core).
    tile = _TILE
    if elements >= _MAX_BLOCKS * 8192:
        tile = 8192
    elif elements >= 17408:
        tile = 2048
    blocks = min(_MAX_BLOCKS, (elements + tile - 1) // tile)
    launch(_canonical_swiglu_kernel, blocks, gate.device, gate, up, result, elements, tile, joined_width)
    return result


def _rope_geometry(x, cos, sin, positions):
    _tensor(x, 'x', bf16_only=True)
    _tensor(cos, 'cos')
    _tensor(sin, 'sin')
    if (x.ndim not in (2, 3) or cos.dtype != torch.float32 or sin.dtype != torch.float32 or cos.ndim != 2
            or sin.shape != cos.shape or cos.device != x.device or sin.device != x.device):
        raise ValueError('Require BF16 x[T,H,D] and matching FP32 cos/sin tables[P,D]')
    tokens, dim = x.shape[0], x.shape[-1]
    heads = 1 if x.ndim == 2 else x.shape[1]
    if dim % 32 or cos.shape[1] != dim or 42 * dim >= _UB_BYTES:
        raise ValueError('RoPE dimension must fit tables/UB and be divisible by 32')
    if (not isinstance(positions, torch.Tensor) or positions.dtype != torch.int32 or positions.device != x.device
            or positions.shape != (tokens, ) or not positions.is_contiguous()):
        raise ValueError('positions must be contiguous int32[T] on the input device')
    return tokens, heads, dim


def canonical_rope(x, cos, sin, positions, *, name='rope'):
    """Apply half-split RoPE with BF16 tables, products and final sum."""
    tokens, heads, dim = _rope_geometry(x, cos, sin, positions)
    result = _output('rope', name, x.shape, x.device, avoid=(x, ))
    launch(_canonical_rope_kernel, min(_MAX_BLOCKS, tokens * heads), x.device, x, cos, sin, positions, result, tokens,
           heads, dim, cos.shape[0])
    return result


def _head_geometry(x, gamma, cos, sin, positions, eps):
    tokens, heads, dim = _rope_geometry(x, cos, sin, positions)
    _tensor(gamma, 'gamma')
    if (gamma.dtype != torch.float32 or gamma.shape != (dim, ) or gamma.device != x.device or not math.isfinite(eps)
            or eps <= 0):
        raise ValueError('Head norm requires matching gamma on the same device and a positive epsilon')
    return tokens, heads


def _normalized_rope(x, gamma, cos, sin, positions, eps, role):
    if x.ndim != 3 or x.shape[1:] not in ((8, 128), (40, 128)) or gamma.dtype != torch.float32:
        normalized = canonical_rmsnorm(x, gamma, eps, name=role + '.norm')
        return canonical_rope(normalized, cos, sin, positions, name=role + '.rope')
    from qwen3_pyasc.kernels.norm_rope.hf_head_rope import head_norm_rope_kernel
    tokens, heads = _head_geometry(x, gamma, cos, sin, positions, eps)
    result = _output('rope', role + '.rope', x.shape, x.device, avoid=(x, ))
    launch(head_norm_rope_kernel, min(40, tokens * heads // 8), x.device, x, gamma, cos, sin, positions, result, tokens,
           heads, cos.shape[0], float(eps))
    return result
