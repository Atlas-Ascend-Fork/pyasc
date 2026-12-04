# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Precision-sensitive PyASC kernels for the Qwen3 BF16 decode path.

Torch supplies tensor metadata and output allocation only. All arithmetic,
casts, position lookups, and data movement happen in the kernels below.
"""

import math

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch

_TILE = 256
_MAX_BLOCKS = 32
_UB_BYTES = 192 * 1024


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _deferred_rmsnorm_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, weighted: asc.GlobalAddress,
                             inverse: asc.GlobalAddress, tokens: asc.ConstExpr[int], hidden: asc.ConstExpr[int],
                             eps: asc.ConstExpr[float]):
    x_gm, gamma_gm = asc.GlobalTensor(), asc.GlobalTensor()
    weighted_gm, inverse_gm = asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    weighted_gm.set_global_buffer(weighted)
    inverse_gm.set_global_buffer(inverse)

    fp32_bytes = hidden * asc.float32.sizeof()
    x_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, hidden)
    gamma_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, fp32_bytes, hidden)
    square_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2 * fp32_bytes, hidden)
    reduce_tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3 * fp32_bytes, hidden)
    weighted_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * fp32_bytes, hidden)
    sum_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 5 * fp32_bytes, 8)
    inverse_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 5 * fp32_bytes + 32, 8)
    weighted_bf16 = asc.LocalTensor(weighted.dtype, asc.TPosition.VECOUT, 5 * fp32_bytes + 64, hidden)

    asc.data_copy(gamma_local, gamma_gm, count=hidden)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in asc.range(asc.get_block_idx(), tokens, asc.get_block_num()):
        asc.data_copy(x_local, x_gm[row * hidden:], count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)

        # The BF16 projection input is x * gamma. The inverse RMS factor is
        # deliberately applied only to the FP32 projection result.
        asc.mul(square_local, x_local, x_local, count=hidden)
        asc.mul(weighted_local, x_local, gamma_local, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(sum_local, square_local, reduce_tmp, count=hidden)
        asc.set_flag(asc.HardEvent.V_S)
        asc.wait_flag(asc.HardEvent.V_S)
        square_sum = sum_local.get_value(0)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.duplicate(inverse_local, square_sum, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(inverse_local, inverse_local, 1.0 / hidden, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(inverse_local, inverse_local, eps, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(sum_local, inverse_local, 0.0, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.rsqrt(inverse_local, inverse_local, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # The hardware reciprocal-square-root estimate needs refinement for
        # FP32 norms. Two Newton steps remove its roughly 1e-3 initial error.
        for _ in asc.range(2):
            asc.mul(reduce_tmp, inverse_local, inverse_local, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(reduce_tmp, reduce_tmp, sum_local, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(reduce_tmp, reduce_tmp, -0.5, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(reduce_tmp, reduce_tmp, 1.5, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(inverse_local, inverse_local, reduce_tmp, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(weighted_bf16, weighted_local, asc.RoundMode.CAST_RINT, count=hidden)

        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(weighted_gm[row * hidden:], weighted_bf16, count=hidden)
        asc.data_copy(inverse_gm[row * 8:], inverse_local, count=8)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _scale_rows_kernel(x: asc.GlobalAddress, inverse: asc.GlobalAddress, out: asc.GlobalAddress,
                       rows: asc.ConstExpr[int], cols: asc.ConstExpr[int], rows_per_scale: asc.ConstExpr[int]):
    x_gm, inverse_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    inverse_gm.set_global_buffer(inverse)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, inverse_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)

    source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, _TILE * asc.float32.sizeof(), _TILE)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        factor = inverse_gm.get_value((row // rows_per_scale) * 8)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        for column in asc.range(0, cols, _TILE):
            count = (cols - column).min(_TILE)
            offset = row * cols + column
            asc.data_copy(source, x_gm[offset:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.muls(result, source, factor, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(out_gm[offset:], result, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _add_fp32_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, out: asc.GlobalAddress, elements: asc.ConstExpr[int]):
    a_gm, b_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a_gm.set_global_buffer(a)
    b_gm.set_global_buffer(b)
    out_gm.set_global_buffer(out)
    tile_bytes = _TILE * asc.float32.sizeof()
    a_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, _TILE)
    b_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, tile_bytes, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 2 * tile_bytes, _TILE)
    for offset in asc.range(asc.get_block_idx() * _TILE, elements, asc.get_block_num() * _TILE):
        count = (elements - offset).min(_TILE)
        asc.data_copy(a_local, a_gm[offset:], count=count)
        asc.data_copy(b_local, b_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.add(result, a_local, b_local, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _rope_positions_kernel(x: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
                           positions: asc.GlobalAddress, out: asc.GlobalAddress, tokens: asc.ConstExpr[int],
                           heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int]):
    x_gm, cos_gm, sin_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    positions_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    cos_gm.set_global_buffer(cos)
    sin_gm.set_global_buffer(sin)
    positions_gm.set_global_buffer(positions)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, positions_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)

    half = head_dim // 2
    fp32_bytes = head_dim * asc.float32.sizeof()
    half_bytes = half * asc.float32.sizeof()
    vector = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, head_dim)
    cosine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, fp32_bytes, head_dim)
    sine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2 * fp32_bytes, head_dim)
    result_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3 * fp32_bytes, head_dim)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * fp32_bytes, half)
    result_bf16 = asc.LocalTensor(out.dtype, asc.TPosition.VECOUT, 4 * fp32_bytes + half_bytes, head_dim)

    for row in asc.range(asc.get_block_idx(), tokens * heads, asc.get_block_num()):
        token = row // heads
        position = positions_gm.get_value(token)
        asc.set_flag(asc.HardEvent.S_MTE2)
        asc.wait_flag(asc.HardEvent.S_MTE2)
        asc.data_copy(vector, x_gm[row * head_dim:], count=head_dim)
        asc.data_copy(cosine, cos_gm[position * head_dim:], count=head_dim)
        asc.data_copy(sine, sin_gm[position * head_dim:], count=head_dim)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)

        # NeoX half-split: [-x_hi, x_lo] is multiplied by sin.
        asc.mul(result_fp32, vector, cosine, count=half)
        asc.mul(scratch, vector[half:], sine, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(result_fp32, result_fp32, scratch, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result_fp32[half:], vector[half:], cosine[half:], count=half)
        asc.mul(scratch, vector, sine[half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(result_fp32[half:], result_fp32[half:], scratch, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result_bf16, result_fp32, asc.RoundMode.CAST_RINT, count=head_dim)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[row * head_dim:], result_bf16, count=head_dim)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _require(value: torch.Tensor, dtype: torch.dtype, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if not value.is_contiguous() or value.device.type not in ("cpu", "npu"):
        raise ValueError(f"{name} must be contiguous on CPU or NPU")


def _cores(units: int) -> int:
    return min(_MAX_BLOCKS, max(1, units))


def deferred_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 ``x * gamma`` and FP32 ``rsqrt(mean(x*x)+eps)`` repeated 8 times.

    Decode applies the inverse after the matrix projection.
    ``x`` is ``[T,H]`` and ``gamma`` is ``[H]``.
    """
    _require(x, torch.float32, "x")
    _require(gamma, torch.float32, "gamma")
    if x.ndim != 2 or gamma.ndim != 1 or x.shape[0] < 1 or x.shape[1] != gamma.shape[0]:
        raise ValueError("require x[T,H] and gamma[H] with T,H > 0")
    tokens, hidden = x.shape
    if hidden % 16 or 22 * hidden + 64 > _UB_BYTES:
        raise ValueError("H must be 16-aligned and fit the 192 KiB vector buffer")
    if x.device != gamma.device:
        raise ValueError("x and gamma must be on the same device")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    weighted = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    inverse = torch.empty((tokens, 8), dtype=torch.float32, device=x.device)
    launch(_deferred_rmsnorm_kernel, _cores(tokens), x.device, x, gamma, weighted, inverse, tokens, hidden, eps)
    return weighted, inverse


def scale_rows(x: torch.Tensor, inverse: torch.Tensor, rows_per_scale: int = 1) -> torch.Tensor:
    """Scale FP32 ``x[R,C]`` row ``r`` by ``inverse[r//rows_per_scale,0]``."""
    _require(x, torch.float32, "x")
    _require(inverse, torch.float32, "inverse")
    if x.ndim != 2 or min(x.shape) < 1 or inverse.ndim != 2 or inverse.shape[1] != 8:
        raise ValueError("require nonempty x[R,C] and inverse[T,8]")
    if not isinstance(rows_per_scale, int) or rows_per_scale < 1:
        raise ValueError("rows_per_scale must be a positive integer")
    rows, cols = x.shape
    if cols % 8 or inverse.shape[0] * rows_per_scale < rows:
        raise ValueError("C must be 8-aligned and inverse must cover every row")
    if x.device != inverse.device:
        raise ValueError("x and inverse must be on the same device")
    out = torch.empty((rows, cols), dtype=torch.float32, device=x.device)
    launch(_scale_rows_kernel, _cores(rows), x.device, x, inverse, out, rows, cols, rows_per_scale)
    return out


def add_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return the elementwise FP32 sum of equally shaped contiguous tensors."""
    _require(a, torch.float32, "a")
    _require(b, torch.float32, "b")
    if a.shape != b.shape or a.numel() < 1 or a.device != b.device:
        raise ValueError("a and b must have the same nonempty shape and device")
    out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    launch(_add_fp32_kernel, _cores((a.numel() + _TILE - 1) // _TILE), a.device, a, b, out, a.numel())
    return out


def rope_positions(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply FP32 NeoX half-split RoPE, then CAST_RINT to BF16.

    ``x`` is ``[T,heads,D]``; ``positions[t]`` selects row ``t``'s RoPE
    coefficients from the FP32 ``[max_context,D]`` tables.
    """
    _require(x, torch.float32, "x")
    _require(cos, torch.float32, "cos")
    _require(sin, torch.float32, "sin")
    _require(positions, torch.int32, "positions")
    if x.ndim != 3 or min(x.shape) < 1 or x.shape[2] % 16:
        raise ValueError("x must have shape [T,heads,D] with 16-aligned D")
    if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[0] < 1 or cos.shape[1] != x.shape[2]:
        raise ValueError("cos and sin must have shape [max_context,D]")
    if positions.shape != (x.shape[0], ):
        raise ValueError("positions must have shape [T]")
    if any(tensor.device != x.device for tensor in (cos, sin, positions)):
        raise ValueError("RoPE inputs must be on the same device")
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    launch(_rope_positions_kernel, _cores(x.shape[0] * x.shape[1]), x.device, x, cos, sin, positions, out, x.shape[0],
           x.shape[1], x.shape[2])
    return out
