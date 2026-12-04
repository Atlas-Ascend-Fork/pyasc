# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyAsc A8W8 quantization and projection kernels for Qwen3.

The input to activation quantization is already BF16. Each row uses
``amax=max(max(abs(x.float())),1e-4)``, ``scale=amax/127``, nearest-even
rounding, and the symmetric range [-127,127]. Weights use INT8 IO layout
with one FP32 scale per output column. Down projection remains BF16 in
the referenced Qwen3 A8W8 model.

Torch supplies allocation and metadata only. This module has no CPU
numeric fallback; the validation script supplies an independent golden.
"""

import math

import torch

import asc
import asc.lib.host as host
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _offsets

_TILE = 256
_MAX_BLOCKS = 32
_WORKSPACE_BYTES = 16 * 1024 * 1024


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _quantize_per_row_kernel(x: asc.GlobalAddress, quantized: asc.GlobalAddress, scales: asc.GlobalAddress,
                             rows: asc.ConstExpr[int], width: asc.ConstExpr[int], amax_eps: asc.ConstExpr[float]):
    x_gm, quantized_gm, scales_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    quantized_gm.set_global_buffer(quantized)
    scales_gm.set_global_buffer(scales)
    # INT32 -> FP16 uses the device DEQSCALE register even for unit scaling.
    asc.set_deq_scale(1.0)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)

    source = asc.LocalTensor(x.dtype, asc.TPosition.VECIN, 0, _TILE)
    source_float = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 512, _TILE)
    absolute = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1536, _TILE)
    reduce_tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2560, _TILE)
    reduce_out = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3584, 8)
    rounded = asc.LocalTensor(asc.int32, asc.TPosition.VECCALC, 3616, _TILE)
    rounded_half = asc.LocalTensor(asc.float16, asc.TPosition.VECCALC, 4640, _TILE)
    output = asc.LocalTensor(asc.int8, asc.TPosition.VECOUT, 5152, _TILE)
    scale_out = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 5408, 8)

    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        # Keep the loop-carried scalar a runtime FP32 PlainValue.
        amax = row.cast(asc.float32) * 0.0 + amax_eps
        for column in asc.range(0, width, _TILE):
            count = (width - column).min(_TILE)
            asc.data_copy(source, x_gm[row * width + column:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source_float, source, asc.RoundMode.CAST_NONE, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.abs(absolute, source_float, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.reduce_max(reduce_out, absolute, reduce_tmp, count=count)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            amax = amax.max(reduce_out.get_value(0))
            asc.set_flag(asc.HardEvent.S_MTE2)
            asc.wait_flag(asc.HardEvent.S_MTE2)
            asc.set_flag(asc.HardEvent.V_MTE2)
            asc.wait_flag(asc.HardEvent.V_MTE2)

        # Compute 127 / amax with a single FP32 division before scaling the row.
        # Reciprocal followed by multiply has a different double rounding at
        # half-way boundaries and must not replace this scalar expression.
        quant_scale = 127.0 / amax
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.duplicate(scale_out, amax / 127.0, count=8)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(scales_gm[row * 8:], scale_out, count=8)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)

        for column in asc.range(0, width, _TILE):
            count = (width - column).min(_TILE)
            asc.data_copy(source, x_gm[row * width + column:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source_float, source, asc.RoundMode.CAST_NONE, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(source_float, source_float, quant_scale, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Clamping to integral bounds commutes with nearest-even rounding.
            # Clamp in FP32 to avoid relying on integer-vector Maxs/ Mins.
            asc.maxs(source_float, source_float, -127.0, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mins(source_float, source_float, 127.0, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rounded, source_float, asc.RoundMode.CAST_RINT, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # All integers in [-127,127] are exactly representable in FP16.
            asc.cast(rounded_half, rounded, asc.RoundMode.CAST_ROUND, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(output, rounded_half, asc.RoundMode.CAST_TRUNC, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(quantized_gm[row * width + column:], output, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _pad_int8_rows_kernel(x: asc.GlobalAddress, padded: asc.GlobalAddress, rows: asc.ConstExpr[int],
                          padded_rows: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    x_gm, padded_gm = asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    padded_gm.set_global_buffer(padded)
    row_bytes = asc.LocalTensor(asc.int8, asc.TPosition.VECCALC, 0, _TILE)
    # Duplicate supports the INT16 view; DMA interprets the same UB as INT8.
    row_words = asc.LocalTensor(asc.int16, asc.TPosition.VECCALC, 0, _TILE // 2)
    for row in asc.range(asc.get_block_idx(), padded_rows, asc.get_block_num()):
        for column in asc.range(0, width, _TILE):
            count = (width - column).min(_TILE)
            if row < rows:
                asc.data_copy(row_bytes, x_gm[row * width + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                asc.duplicate(row_words, 0, count=count // 2)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(padded_gm[row * width + column:], row_bytes, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True)
def _matmul_int8_io_kernel(x: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress,
                           tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress):
    if asc.ascend_is_aic():
        x_gm, weight_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        x_gm.set_global_buffer(x)
        weight_gm.set_global_buffer(weight)
        output_gm.set_global_buffer(output)
        pipe = asc.TPipe()
        matmul = asc.adv.Matmul(
            a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x_gm.dtype, False),
            b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, weight_gm.dtype, False),
            c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, output_gm.dtype),
        )
        asc.adv.register_matmul(pipe, workspace, matmul, tiling)
        m_blocks = tiling.m.ceildiv(tiling.single_core_m)
        n_blocks = tiling.n.ceildiv(tiling.single_core_n)
        for tile_id in asc.range(asc.get_block_idx(), m_blocks * n_blocks, tiling.used_core_num):
            a_offset, b_offset, c_offset, _, tail_m, tail_n = _offsets(tiling, tile_id, False)
            matmul.set_org_shape(tiling.m, tiling.n, tiling.k_a, tiling.k_b)
            matmul.set_tensor_a(x_gm[a_offset:], False)
            matmul.set_tensor_b(weight_gm[b_offset:], False)
            matmul.set_tail(tail_m, tail_n)
            matmul.iterate_all(output_gm[c_offset:])
        matmul.end()
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _dequantize_per_channel_kernel(accumulator: asc.GlobalAddress, activation_scales: asc.GlobalAddress,
                                   weight_scales: asc.GlobalAddress, output: asc.GlobalAddress,
                                   rows: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    acc_gm, row_scale_gm = asc.GlobalTensor(), asc.GlobalTensor()
    col_scale_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor()
    acc_gm.set_global_buffer(accumulator)
    row_scale_gm.set_global_buffer(activation_scales)
    col_scale_gm.set_global_buffer(weight_scales)
    output_gm.set_global_buffer(output)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, row_scale_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)
    acc_local = asc.LocalTensor(asc.int32, asc.TPosition.VECIN, 0, _TILE)
    col_scale = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 1024, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 2048, _TILE)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        scale = row_scale_gm.get_value(row * 8)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        for column in asc.range(0, width, _TILE):
            count = (width - column).min(_TILE)
            asc.data_copy(acc_local, acc_gm[row * width + column:], count=count)
            asc.data_copy(col_scale, col_scale_gm[column:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(result, acc_local, asc.RoundMode.CAST_NONE, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Apply the column scale before the row scale to preserve FP32 rounding.
            asc.mul(result, result, col_scale, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(result, result, scale, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * width + column:], result, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _require(value: torch.Tensor, dtype: torch.dtype, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f'{name} must have dtype {dtype}')
    if value.device.type not in ('cpu', 'npu') or not value.is_contiguous():
        raise ValueError(f'{name} must be contiguous on CPU or NPU')
    if value.data_ptr() % 32:
        raise ValueError(f'{name} base must be 32-byte aligned')


def _cores(rows: int) -> int:
    return min(_MAX_BLOCKS, max(1, rows))


def quantize_per_row(x: torch.Tensor, amax_eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 x[M,K] -> INT8 q[M,K], FP32 scales[M,8] (eight repeated lanes).

    K must be a multiple of 32, covering Qwen3's H=5120 and I=17408.
    The repeated scale lanes let every row use an aligned 32-byte DMA.
    Input values must be finite.
    """
    _require(x, torch.bfloat16, 'x')
    if x.ndim != 2 or min(x.shape) < 1 or x.shape[1] % 32:
        raise ValueError('x must have positive shape [M,K] with 32-aligned K')
    if not math.isfinite(amax_eps) or amax_eps <= 0:
        raise ValueError('amax_eps must be finite and positive')
    quantized = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scales = torch.empty((x.shape[0], 8), dtype=torch.float32, device=x.device)
    launch(_quantize_per_row_kernel, _cores(x.shape[0]), x.device, x, quantized, scales, x.shape[0], x.shape[1],
           amax_eps)
    return quantized, scales


def _build_tiling(m: int, n: int, k: int):
    cores = max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
    builder = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    builder.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_INT8, False)
    builder.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_INT8, False)
    builder.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_INT32)
    builder.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_INT32)
    builder.set_dim(cores)
    builder.set_org_shape(m, n, k)
    builder.set_shape(m, n, k)
    builder.enable_bias(False)
    builder.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if builder.get_tiling(tiling) != 0 or tiling.used_core_num <= 0:
        raise RuntimeError(f'INT8 matmul tiling failed for {(m,n,k)}')
    return tiling


def matmul_int8_io(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """INT8 x[M,K] @ IO weight[K,N] -> INT32 accumulator[M,N].

    The decode M tail is padded to 16 with a PyASC kernel. K and N must be
    32-aligned; no INT8 dequantization is delegated to the Cube API.
    """
    _require(x, torch.int8, 'x')
    _require(weight, torch.int8, 'weight')
    if x.ndim != 2 or weight.ndim != 2 or min(x.shape) < 1 or min(weight.shape) < 1:
        raise ValueError('x and weight must be nonempty matrices')
    if x.shape[1] != weight.shape[0] or x.shape[1] % 32 or weight.shape[1] % 32:
        raise ValueError('require x[M,K], weight[K,N] with 32-aligned K and N')
    if x.device != weight.device:
        raise ValueError('x and weight must be on the same device')
    m, k = x.shape
    n = weight.shape[1]
    padded_rows = ((m + 15) // 16) * 16
    x_launch = x
    if padded_rows != m:
        x_launch = torch.empty((padded_rows, k), dtype=torch.int8, device=x.device)
        launch(_pad_int8_rows_kernel, _cores(padded_rows), x.device, x, x_launch, m, padded_rows, k)
    output = torch.empty((padded_rows, n), dtype=torch.int32, device=x.device)
    workspace = torch.empty((_WORKSPACE_BYTES, ), dtype=torch.uint8, device=x.device)
    tiling = _build_tiling(padded_rows, n, k)
    launch(_matmul_int8_io_kernel, tiling.used_core_num, x.device, x_launch, weight, output, tiling, workspace)
    return output[:m]


def dequantize_per_channel(accumulator: torch.Tensor, activation_scales: torch.Tensor,
                           weight_scales: torch.Tensor) -> torch.Tensor:
    """FP32(acc[M,N]) * weight_scales[N] * activation_scales[M,0]."""
    _require(accumulator, torch.int32, 'accumulator')
    _require(activation_scales, torch.float32, 'activation_scales')
    _require(weight_scales, torch.float32, 'weight_scales')
    if accumulator.ndim != 2 or min(accumulator.shape) < 1 or accumulator.shape[1] % 8:
        raise ValueError('accumulator must be nonempty [M,N] with 8-aligned N')
    rows, width = accumulator.shape
    if activation_scales.shape != (rows, 8) or weight_scales.shape != (width, ):
        raise ValueError('require activation_scales[M,8] and weight_scales[N]')
    if activation_scales.device != accumulator.device or weight_scales.device != accumulator.device:
        raise ValueError('all dequantization tensors must be on the same device')
    output = torch.empty(accumulator.shape, dtype=torch.float32, device=accumulator.device)
    launch(_dequantize_per_channel_kernel, _cores(rows), accumulator.device, accumulator, activation_scales,
           weight_scales, output, rows, width)
    return output


def linear_a8w8_io(x: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor) -> torch.Tensor:
    """BF16 activation -> dynamic A8W8 IO projection -> FP32 output."""
    quantized, activation_scales = quantize_per_row(x)
    accumulator = matmul_int8_io(quantized, weight)
    return dequantize_per_channel(accumulator, activation_scales, weight_scales)
