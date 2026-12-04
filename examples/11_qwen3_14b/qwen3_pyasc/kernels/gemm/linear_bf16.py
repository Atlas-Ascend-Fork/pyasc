# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyASC BF16 Cube projections, with BF16 or FP32 output and IO/OI weights."""

from typing import Tuple
from functools import lru_cache

import torch

import asc
import asc.lib.host as host
import asc.lib.runtime as rt
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.tensor_ops import pad_rows
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument

_WORKSPACE_BYTES = 16 * 1024 * 1024
_ROW_ALIGN = 16
_WORKSPACES = {}


def _workspace(device):
    # launch() synchronizes the independent ACL stream before returning, so
    # this serial functional runner can safely reuse one scratch allocation.
    key = str(device)
    if key not in _WORKSPACES:
        _WORKSPACES[key] = torch.empty((_WORKSPACE_BYTES, ), dtype=torch.uint8, device=device)
    return _WORKSPACES[key]


@asc.jit
def _offsets(tiling: asc.adv.TCubeTiling, block_idx: int,
             transpose_b: asc.ConstExpr[bool]) -> Tuple[int, int, int, int, int, int]:
    m_blocks = tiling.m.ceildiv(tiling.single_core_m)
    m_index = block_idx % m_blocks
    n_index = block_idx // m_blocks
    a_offset = m_index * tiling.k_a * tiling.single_core_m
    b_offset = n_index * tiling.single_core_n
    if transpose_b:
        b_offset = b_offset * tiling.k_b
    c_offset = m_index * tiling.n * tiling.single_core_m + n_index * tiling.single_core_n
    bias_offset = n_index * tiling.single_core_n
    tail_m = tiling.m - m_index * tiling.single_core_m
    if tail_m <= 0 or tail_m >= tiling.single_core_m:
        tail_m = tiling.single_core_m
    tail_n = tiling.n - n_index * tiling.single_core_n
    if tail_n <= 0 or tail_n >= tiling.single_core_n:
        tail_n = tiling.single_core_n
    return a_offset, b_offset, c_offset, bias_offset, tail_m, tail_n


@asc.jit(matmul_cube_only=True)
def _linear_kernel(x: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress, bias: asc.GlobalAddress,
                   tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress, transpose_b: asc.ConstExpr[bool]):
    if asc.ascend_is_aic():
        x_gm = asc.GlobalTensor()
        weight_gm = asc.GlobalTensor()
        output_gm = asc.GlobalTensor()
        bias_gm = asc.GlobalTensor()
        x_gm.set_global_buffer(x)
        weight_gm.set_global_buffer(weight)
        output_gm.set_global_buffer(output)
        bias_gm.set_global_buffer(bias)

        pipe = asc.TPipe()
        matmul = asc.adv.Matmul(
            a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x_gm.dtype, False),
            b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, weight_gm.dtype, transpose_b),
            c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, output_gm.dtype),
            bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bias_gm.dtype),
        )
        asc.adv.register_matmul(pipe, workspace, matmul, tiling)
        m_blocks = tiling.m.ceildiv(tiling.single_core_m)
        n_blocks = tiling.n.ceildiv(tiling.single_core_n)
        for tile_id in asc.range(asc.get_block_idx(), m_blocks * n_blocks, tiling.used_core_num):
            a_offset, b_offset, c_offset, bias_offset, tail_m, tail_n = _offsets(tiling, tile_id, transpose_b)
            matmul.set_org_shape(tiling.m, tiling.n, tiling.k_a, tiling.k_b)
            matmul.set_tensor_a(x_gm[a_offset:], False)
            matmul.set_tensor_b(weight_gm[b_offset:], transpose_b)
            if tiling.is_bias:
                matmul.set_bias(bias_gm[bias_offset:])
            matmul.set_tail(tail_m, tail_n)
            matmul.iterate_all(output_gm[c_offset:])
        matmul.end()
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _build_tiling(m: int, n: int, k: int, with_bias: bool, transpose_b: bool,
                  output_dtype: torch.dtype) -> asc.adv.TCubeTiling:
    from qwen3_pyasc.runtime.qwen_launch_args import _argument_scope
    from asc.lib.runtime import state
    device, soc = rt.current_device(), rt.get_soc_version()
    scope = _argument_scope.get()
    key = (device, soc, state.lib, rt.device_info)
    cached = getattr(scope, '_qwen_matmul_device_info', None) if scope is not None else None
    if cached is None or cached[0] != key:
        core_count = max(1,
                         int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
        if scope is not None:
            scope._qwen_matmul_device_info = (key, core_count)
    else:
        core_count = cached[1]
    return _cached_tiling(m, n, k, with_bias, transpose_b, output_dtype, device, soc, core_count)


@lru_cache(maxsize=128)
def _cached_tiling(m: int, n: int, k: int, with_bias: bool, transpose_b: bool, output_dtype: torch.dtype,
                   device_id: int, soc, core_count: int) -> asc.adv.TCubeTiling:
    # Cached tilings are private read-only launch metadata. Device, SoC and core
    # count are part of the key; model callers never mutate the returned struct.
    builder = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    builder.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    builder.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, transpose_b)
    c_dtype = host.DataType.DT_FLOAT if output_dtype == torch.float32 else host.DataType.DT_BF16
    builder.set_c_type(host.TPosition.GM, host.CubeFormat.ND, c_dtype)
    builder.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    builder.set_dim(core_count)
    builder.set_org_shape(m, n, k)
    builder.set_shape(m, n, k)
    builder.enable_bias(with_bias)
    builder.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if builder.get_tiling(tiling) != 0 or tiling.used_core_num <= 0:
        raise RuntimeError(f"BF16 matmul tiling failed for {(m, n, k)}")
    return tiling


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, transpose_b: bool,
            output_dtype: torch.dtype) -> torch.Tensor:
    """Project BF16 x[M,K] using weight[N,K], including M=1 decode.

    N and K must be multiples of 16. The first dimension is padded to 16 so
    the same Cube kernel handles both the decode row and prefill tiles.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch tensors")
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("x and weight must be matrices")
    n, weight_k = (weight.shape[0], weight.shape[1]) if transpose_b else (weight.shape[1], weight.shape[0])
    if x.shape[1] != weight_k:
        raise ValueError("input and weight K dimensions differ")
    if min(x.shape[0], x.shape[1], n) <= 0:
        raise ValueError("M, N and K must be positive")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("BF16 projection requires BF16 x and weight")
    if x.device != weight.device or x.device.type not in ("cpu", "npu"):
        raise ValueError("x and weight must be on the same CPU or NPU device")
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("output_dtype must be BF16 or FP32")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x and weight must be contiguous; no implicit device copies")
    if n % 16 or x.shape[1] % 16:
        raise ValueError("N and K must be multiples of 16")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.shape != (n, ):
            raise ValueError("bias must have shape [N]")
        if bias.device != x.device or bias.dtype != torch.float32:
            raise TypeError("bias must be FP32 on the input device")
        if not bias.is_contiguous():
            raise ValueError("bias must be contiguous")

    m, k = x.shape
    padded_m = (m + _ROW_ALIGN - 1) // _ROW_ALIGN * _ROW_ALIGN
    x_launch = x if padded_m == m else pad_rows(x, padded_m)
    output = torch.empty((padded_m, n), dtype=output_dtype, device=x.device)
    bias_launch = torch.empty((n, ), dtype=torch.float32, device=x.device) if bias is None else bias
    workspace = _workspace(x.device)
    tiling = _build_tiling(padded_m, n, k, bias is not None, transpose_b, output_dtype)
    readonly_launch_argument(tiling)
    launch(_linear_kernel, tiling.used_core_num, x.device, x_launch, weight, output, bias_launch, tiling, workspace,
           transpose_b)
    return output[:m]


def linear_bf16(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
                output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Project x[M,K] with OI weight[N,K], without Torch device computation."""
    return _linear(x, weight, bias, True, output_dtype)


def linear_bf16_io(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
                   output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Project x[M,K] directly with an IO-layout weight[K,N]."""
    return _linear(x, weight, bias, False, output_dtype)
