# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Operator adapters used by the Qwen3-14B model example.

The PyAsc implementation reuses the kernels from the standalone examples.
The launchers synchronize PyTorch tensor preparation with PyAsc's independent
ACL stream before each kernel launch.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
from pathlib import Path
import sys

import torch

from qwen3_pyasc.runtime.launch import launch


def _check_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> None:
    if not isinstance(x, torch.Tensor) or not isinstance(gamma, torch.Tensor):
        raise TypeError("x and gamma must be torch.Tensor instances")
    if x.dtype != torch.float32 or gamma.dtype != torch.float32:
        raise TypeError("RMSNorm requires float32 x and gamma")
    if x.ndim < 1 or gamma.ndim != 1 or x.shape[-1] != gamma.numel():
        raise ValueError("require x[..., H] and gamma[H]")
    if x.numel() == 0 or gamma.numel() == 0:
        raise ValueError("RMSNorm inputs must be nonempty")
    if x.device != gamma.device:
        raise ValueError("x and gamma must be on the same device")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def _check_swiglu(gate: torch.Tensor, up: torch.Tensor) -> None:
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("gate and up must be torch.Tensor instances")
    if gate.dtype != torch.float32 or up.dtype != torch.float32:
        raise TypeError("SwiGLU requires float32 gate and up")
    if gate.shape != up.shape or gate.numel() == 0:
        raise ValueError("gate and up must have the same nonempty shape")
    if gate.device != up.device:
        raise ValueError("gate and up must be on the same device")


@lru_cache(maxsize=None)
def _example_module(directory: str, filename: str):
    """Load a numbered example without changing the process import path."""
    source = Path(__file__).resolve().parents[3] / directory / filename
    module_name = f"_qwen3_pyasc_{directory.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load PyAsc example: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


class TorchOps:
    """Float32 PyTorch reference operations, useful for CPU verification."""

    @staticmethod
    def rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        _check_rmsnorm(x, gamma, eps)
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gamma

    @staticmethod
    def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        _check_swiglu(gate, up)
        return gate * torch.sigmoid(gate) * up


class PyAscOps:
    """Launch PyASC RMSNorm/SwiGLU, including PyASC buffer preparation."""

    def __init__(self, backend="Model", platform=None, device_id=None):
        import asc.runtime.config as config
        self.backend = config.Backend(backend)
        self.platform = platform
        config.set_platform(self.backend, platform, device_id=device_id)
        self._device_type = "npu" if self.backend == config.Backend.NPU else "cpu"

    def _check_device(self, tensor: torch.Tensor) -> None:
        if tensor.device.type != self._device_type:
            raise ValueError(f"{self.backend.value} backend requires {self._device_type} tensors")

    def rmsnorm(self, x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        _check_rmsnorm(x, gamma, eps)
        self._check_device(x)
        example = _example_module("08_rmsnorm", "rmsnorm.py")
        if not x.is_contiguous() or not gamma.is_contiguous():
            raise ValueError("RMSNorm inputs must be contiguous")
        total_length, hidden_size = x.numel(), gamma.numel()
        cores, block_length, rows_per_core = example.compute_rmsnorm_launch_params(total_length, hidden_size)
        from qwen3_pyasc.kernels.tensor_ops import pad_rows
        padded_rows = cores * block_length // hidden_size
        x_pad = x.view(-1) if padded_rows == total_length // hidden_size else pad_rows(
            x.view(-1, hidden_size), padded_rows).view(-1)
        y_pad = torch.empty(x_pad.shape, dtype=x.dtype, device=x.device)
        # H=5120 needs enough UB headroom for RMSNorm's internal temporaries.
        max_rows = 1 if hidden_size >= 2048 else example._rows_per_call(hidden_size)
        basic_block = example.can_use_basic_block(hidden_size, max_rows)
        launch(example.rmsnorm_kernel, cores, x.device, x_pad, y_pad, gamma, block_length, hidden_size, eps,
               rows_per_core, max_rows, basic_block)
        return y_pad[:total_length].reshape(x.shape)

    def swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        _check_swiglu(gate, up)
        self._check_device(gate)
        example = _example_module("07_swiglu", "swiglu.py")
        if not gate.is_contiguous() or not up.is_contiguous():
            raise ValueError("SwiGLU inputs must be contiguous")
        total_length = gate.numel()
        cores, block_length, tile_length = example.compute_launch_params(total_length, gate.element_size())
        padded_len = cores * block_length
        from qwen3_pyasc.kernels.tensor_ops import concat_flat, copy_tensor, zeros

        def pad(value):
            if value.numel() == padded_len:
                return value.view(-1)
            result = zeros((padded_len, ), value.dtype, value.device)
            copy_tensor(value, result[:value.numel()])
            return result

        fused = concat_flat((pad(gate), pad(up)))
        y_pad = torch.empty((padded_len, ), dtype=gate.dtype, device=gate.device)
        launch(example.swiglu_kernel, cores, gate.device, fused, y_pad, block_length, tile_length, padded_len)
        return y_pad[:total_length].reshape(gate.shape)
