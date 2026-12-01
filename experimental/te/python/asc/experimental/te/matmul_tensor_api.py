# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deprecated compatibility shim for the old static Tensor API source generator.

The matmul Tensor API sample is now authored as a real pyasc DSL kernel in
``examples/tensor_api/06_matmul_tensor_api/matmul_tensor_api.py`` and compiled
through ``@asc.jit``. This module intentionally does not emit prewritten
Ascend C source.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StaticMatmulTensorApiConfig:
    m: int = 512
    k: int = 512
    n: int = 1024
    base_m: int = 128
    base_k: int = 64
    base_n: int = 256


def _removed_static_generator():
    raise RuntimeError("The static matmul Tensor API source generator was removed. "
                       "Use examples/tensor_api/06_matmul_tensor_api/matmul_tensor_api.py, "
                       "which defines the operator with asc.jit and asc.experimental.te DSL calls.")


def emit_static_matmul_tensor_api_source(config=None):
    _removed_static_generator()


def write_static_matmul_tensor_api_project(output_dir, config=None):
    _removed_static_generator()


__all__ = [
    "StaticMatmulTensorApiConfig",
    "emit_static_matmul_tensor_api_source",
    "write_static_matmul_tensor_api_project",
]
