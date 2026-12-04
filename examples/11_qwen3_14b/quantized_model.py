# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public imports for qwen3_pyasc.model.quantized_model."""

from qwen3_pyasc.model.quantized_model import (
    A8W8ContractWeights,
    A8W8PagedQwen3Runner,
    dequantize_weight_bf16,
    head_norm_gamma_first,
    load_a8w8_weights,
)

__all__ = [
    "A8W8ContractWeights",
    "A8W8PagedQwen3Runner",
    "dequantize_weight_bf16",
    "head_norm_gamma_first",
    "load_a8w8_weights",
]
