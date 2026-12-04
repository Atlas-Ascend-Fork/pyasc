# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Existing example import path for the shared Cube projection kernels."""

from pyasc_qwen4.projection import WIDE_SPLIT_K, _validated_wide_device, chunk_matmul, matmul_kernel, plan, projection, wide_projection

__all__ = ["chunk_matmul", "matmul_kernel", "plan", "projection", "wide_projection", "WIDE_SPLIT_K"]
