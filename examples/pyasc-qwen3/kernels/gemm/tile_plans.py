# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fixed Qwen3-8B projection layouts and measured Cube tile sizes on Ascend 910B4."""

# Shape maps to weight panel, narrow and batched decode tiles, and prefill M/N/K.
# (N, K) -> (panel, (narrow_kern, n, k), (batch_kern, n, k), (tm, tn, tk)); panel=0 is full NZ.
# Rows: QKV (6144,4096), gate+up (24576,4096), gate/up (12288,4096), O (4096,4096),
# down (4096,12288), lm_head (151936,4096). (0, 0) lets decode_matmul pick tiles.
PLANS = {
    (6144, 4096): (512, ("direct", 64, 256), ("direct", 128, 128), (256, 128, 128)),
    (24576, 4096): (512, ("direct", 128, 128), ("direct", 256, 64), (256, 128, 128)),
    (12288, 4096): (256, ("direct", 128, 128), ("direct", 256, 64), (256, 128, 128)),
    (4096, 4096): (0, ("direct", 128, 128), ("nz_decode", 0, 0), (256, 128, 128)),
    (4096, 12288): (0, ("direct", 256, 64), ("nz_decode", 0, 0), (128, 256, 128)),
    (151936, 4096): (128, ("direct", 64, 256), ("direct", 64, 256), (128, 128, 128)),
}

# (N, K, m_bucket) -> (tm, width, step, n_swizzle_group, use_zz_input).
MACRO_RULES = {(24576, 4096, 4096): (256, 128, 128, 4, True)}
