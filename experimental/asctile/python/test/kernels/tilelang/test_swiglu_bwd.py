# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Additional small tests for AscTile SwiGLU backward.

Reference: https://github.com/deepseek-ai/TileKernels/blob/main/tile_kernels/quant/swiglu_backward_asc.py
"""

import pytest

from ...target.tilelang.test_swiglu_bwd import run_small_case

# (fmt, counts, alignment, with_weight, routed_scaling_factor, clamp_value, do_recompute, out_type)
# out_type overrides the output dtype; None keeps the input-derived default.
SMALL_CONFIGS = [
    ("bf16", (), 8, False, None, None, False, None),
    ("bf16", (), 8, True, None, None, True, None),
    ("bf16", (), 8, True, 2.5, 0.5, False, None),
    ("bf16", (11, ), 8, True, 2.5, 0.5, True, None),
    ("bf16", (5, 0, 7), 8, False, None, None, True, None),
    ("bf16", (8, 4, 0, 12), 8, True, 2.5, 0.5, False, None),
    ("bf16", (), 8, False, None, None, False, "fp32"),
    ("bf16", (5, 0, 7), 8, True, 2.5, 0.5, True, "fp32"),
    ("fp32", (), 8, False, None, None, False, None),
    ("fp32", (), 8, True, 2.5, 0.5, True, None),
    ("fp32", (5, 0, 7), 8, False, None, None, True, None),
    ("fp32", (11, ), 8, True, None, 0.5, False, None),
]


@pytest.mark.parametrize("config", SMALL_CONFIGS)
def test_swiglu_bwd_small(config, profiler, runs):
    run_small_case(config, runs=runs, profiler=profiler)
