# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Additional correctness and L2-policy tests for AscTile SwiGLU forward.

Reference: https://gitcode.com/cann/ops-tilelang/blob/master/src/cann_ops_tilelang/quant/swiglu_forward_kernel.py
"""

import pytest

from ...target.tilelang.test_swiglu_fwd import run_swiglu_test

# (counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16)
SMALL_CONFIGS = [
    ((), 8, False, None, None, True),
    ((), 8, True, None, None, False),
    ((), 8, True, 2.5, None, True),
    ((), 8, False, None, 0.5, True),
    ((), 8, True, 2.5, 0.5, False),
    ((11, ), 8, False, None, None, True),
    ((11, ), 8, True, 2.5, 0.5, True),
    ((5, 0, 7), 8, False, None, None, True),
    ((5, 0, 7), 8, True, None, 0.5, False),
    ((5, 0, 7), 8, True, 2.5, 0.5, True),
    ((5, 0, 7), 8, False, None, None, False),
    ((8, 4, 0, 12), 8, True, 2.5, 0.5, True),
]


@pytest.mark.parametrize("counts,alignment,with_weight,routed_scaling_factor,clamp_value,out_bf16", SMALL_CONFIGS)
def test_swiglu_fwd_small(profiler, runs, counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16):
    run_swiglu_test(64, counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16, profiler=profiler,
                    runs=runs)


# Every L2 flag combination must produce the same results as the default caching policy.
# (counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16)
L2_BASE_CONFIGS = [
    ((), 8, False, None, 0.5, True),
    ((), 8, True, None, None, False),
    ((5, 0, 7), 8, True, 2.5, 0.5, True),
]

L2_FLAG_COMBOS = [(False, True), (True, False), (False, False)]


@pytest.mark.parametrize("l2_x,l2_out", L2_FLAG_COMBOS)
@pytest.mark.parametrize("counts,alignment,with_weight,routed_scaling_factor,clamp_value,out_bf16", L2_BASE_CONFIGS)
def test_swiglu_fwd_l2_bypass(profiler, runs, counts, alignment, with_weight, routed_scaling_factor, clamp_value,
                              out_bf16, l2_x, l2_out):
    run_swiglu_test(64, counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16, l2_x=l2_x,
                    l2_out=l2_out, profiler=profiler, runs=runs)
    # hidden=1024 exercises the multi-core (16) path with the same flags.
    run_swiglu_test(1024, counts, alignment, with_weight, routed_scaling_factor, clamp_value, out_bf16, core_num=16,
                    l2_x=l2_x, l2_out=l2_out, profiler=profiler, runs=runs)
