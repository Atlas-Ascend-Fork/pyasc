# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Additional functional tests for AscTile fused RMSNorm forward.

Reference: https://github.com/deepseek-ai/TileKernels/blob/main/tile_kernels/quant/norm_forward_asc.py
"""

import pytest
import torch

from ...target.tilelang.test_norm_fwd import (assert_norm_forward_close, norm_forward_golden, norm_forward_launch)


@pytest.mark.parametrize("hidden", [256, 512])
def test_norm_fwd_basic(hidden, compile_only):
    torch.manual_seed(0)
    x = torch.randn(32, hidden, dtype=torch.bfloat16)  # M is a multiple of ub_factor, no row tails yet
    res = norm_forward_launch(x, None, None, core_num=16, compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, None, None)
    assert_norm_forward_close(res, golden, with_sf=False)


@pytest.mark.parametrize("num_rows, core_num", [(17, 4), (5, 16), (64, 7)])
def test_norm_fwd_row_tails(num_rows, core_num, compile_only):
    # M is not a multiple of ub_factor; core count is not a divisor of the tile count.
    torch.manual_seed(0)
    x = torch.randn(num_rows, 512, dtype=torch.bfloat16)
    res = norm_forward_launch(x, None, None, core_num=core_num, compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, None, None)
    assert_norm_forward_close(res, golden, with_sf=False)


@pytest.mark.parametrize("with_weight, with_residual, out_scale", [(True, True, 0.5), (True, False, 1.0),
                                                                   (False, True, 0.5)])
def test_norm_fwd_weight_residual(with_weight, with_residual, out_scale, compile_only):
    torch.manual_seed(0)
    x = torch.randn(20, 512, dtype=torch.bfloat16)
    weight = torch.randn(512, dtype=torch.bfloat16)
    residual = torch.randn(20, 512, dtype=torch.bfloat16)
    res = norm_forward_launch(x, weight if with_weight else None, residual if with_residual else None,
                              with_weight=with_weight, with_residual=with_residual, out_scale=out_scale, core_num=8,
                              compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, weight if with_weight else None, residual if with_residual else None,
                                 with_weight=with_weight, with_residual=with_residual, out_scale=out_scale)
    assert_norm_forward_close(res, golden, with_sf=False)


@pytest.mark.parametrize("hidden, out_scale", [(256, 1.0), (512, 0.5)])
def test_norm_fwd_quant_f32_sf(hidden, out_scale, compile_only):
    torch.manual_seed(0)
    x = torch.randn(20, hidden, dtype=torch.bfloat16)
    weight = torch.randn(hidden, dtype=torch.bfloat16)
    res = norm_forward_launch(x, weight, None, with_weight=True, with_sf=True, out_scale=out_scale, core_num=8,
                              compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, weight, None, with_weight=True, with_sf=True, out_scale=out_scale)
    assert_norm_forward_close(res, golden, with_sf=True)


def test_norm_fwd_quant_ue8m0(compile_only):
    torch.manual_seed(0)
    x = torch.randn(20, 512, dtype=torch.bfloat16)
    res = norm_forward_launch(x, None, None, with_sf=True, use_ue8m0=True, core_num=8, compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, None, None, with_sf=True, use_ue8m0=True)
    assert_norm_forward_close(res, golden, with_sf=True)


def test_norm_fwd_quant_ue8m0_positive_exponent(compile_only):
    # amax > 448 forces expnt > 0, so the ue8m0 byte 127+expnt exceeds 127 and must wrap
    # around int8 exactly like the reference's exponent-bit extraction does.
    torch.manual_seed(0)
    x = torch.randn(20, 512, dtype=torch.bfloat16)
    res = norm_forward_launch(x, None, None, with_sf=True, use_ue8m0=True, out_scale=1000.0, core_num=8,
                              compile_only=compile_only)
    if compile_only:
        return
    golden = norm_forward_golden(x, None, None, with_sf=True, use_ue8m0=True, out_scale=1000.0)
    assert_norm_forward_close(res, golden, with_sf=True)


def test_norm_fwd_rstd_and_out_bf16(compile_only):
    torch.manual_seed(0)
    x = torch.randn(2, 9, 512, dtype=torch.bfloat16)  # batch, non-multiple row count
    weight = torch.randn(512, dtype=torch.bfloat16)
    residual = torch.randn(2, 9, 512, dtype=torch.bfloat16)
    kwargs = dict(with_weight=True, with_residual=True, with_sf=True, use_ue8m0=True, with_rstd=True,
                  with_out_bf16=True, out_scale=0.1)
    res = norm_forward_launch(x, weight, residual, core_num=8, compile_only=compile_only, **kwargs)
    if compile_only:
        return
    golden = norm_forward_golden(x, weight, residual, **kwargs)
    assert_norm_forward_close(res, golden, with_sf=True)
