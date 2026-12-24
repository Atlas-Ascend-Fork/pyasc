# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401

from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm


@pytest.mark.parametrize("rows", [1, 32, 128, 1040])
def test_add_norm(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(83)
    a, r = [torch.randn(rows, 4096, generator=rng).bfloat16() for _ in range(2)]
    w = torch.randn(4096, generator=rng).bfloat16()
    merged = (a.float() + r.float()).bfloat16()
    gold = merged.float() * (merged.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w.float()
    y, s = fused_add_rmsnorm(a.npu(), r.npu(), w.npu())
    torch.testing.assert_close(s.cpu(), merged, atol=0, rtol=0)
    torch.testing.assert_close(y.cpu(), gold.bfloat16(), atol=0.008, rtol=0.008)
    if rows >= 128:
        packed, updated = fused_add_rmsnorm(a.npu(), r.npu(), w.npu(), packed_output=True)
        expected = y.view(rows, 256, 16).transpose(0, 1).contiguous().view_as(y)
        assert torch.equal(packed, expected)
        assert torch.equal(updated, s)


@pytest.mark.parametrize("rows,packed,panel", [(1, False, False), (32, False, False), (128, True, False),
                                               (1040, True, True), (4096, True, True)])
def test_input_norm_matches_zero_residual_without_materializing_it(rows, packed, panel):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    gen = torch.Generator().manual_seed(319)
    x = torch.randn(rows, 4096, generator=gen).bfloat16().npu()
    weight = torch.randn(4096, generator=gen).bfloat16().npu()
    expected, _ = fused_add_rmsnorm(x, torch.zeros_like(x), weight, packed_output=packed, panel=panel)
    actual, residual = fused_add_rmsnorm(x, None, weight, packed_output=packed, panel=panel)
    assert residual.data_ptr() == x.data_ptr()
    assert torch.equal(actual, expected)


def test_add_norm_avoids_approximate_rsqrt_drift():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    gen = torch.Generator().manual_seed(911)
    x = torch.randn(4, 4096, generator=gen).bfloat16()
    r = (torch.randn(4, 4096, generator=gen) * 8.0).bfloat16()
    w = (torch.randn(4096, generator=gen) * 32.0).bfloat16()
    merged = (x.float() + r.float()).bfloat16()
    gold = (merged.float() * (merged.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w.float()).bfloat16()
    y, s = fused_add_rmsnorm(x.npu(), r.npu(), w.npu())
    assert torch.equal(s.cpu(), merged)
    # Exact FP32 sqrt+div avoids the ~2.4e-3 relative drift of hardware vrsqrt.
    torch.testing.assert_close(y.cpu(), gold, atol=1e-4, rtol=1e-4)
