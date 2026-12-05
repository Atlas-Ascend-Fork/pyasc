# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch

from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm


@pytest.mark.parametrize("rows", [1, 32, 128, 1040])
def test_add_norm(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(83)
    a, r = [torch.randn(rows, 4096, generator=rng).bfloat16() for _ in range(2)]
    w = torch.randn(4096, generator=rng).bfloat16()
    merged = a.float() + r.float()
    gold = merged * (merged.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w.float()
    y, s = fused_add_rmsnorm(a.npu(), r.npu(), w.npu())
    torch.testing.assert_close(s.cpu(), merged.bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(y.cpu(), gold.bfloat16(), atol=0.008, rtol=0.008)
    if rows >= 128:
        packed, updated = fused_add_rmsnorm(a.npu(), r.npu(), w.npu(), packed_output=True)
        expected = y.view(rows, 256, 16).transpose(0, 1).contiguous().view_as(y)
        assert torch.equal(packed, expected)
        assert torch.equal(updated, s)
