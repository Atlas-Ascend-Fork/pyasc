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

from kernels.activation.fused_swiglu import fused_swiglu


@pytest.mark.parametrize("rows", [1, 32, 128, 1024])
def test_fused_swiglu(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(21)
    x = torch.randn(rows, 24576, generator=rng).bfloat16()
    gate, up = x.float().chunk(2, dim=-1)
    ref = (torch.nn.functional.silu(gate) * up).bfloat16()
    torch.testing.assert_close(fused_swiglu(x.npu()).cpu(), ref, atol=0.008, rtol=0.008)
