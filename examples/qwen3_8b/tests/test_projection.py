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

from kernels.gemm.prefill_matmul import prefill_matmul


@pytest.mark.parametrize("m,n,k", [(128, 6144, 4096), (129, 4096, 4096), (256, 4096, 12288)])
def test_projection(m, n, k):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(m, k, generator=rng).bfloat16()
    weight = (torch.randn(n, k, generator=rng) * k**-0.5).bfloat16()
    expected = (x.float() @ weight.float().T).bfloat16()
    result = prefill_matmul(x.npu(), weight.npu()).cpu()
    torch.testing.assert_close(result, expected, atol=0.016, rtol=0.008)
