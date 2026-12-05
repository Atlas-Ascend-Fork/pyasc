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

from kernels.embedding import embedding


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_embedding(dtype):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    weight = torch.randn(128, 4096).bfloat16()
    ids = torch.tensor([[0, 4, 127], [4, -1, 128]], dtype=dtype).T
    expected = weight[ids.long().clamp(0, 127)]
    expected[(ids < 0) | (ids >= 128)] = 0
    actual = embedding(weight.npu(), ids.npu()).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
