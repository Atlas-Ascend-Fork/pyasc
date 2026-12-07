# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
import torch.nn.functional as F

from asc.runtime import config


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("shared,tokens,fan,n,k", [(False, 1, 8, 1024, 2048), (False, 4, 8, 1024, 2048),
                                                   (False, 8, 8, 1024, 2048), (False, 1, 1, 2048, 512),
                                                   (True, 1, 1, 2048, 512), (False, 8, 1, 2048, 512),
                                                   (True, 8, 1, 2048, 512)])
def test_expert_routes_matches_project_routes(tokens, fan, n, k, shared):
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(313 + tokens)
    # Duplicate ids per token (the joint shared path) and unsorted slots.
    ids = torch.randint(0, 12, (tokens, 8), dtype=torch.int64, device="npu")
    ids[:, 0] = ids[:, 1]
    rows_x = (9 * tokens + fan - 1) // fan if shared else 8 * tokens // fan
    x = torch.randn(rows_x, k, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, n, k, dtype=torch.bfloat16, device="npu") * 0.05
    shared_weight = torch.randn(n, k, dtype=torch.bfloat16, device="npu") * 0.05 if shared else None
    actual = expert_routes(x, weight, ids, fan, shared=shared_weight)
    expected = project_routes(x, weight, ids, fan, shared=shared_weight)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("fan,n,k", [(8, 1024, 2048), (1, 2048, 512)])
def test_expert_routes_close_to_fp32(fan, n, k):
    tokens = 8
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(404 + tokens * 10 + fan)
    ids = torch.randint(0, 16, (tokens, 8), dtype=torch.int64, device="npu")
    x = torch.randn(8 * tokens // fan, k, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(16, n, k, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, fan)
    expected = torch.stack([x[r // fan].float() @ weight[ids[r // 8, r % 8]].float().t()
                            for r in range(8 * tokens)]).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.004, atol=0.004)


def test_expert_routes_large_batch_falls_back():
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(909)
    ids = torch.randint(0, 12, (17, 8), dtype=torch.int64, device="npu")
    x = torch.randn(17, 2048, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, 1024, 2048, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, 8)
    expected = project_routes(x, weight, ids, 8)
    assert torch.equal(actual, expected)


def test_expert_routes_independent_x_rows_per_route():
    """fan=1 uses a distinct activation row per slot; shuffled ids must stay put."""
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(77)
    ids = torch.tensor([[7, 2, 9, 0, 11, 4, 6, 1]], device="npu")
    x = torch.randn(8, 512, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, 2048, 512, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, 1)
    expected = torch.stack([F.linear(x[r], weight[ids[0, r]]) for r in range(8)])
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.004, atol=0.004)
