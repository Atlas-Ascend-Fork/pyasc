# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The multi-row residual-stream norm kernels reproduce the block-per-row kernels bit-exactly."""

from types import SimpleNamespace

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.layers import group_norm as norms
from qwen4_35b_a3b.kernels.layers.norm_tiling import reduction_plan
from qwen4_35b_a3b.kernels.runtime.launch import launch


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


def row_norm(x, scale, eps):
    """The block-per-row kernel, which the wrapper only selects for decode-sized inputs."""
    rows = x.reshape(-1, 8192)
    out = x.new_empty(x.shape)
    launch(norms._norm,
           len(rows) * 4, (rows, scale, out), (2048, 4, *reduction_plan(len(rows)), eps), dimensions=(rows.stride(0), ))
    return out


def row_inject_norm(base, branch, gates, norm):
    tokens = base.numel() // 8192
    residual, normalized = torch.empty_like(base), torch.empty_like(base)
    launch(norms._inject_normalize, tokens * 4,
           (base, branch, gates.contiguous().view(torch.int16), norm.pyasc_scale, residual, normalized),
           (*reduction_plan(tokens), norm.eps))
    return residual, normalized


@pytest.mark.parametrize("tokens", [8, 65, 257, 1024])
def test_group_norm_matches_row_kernel(tokens):
    torch.manual_seed(31 + tokens)
    x = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    scale = torch.randn(8192, device="npu")
    assert torch.equal(row_norm(x, scale, 1e-6), norms.group_norm(x, scale, 1e-6))


@pytest.mark.parametrize("tokens", [65, 257, 1024])
def test_inject_norm_matches_row_kernel(tokens):
    torch.manual_seed(53 + tokens)
    base = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    branch = torch.randn(tokens, 2048, dtype=torch.bfloat16, device="npu")
    gates = torch.randn(tokens, 4, dtype=torch.bfloat16, device="npu")
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    residual, normalized = norms.inject_norm(base, branch, gates, norm)
    expected_residual, expected_normalized = row_inject_norm(base, branch, gates, norm)
    assert torch.equal(residual, expected_residual)
    assert torch.equal(normalized, expected_normalized)


def test_group_norm_rejects_bad_shapes():
    x = torch.randn(2, 2048, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError):
        norms.group_norm(x, torch.randn(8192, device="npu"), 1e-6)
