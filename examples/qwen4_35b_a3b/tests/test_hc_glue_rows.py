# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare multi-row hyper-connection kernels with their single-row implementations."""

from types import SimpleNamespace

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.layers import group_norm as norms
from qwen4_35b_a3b.kernels.layers import hyper_connection as streams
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


def test_inject_norm_writes_each_residual_before_reusing_ub():
    tokens = 7 * 128
    torch.manual_seed(719)
    base = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    branch = torch.randn_like(base[:, :2048])
    gates = torch.randn_like(base[:, :4])
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    expected = base.view(tokens, 4, 2048) + gates[:, :, None] * branch[:, None]
    for _ in range(8):
        residual = norms.inject_norm(base, branch, gates, norm)[0]
        assert torch.equal(residual.view_as(expected), expected)


def test_group_norm_rejects_bad_shapes():
    x = torch.randn(2, 2048, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError):
        norms.group_norm(x, torch.randn(8192, device="npu"), 1e-6)


def row_kernel(monkeypatch, call, *args, **kwargs):
    """Run ``call`` with the block-per-item kernels that the wrappers select for decode-sized inputs."""
    with monkeypatch.context() as forced:
        forced.setattr(streams, "_ROW_KERNEL_MAX_ITEMS", 1 << 30)
        forced.setattr(streams, "_MIX_ROW_MAX_TOKENS", 1 << 30)
        forced.setattr(streams, "_ROW_KERNEL_MAX_TOKENS", 1 << 30)
        return call(*args, **kwargs)


@pytest.mark.parametrize("tokens", [16, 17, 257, 1024])
def test_inject_streams_matches_block_per_item(monkeypatch, tokens):
    torch.manual_seed(101 + tokens)
    base = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    state = torch.randn(tokens, 2048, dtype=torch.bfloat16, device="npu")
    weights = torch.randn(tokens, 4, dtype=torch.bfloat16, device="npu")
    expected = row_kernel(monkeypatch, streams.inject_streams, base, state, weights)
    assert torch.equal(expected, streams.inject_streams(base, state, weights))


@pytest.mark.parametrize("tokens,masked", [(15, False), (16, False), (449, False), (1024, False), (15, True),
                                           (449, True), (1024, True)])
def test_mix_streams_matches_block_per_item(monkeypatch, tokens, masked):
    torch.manual_seed(202 + tokens)
    normed = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    logits = torch.randn_like(normed)
    mask = (torch.arange(tokens, device="npu") % 3 != 1).long() if masked else None
    expected = row_kernel(monkeypatch, streams.mix_streams, normed, logits, mask)
    assert torch.equal(expected, streams.mix_streams(normed, logits, mask))


@pytest.mark.parametrize("rows", [449, 1024, 4096])
@pytest.mark.parametrize("parts", [1, 4])
def test_project_gates_matches_block_per_item(monkeypatch, rows, parts):
    torch.manual_seed(303)
    connection = torch.nn.Module()
    connection.pyasc_gate_weights = torch.randn(272, 8192, dtype=torch.bfloat16, device="npu") * 0.05
    x = torch.randn(rows, 8192, dtype=torch.bfloat16, device="npu") * 0.5
    with torch.inference_mode():
        expected = row_kernel(monkeypatch, streams.project_gates, connection, x, parts)
        actual = streams.project_gates(connection, x, parts)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
