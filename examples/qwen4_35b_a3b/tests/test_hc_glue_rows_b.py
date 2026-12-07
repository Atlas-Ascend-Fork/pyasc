# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The multi-item hyper-connection kernels reproduce the block-per-item kernels bit-exactly."""

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.layers import hyper_connection as streams


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


def row_kernel(monkeypatch, call, *args, **kwargs):
    """Run ``call`` with the block-per-item kernels that the wrappers select for decode-sized inputs."""
    with monkeypatch.context() as forced:
        forced.setattr(streams, "_ROW_KERNEL_MAX_ITEMS", 1 << 30)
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
