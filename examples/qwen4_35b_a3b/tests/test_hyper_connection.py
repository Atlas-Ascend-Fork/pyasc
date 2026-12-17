# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from types import SimpleNamespace

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.model.hyper_connection import pack_gate_weights
from qwen4_35b_a3b.kernels.layers.embedding import token_embedding
from qwen4_35b_a3b.kernels.layers.hyper_connection import (activate_gates, fused_mix_up, inject_streams, mix_streams,
                                                           project_gates)
from qwen4_35b_a3b.kernels.linear.split_projection import k_partitions
from qwen4_35b_a3b.kernels.layers.group_norm import group_norm, inject_norm


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("tokens", [1, 4, 65, 257])
def test_residual_mix_and_inject(tokens):
    torch.manual_seed(45 + tokens)
    base = torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu")
    logits = torch.randn_like(base)
    state = torch.randn(tokens, 2048, dtype=torch.bfloat16, device="npu")
    gates = torch.randn(tokens, 4, dtype=torch.bfloat16, device="npu")
    mixed = (base * logits.sigmoid()).reshape(tokens, 4, 2048).mean(1)
    residual = base + (state[:, None, :] * gates[:, :, None]).flatten(1)
    torch.testing.assert_close(mix_streams(base, logits), mixed, rtol=0, atol=0)
    valid = (torch.arange(tokens, device=base.device) % 3 != 1).long()
    torch.testing.assert_close(mix_streams(base, logits, valid), mixed * valid[:, None], rtol=0, atol=0)
    torch.testing.assert_close(inject_streams(base, state, gates), residual, rtol=0, atol=0)
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    raw, normalized = inject_norm(base, state, gates, norm)
    torch.testing.assert_close(raw, residual, rtol=0, atol=0)
    torch.testing.assert_close(normalized, group_norm(residual, norm.pyasc_scale, norm.eps), rtol=0, atol=0)
    low = torch.randn(tokens, 256, dtype=torch.bfloat16, device="npu")
    actual = activate_gates(low, gates)
    expected = torch.nn.functional.silu(low / 4), 2 * torch.sigmoid(gates / 4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    final_mix, final_gate = activate_gates(low)
    assert final_gate is None
    torch.testing.assert_close(final_mix, expected[0], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_token_embedding(dtype):
    table = torch.nn.Embedding(257, 2048, padding_idx=0, dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([[0, 4, 256], [11, 11, 9]], device="npu", dtype=dtype).T
    for sample in (indices, indices[:0], indices[0, 0]):
        torch.testing.assert_close(token_embedding(table, sample), table(sample), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 4, 257, 2048, 4096, 8192])
def test_packed_gate_projection(rows):
    torch.manual_seed(612)
    connection = torch.nn.Module()
    args = dict(bias=False, dtype=torch.bfloat16, device="npu")
    connection.input_mix_weight_down = torch.nn.Linear(8192, 256, **args)
    connection.block_inject_weight = torch.nn.Linear(8192, 4, **args)
    x = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
    with torch.inference_mode():
        expected = (torch.nn.functional.silu(connection.input_mix_weight_down(x) / 4),
                    2 * torch.sigmoid(connection.block_inject_weight(x) / 4))
        pack_gate_weights(connection)
        actual = project_gates(connection, x, k_partitions(rows, 256, 8192))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32, 48, 64])
def test_packed_gate_projection_split8(rows):
    torch.manual_seed(612 + rows)
    connection = torch.nn.Module()
    args = dict(bias=False, dtype=torch.bfloat16, device="npu")
    connection.input_mix_weight_down = torch.nn.Linear(8192, 256, **args)
    connection.block_inject_weight = torch.nn.Linear(8192, 4, **args)
    x = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu")
    with torch.inference_mode():
        expected = (torch.nn.functional.silu(connection.input_mix_weight_down(x) / 4),
                    2 * torch.sigmoid(connection.block_inject_weight(x) / 4))
        pack_gate_weights(connection)
        actual = project_gates(connection, x, 8)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("tokens", [1, 4, 17, 235, 1024, 4096])
def test_per_layer_embedding_gate_and_residual(tokens):
    from qwen4_35b_a3b.kernels.layers.ple_gate import add_residual, gate_table, gate_values

    torch.manual_seed(683 + tokens)
    q, k = (torch.randn(tokens, 8192, device="npu", dtype=torch.bfloat16) for _ in range(2))
    v = torch.randn(tokens, 2048, device=q.device, dtype=q.dtype)
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device=q.device), eps=1e-6)
    dot = (q * k).view(tokens, 4, 2048).sum(-1, keepdim=True) / 2048**0.5
    factor = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid()
    gate = (factor * v[:, None]).reshape_as(q)
    normalized = group_norm(gate, norm.pyasc_scale, norm.eps)
    mask = torch.arange(tokens, device=q.device) % 5 != 0
    table = gate_table(v.device)
    for pad in (None, mask.long()):
        a, b = gate_values(q, k, v, table, norm, pad)
        expected = (gate, normalized) if pad is None else (gate * pad[:, None], normalized * pad[:, None])
        torch.testing.assert_close((a, b), expected, atol=0, rtol=0)
    torch.testing.assert_close(add_residual(q, gate, k), q + (gate + k), atol=0, rtol=0)


@pytest.mark.parametrize("rows", [256, 257, 300, 1025, 3073])
def test_fused_mix_up_matches_separate(rows):
    from qwen4_35b_a3b.kernels.linear.cube_tile import prefill_projection

    torch.manual_seed(773 + rows)
    low = torch.randn((rows, 256), dtype=torch.bfloat16, device="npu") * 0.2
    normed = torch.randn((rows, 8192), dtype=torch.bfloat16, device="npu") * 0.2
    weight_up = torch.randn((8192, 256), dtype=torch.bfloat16, device="npu") * 0.1
    expected = mix_streams(normed, prefill_projection(low, weight_up))
    actual = fused_mix_up(normed, low, weight_up)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
