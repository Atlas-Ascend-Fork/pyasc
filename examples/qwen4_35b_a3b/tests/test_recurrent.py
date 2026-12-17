# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.deltanet.delta_conv import cached_conv
from qwen4_35b_a3b.kernels.deltanet.delta_gate import gated_norm
from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent
from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_update, torch_recurrent_gated_delta_rule


@pytest.mark.parametrize("batch", [1, 3, 4, 5, 8, 16, 32])
def test_cached_delta_update(batch):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(450)

    def bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

    key = bf16(batch, 1, 16, 128)
    query = bf16(batch, 1, 16, 128)
    value = bf16(batch, 1, 32, 128)
    g = -torch.rand(batch, 1, 32, device="npu")
    beta = bf16(batch, 1, 32).sigmoid()
    state = torch.randn(batch, 32, 128, 128, device="npu")
    expected_state = state
    for _ in range(4):
        expected, expected_state = torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            expected_state,
            True,
            True,
        )
        out, state = recurrent(query, key, value, g, beta, state)
        torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [1, 4, 32])
def test_cached_conv_and_output_gate(batch):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(45 + batch)
    device = {"dtype": torch.bfloat16, "device": "npu"}
    state = torch.randn(batch, 8192, 4, **device)
    reference_state = state.clone()
    conv_weight = torch.randn(8192, 4, **device)
    weight = torch.randn(128, **device)
    for _ in range(2):
        # QKV and the output gate are column slices of the same packed projection.
        projections = torch.randn(batch, 12352, **device)
        x, gate = projections[:, :8192], projections[:, 8192:12288]
        expected = causal_conv1d_update(x[:, :, None], reference_state, conv_weight, activation="silu")
        counter = torch.tensor(17, dtype=torch.int64, device=x.device)
        actual = cached_conv(x, state, conv_weight, counter)
        assert counter.item() == 18
        torch.testing.assert_close(state, reference_state, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected[:, :, 0], rtol=0, atol=0)

        value = torch.randn(batch, 32, 128, **device)
        normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-6)
        weighted = normalized.bfloat16() * weight
        expected = (weighted * gate.reshape_as(value).float().sigmoid()).bfloat16()
        actual = gated_norm(value, gate, weight, 1e-6)
        torch.testing.assert_close(actual.view_as(value), expected, rtol=0, atol=0)


@pytest.mark.parametrize("length,normalize", [(63, True), (65, False)])
def test_paired_prefill_solve(length, normalize):
    from qwen4_35b_a3b.kernels.deltanet.delta_prefill import chunk_forward
    from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(498)
    device = {"device": "npu", "dtype": torch.bfloat16}
    q, k = (torch.randn(2, length, 16, 128, **device) * 0.1 for _ in range(2))
    v = torch.randn(2, length, 32, 128, **device)
    g = -torch.rand(2, length, 32, device="npu")
    beta = torch.rand(2, length, 32, **device)
    initial = torch.randn(2, 32, 128, 128, device="npu")
    options = dict(initial_state=initial, output_final_state=True, use_qk_l2norm_in_kernel=normalize)
    expected, expected_state = torch_chunk_gated_delta_rule(q, k, v, g, beta, **options)
    output, state = chunk_forward(None, q, k, v, g, beta, **options)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_streaming_state_reuses_storage_with_interleaved_qkv(batch):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(628)
    packed = torch.randn(batch, 1, 8192, device="npu", dtype=torch.bfloat16)
    q, k, v = [t.unflatten(-1, (-1, 128)) for t in packed.split((2048, 2048, 4096), dim=-1)]
    state = torch.randn(batch, 32, 128, 128, device=q.device)
    owned, ref = state.clone(), state.clone()
    g = -torch.rand(batch, 1, 32, device=q.device)
    beta = torch.randn(batch, 1, 32, device=q.device, dtype=q.dtype).sigmoid()
    for _ in range(4):
        expected, ref = torch_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=ref, output_final_state=True,
                                                         use_qk_l2norm_in_kernel=True)
        actual, updated = recurrent(q, k, v, g, beta, owned, inplace=True)
        assert updated is owned
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(owned, ref, rtol=0, atol=0)
