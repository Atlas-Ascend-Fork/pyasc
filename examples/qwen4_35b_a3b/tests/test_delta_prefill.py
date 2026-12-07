# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from asc.runtime import config

from qwen4_35b_a3b.kernels.deltanet.chunk_scan import gram_products, scan
from qwen4_35b_a3b.kernels.deltanet.chunk_operands import chunk_rates, scale_operands
from qwen4_35b_a3b.kernels.deltanet.chunk_layout import pack_gates, unpack_scan
from qwen4_35b_a3b.kernels.deltanet.relative_decay import scale_pair
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import diagonal_taps, prefill_conv


@pytest.mark.parametrize("batch,heads,chunks", [(1, 1, 1), (1, 32, 3), (2, 32, 16)])
def test_chunk_products_and_carried_state_match_fp32(batch, heads, chunks):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(846 + chunks)
    shape = (batch, heads, chunks, 64, 128)
    query, key, weighted_key, values, decayed_keys = (torch.randn(shape, dtype=torch.float32, device="npu") * 0.03
                                                      for _ in range(5))
    cumulative = -torch.rand(shape[:-1], device="npu").cumsum(-1)
    upper = torch.ones(64, 64, dtype=torch.bool).triu_(1).to(query.device)
    relative = (cumulative[..., None] - cumulative.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    key_t = key.transpose(-1, -2)
    expected_system = (weighted_key @ key_t) * relative
    expected_attention = (query @ key_t) * relative
    system, attention = gram_products(query, key, weighted_key)
    system, attention = scale_pair(system, attention, cumulative, transpose_system=chunks > 1)
    torch.testing.assert_close(system, expected_system, rtol=0, atol=0)
    torch.testing.assert_close(attention, expected_attention, rtol=0, atol=0)

    initial = query.new_empty((batch, heads, 128, 128)).normal_(std=0.1)
    if heads == 1:
        initial.zero_()
    initial_copy = initial.clone()
    decay = cumulative[..., -1:].exp().unsqueeze(-1)
    output, new_state = scan(query, key, attention, decayed_keys, values, decay, None if heads == 1 else initial)
    state = initial_copy
    expected = torch.empty_like(values)
    for i in range(chunks):
        correction = values[:, :, i] - decayed_keys[:, :, i] @ state
        expected[:, :, i] = query[:, :, i] @ state + expected_attention[:, :, i] @ correction
        state = state * decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ correction
    torch.testing.assert_close(initial, initial_copy, rtol=0, atol=0)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(new_state, state, rtol=0, atol=0)


@pytest.mark.parametrize("chunks", [1, 16])
def test_chunk_prefix_and_operand_order(chunks):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(955)
    shape = (1, 32, chunks, 64)
    decay = -torch.randn((1, chunks * 64, 32), device="npu").exp().transpose(1, 2).view(shape)
    beta = torch.randn(shape, device=decay.device).unsqueeze(-1)
    q, k, v = (torch.randn((*shape, 128), device="npu") for _ in range(3))
    prefix = decay.cumsum(-1)
    token, tail = prefix.exp(), (prefix[..., -1:] - prefix).exp()
    actual = chunk_rates(decay)
    torch.testing.assert_close(actual, (prefix, token, tail, token[..., -1:, None]), rtol=0, atol=0)
    operands = scale_operands(q, k, v, beta, actual[1], actual[2])
    kb = k * beta
    expected = kb, v * beta, kb * token[..., None], q * token[..., None], k * tail[..., None]
    torch.testing.assert_close(operands, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 1), (2, 17), (2, 64), (1, 65), (1, 1025)])
def test_chunk_layout_padding_and_strided_values(batch, length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(528 + length)
    opts = dict(device="npu", dtype=torch.bfloat16)
    values = torch.randn(batch, length, 8192, **opts)[..., 4096:].view(batch, length, 32, 128)
    gates = torch.randn(batch, length, 64, **opts)
    beta, g = gates[..., :32], gates[..., 32:].float()
    padded = (length + 63) // 64 * 64
    b, decay = pack_gates(beta, g)
    for result, ref in ((b[..., 0], beta), (decay, g)):
        expected = torch.nn.functional.pad(ref.transpose(1, 2).float(), (0, padded - length))
        torch.testing.assert_close(result.flatten(2), expected, atol=0, rtol=0)
    vals = torch.nn.functional.pad(values.transpose(1, 2).float(), (0, 0, 0, padded - length))
    packed = vals.contiguous().view(batch, 32, -1, 64, 128)
    torch.testing.assert_close(unpack_scan(packed, length), values, rtol=0, atol=0)
    weighted_v = scale_operands(packed, packed, values, b, decay, decay)[1]
    torch.testing.assert_close(weighted_v, packed * b, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length,keep", [(4, 1, 1), (1, 65, 65), (2, 238, 235), (1, 4100, 4097)])
def test_depthwise_cube_prefill_including_cache_halo(batch, length, keep):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(141)
    x = torch.randn((batch, length, 8192), device="npu", dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn(8192, 1, 4, device=x.device, dtype=x.dtype)
    expected = torch.nn.functional.conv1d(x, weight, padding=3, groups=8192)[:, :, length - keep:length]
    torch.testing.assert_close(prefill_conv(x, diagonal_taps(weight), keep), torch.nn.functional.silu(expected), rtol=0,
                               atol=0)
