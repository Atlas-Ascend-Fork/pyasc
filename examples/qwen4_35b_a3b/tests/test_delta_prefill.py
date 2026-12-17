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

from qwen4_35b_a3b.kernels.deltanet.chunk_scan import gram_products, scan
from qwen4_35b_a3b.kernels.deltanet.chunk_operands import chunk_rates, scale_operands
from qwen4_35b_a3b.kernels.deltanet.chunk_layout import pack_gates, unpack_scan
from qwen4_35b_a3b.kernels.deltanet.relative_decay import scale_pair
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import (
    diagonal_taps,
    paged_prefill_conv,
    prefill_conv,
    prefill_conv_rows,
)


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
    ref = torch.nn.functional.silu(expected)
    torch.testing.assert_close(prefill_conv(x, diagonal_taps(weight), keep), ref, rtol=0, atol=0)
    taps = weight.reshape(8192, 4).T.contiguous()
    torch.testing.assert_close(prefill_conv_rows(x.transpose(1, 2), taps, keep), ref.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 2, 3, 17, 65])
@pytest.mark.parametrize("warm", [False, True])
def test_paged_prefill_conv_matches_window_reference(length, warm):
    from qwen4_35b_a3b.kernels.deltanet.conv_window import paged_window

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(771 + length + int(warm))
    raw = torch.randn((length, 8192), device="npu", dtype=torch.bfloat16)
    hist_ref = torch.randn((3, 8192), device="npu", dtype=torch.bfloat16)
    hist_opt = hist_ref.clone()
    taps = torch.randn((4, 8192), device="npu", dtype=torch.bfloat16) * 0.1
    window = paged_window(raw, hist_ref, warm, update=True)
    expected = prefill_conv_rows(window[None], taps, length)[0]
    actual = paged_prefill_conv(raw, hist_opt, taps, warm, update=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 3, 17, 65])
@pytest.mark.parametrize("warm", [False, True])
def test_paged_prefill_conv_strided_and_batch_matches_reference(length, warm):
    from qwen4_35b_a3b.kernels.deltanet.sequence_cube import paged_prefill_conv_batch

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(911 + length + int(warm))
    batch = 3
    full = torch.randn((batch * length, 12288), device="npu", dtype=torch.bfloat16) * 0.2
    strided = full[:, :8192]
    contig = strided.contiguous()
    taps = torch.randn((4, 8192), device="npu", dtype=torch.bfloat16) * 0.1

    hist_ref = torch.randn((3, 8192), device="npu", dtype=torch.bfloat16) * 0.2
    hist_opt = hist_ref.clone()
    y_ref = paged_prefill_conv(contig[:length], hist_ref, taps, warm, update=True)
    y_opt = paged_prefill_conv(strided[:length], hist_opt, taps, warm, update=True)
    torch.testing.assert_close(y_opt, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(hist_opt, hist_ref, rtol=0, atol=0)

    cache_ref = torch.randn((8, 3, 8192), device="npu", dtype=torch.bfloat16) * 0.2
    cache_opt = cache_ref.clone()
    slots = torch.tensor([5, 1, 6], dtype=torch.int32, device="npu")
    yb_ref = paged_prefill_conv_batch(contig.view(batch, length, 8192), cache_ref, slots, taps, warm, update=True)
    yb_opt = paged_prefill_conv_batch(strided, cache_opt, slots, taps, warm, update=True, batch_size=batch)
    torch.testing.assert_close(yb_opt, yb_ref, rtol=0, atol=0)
    torch.testing.assert_close(cache_opt, cache_ref, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length,warm,norm", [
    (1, 1, False, True),
    (1, 17, True, True),
    (1, 64, True, True),
    (1, 65, False, True),
    (2, 128, False, False),
    (3, 140, True, True),
])
def test_chunk_forward_bf16_matches_fp32_across_shapes(batch, length, warm, norm):
    from qwen4_35b_a3b.kernels.deltanet.chunk_bf16 import chunk_forward_bf16
    from qwen4_35b_a3b.kernels.deltanet.delta_prefill import chunk_forward

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(131 + length + batch)
    q = torch.randn((batch, length, 16, 128), dtype=torch.bfloat16, device="npu") * 0.15
    k = torch.randn((batch, length, 16, 128), dtype=torch.bfloat16, device="npu") * 0.15
    v = torch.randn((batch, length, 32, 128), dtype=torch.bfloat16, device="npu") * 0.15
    g = -torch.rand((batch, length, 32), dtype=torch.float32, device="npu") * 0.3
    beta = torch.rand((batch, length, 32), dtype=torch.bfloat16, device="npu") * 0.3
    init = torch.randn((batch, 32, 128, 128), dtype=torch.float32, device="npu") * 0.05 if warm else None

    y_ref, s_ref = chunk_forward(None, q, k, v, g, beta, initial_state=init, output_final_state=True,
                                 use_qk_l2norm_in_kernel=norm)
    out_buf = torch.empty((batch, length, 32, 128), dtype=torch.bfloat16, device="npu")
    y_got, s_got = chunk_forward_bf16(None, q, k, v, g, beta, initial_state=init, output_final_state=True,
                                      use_qk_l2norm_in_kernel=norm, pyasc_out=out_buf)
    assert y_got.data_ptr() == out_buf.data_ptr()
    y_cos = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_got.float().flatten(), dim=0).item()
    s_cos = torch.nn.functional.cosine_similarity(s_ref.float().flatten(), s_got.float().flatten(), dim=0).item()
    assert y_cos > 0.9999 and s_cos > 0.9999
