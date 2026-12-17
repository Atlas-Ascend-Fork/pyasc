# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from transformers import DynamicCache, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet

from qwen4_35b_a3b.model.delta_decode import install_decode


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    from asc.runtime import config
    config.set_platform(config.Backend.NPU, device_id=0)


@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 4])
def test_packed_decode_preserves_outputs_and_cache(batch):
    torch.manual_seed(173)
    cfg = Qwen4MoeTextConfig()
    idx = cfg.layer_types.index("linear_attention")
    layer = Qwen4MoeTextGatedDeltaNet(cfg, idx).eval().bfloat16().npu()
    original_keys = set(layer.state_dict())
    states = [torch.randn(batch, n, cfg.hidden_size, device="npu", dtype=torch.bfloat16) for n in (9, 1, 1)]
    original = DynamicCache(config=cfg)
    expected = [layer(x, cache=original) for x in states]

    install_decode(layer)
    assert set(layer.state_dict()) == original_keys
    packed = layer.pyasc_decode_weight.untyped_storage().data_ptr()
    for proj in (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a):
        assert proj.weight.untyped_storage().data_ptr() == packed
    cache = DynamicCache(config=cfg)
    cache.pyasc_owned_states = batch == 4
    for x, ref in zip(states, expected, strict=True):
        torch.testing.assert_close(layer(x, cache=cache), ref, rtol=0, atol=0)
    torch.testing.assert_close(cache.get_recurrent_state(idx, state_idx=0),
                               original.get_recurrent_state(idx, state_idx=0), rtol=0, atol=0)
    torch.testing.assert_close(cache.get_conv_state(idx), original.get_conv_state(idx), rtol=0, atol=0)
    torch.testing.assert_close(cache.layers[idx].cumulative_length_linear,
                               original.layers[idx].cumulative_length_linear)


@pytest.mark.parametrize("batch,length", [(1, 2), (2, 3), (4, 4), (2, 1025)])
def test_seed_history(batch, length):
    from qwen4_35b_a3b.kernels.deltanet.delta_conv import seed_history

    x = torch.randn(batch, length, 8192, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    state, count = seed_history(x)
    expected = torch.nn.functional.pad(x, (max(4 - length, 0), 0))[..., -4:]
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
    assert count.item() == length


@pytest.mark.parametrize("batch,length,halo", [(2, 17, 4), (1, 65, 9), (4, 3, 9)])
def test_append_prefill_window(batch, length, halo):
    from qwen4_35b_a3b.kernels.deltanet.conv_window import prepend_history

    x = torch.randn(batch, length, 8192, device="npu", dtype=torch.bfloat16)
    previous = torch.randn(batch, halo + 1, 8192, device=x.device, dtype=x.dtype)[:, 1:]
    past = previous.transpose(1, 2)
    if halo == 4:
        past = past.contiguous()
    torch.testing.assert_close(prepend_history(x, past), torch.cat((previous, x), dim=1), rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 4, 32])
def test_decode_coefficients_preserve_softplus_and_sigmoid(batch):
    from asc.runtime import config
    from qwen4_35b_a3b.kernels.deltanet.delta_coeff import coefficients

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(897 + batch)
    packed = torch.randn(batch, 1, 160, device="npu", dtype=torch.bfloat16) * 20
    b, a = packed[..., -64:-32], packed[..., -32:]
    bias = torch.randn(32, device=a.device, dtype=a.dtype)
    rate = -torch.rand(32, device=a.device)
    decay, beta = coefficients(a, b, bias, rate)
    torch.testing.assert_close(decay, rate * torch.nn.functional.softplus(a.float() + bias), rtol=0, atol=0)
    torch.testing.assert_close(beta, b.sigmoid(), rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 17), (4, 127), (1, 1024), (1, 2049)])
def test_prefill_gates(batch, length):
    from asc.runtime import config
    from qwen4_35b_a3b.kernels.deltanet.delta_coeff import coefficients
    from qwen4_35b_a3b.kernels.deltanet.delta_gate import gated_norm
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(301 + length)
    a, b = (torch.randn(batch, length, 32, dtype=torch.bfloat16, device="npu") for _ in range(2))
    bias = torch.randn(32, device=a.device, dtype=a.dtype)
    rate = -torch.rand(32, device=a.device)
    decay, beta = coefficients(a, b, bias, rate)
    torch.testing.assert_close(decay, rate * torch.nn.functional.softplus(a.float() + bias), atol=0, rtol=0)
    torch.testing.assert_close(beta, b.sigmoid(), atol=0, rtol=0)
    norm = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").bfloat16().npu()
    x = torch.randn(batch, length, 4096, device=a.device, dtype=a.dtype)
    z = torch.randn_like(x)
    with torch.inference_mode():
        expected = norm(x.view(-1, 128), z.view(-1, 128)).view(-1, 4096)
        torch.testing.assert_close(gated_norm(x, z, norm.weight, norm.variance_epsilon), expected, atol=0, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("batch,length,kept,dilation", [(1, 1, 1, 1), (2, 35, 33, 1), (1, 235, 235, 1), (1, 10, 1, 3),
                                                        (2, 31, 22, 3)])
def test_sequence_convolution_matches_cached_tail(batch, length, kept, dilation):
    from asc.runtime import config
    from qwen4_35b_a3b.kernels.deltanet.sequence_conv import convolve_sequence, pack_conv_weights

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(401 + length)
    conv = torch.nn.Conv1d(8192, 8192, 4, groups=8192, dilation=dilation, padding=3 * dilation,
                           bias=False).bfloat16().npu()
    pack_conv_weights(conv)
    x = torch.randn(batch, length, 8192, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    expected = torch.nn.functional.silu(conv(x)[:, :, length - kept:length])
    actual = convolve_sequence(x, conv.pyasc_taps, kept, dilation)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
