# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from asc.runtime import config

from pyasc_qwen4.paged_qsa import prepare_qkv
from pyasc_qwen4.residual import combine, mix


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def test_mixer_preserves_intermediate_bf16_rounding():
    rng = torch.Generator().manual_seed(287)

    def tensor(*shape):
        return (torch.randn(shape, generator=rng) * 0.0625).bfloat16().npu()

    x, packed, up = tensor(2, 8192), tensor(272, 8192), tensor(8192, 256)
    norm_weight = tensor(8192)
    mixer = SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6), hc_count=4, hidden_size=2048,
                            hc_norm=SimpleNamespace(weight=norm_weight), hc_lowrank=256, use_combine=True,
                            input_mix_weight_down_block_inject=SimpleNamespace(weight=packed),
                            input_mix_weight_up=SimpleNamespace(weight=up))
    streams = x.float().reshape(2, 4, 2048)
    xn = (streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + 1e-6)).flatten(-2)
    xn = (xn * (1 + norm_weight.float())).bfloat16()
    gate = F.linear(F.silu(F.linear(xn, packed[:256]) / 4), up).sigmoid()
    expected = (xn * gate).reshape(2, 4, 2048).mean(-2)
    injection = 2 * (F.linear(xn, packed[256:260]) / 4).sigmoid()
    residual, out, weights = mix(mixer, x)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(weights, injection, rtol=0, atol=0)
    block = tensor(2, 2048)
    combined = x + (block[:, None] * injection[:, :, None]).flatten(-2)
    torch.testing.assert_close(combine(mixer, residual, block, weights), combined, rtol=0, atol=0)


def test_packed_qsa_uses_each_requests_rotary_positions():
    rng = torch.Generator().manual_seed(203)
    x = torch.randn(3, 9216, generator=rng).bfloat16().npu()
    q_norm = SimpleNamespace(weight=torch.randn(256, generator=rng).bfloat16().npu(), variance_epsilon=1e-6)
    k_norm = SimpleNamespace(weight=torch.randn(256, generator=rng).bfloat16().npu(), variance_epsilon=1e-6)
    frequencies = (1.0 / 1e7**(torch.arange(0, 64, 2, dtype=torch.float32) / 64)).npu()
    module = SimpleNamespace(q_size=4096, kv_size=512, num_heads=16, num_kv_heads=2, head_dim=256, q_norm=q_norm,
                             k_norm=k_norm, pyasc_inv_freq=frequencies,
                             rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]))
    positions = torch.tensor([[1170, 42, 0], [1170, 12, 0], [1170, 23, 0]], device="npu")
    q, k, value, gate = prepare_qkv(module, x, positions)
    phases = positions.T[:, torch.arange(32, device="npu") % 3].float() * frequencies
    cos, sin = (fn(phases).repeat(1, 2).bfloat16()[:, None] for fn in (torch.cos, torch.sin))
    qg, keys, values = x.split((8192, 512, 512), -1)
    queries, gates = qg.view(3, 16, 512).chunk(2, -1)
    for before, norm, actual in ((queries, q_norm, q), (keys.view(3, 2, 256), k_norm, k)):
        f = before.float()
        f = (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6) * (1 + norm.weight.float())).bfloat16()
        first, second = f[..., :64].chunk(2, -1)
        rotated = f[..., :64] * cos + torch.cat((-second, first), dim=-1) * sin
        torch.testing.assert_close(actual, torch.cat((rotated, f[..., 64:]), -1).flatten(1), rtol=0, atol=0)
    torch.testing.assert_close(value, values, rtol=0, atol=0)
    torch.testing.assert_close(gate, gates.reshape(3, -1), rtol=0, atol=0)


def test_request_rows_follow_reordered_and_padded_batch():
    from pyasc_qwen4.request_rows import RequestRows, request_rows

    batch = SimpleNamespace(query_start_loc_np=[0, 1, 18, 20], num_reqs=3, num_tokens_after_padding=24,
                            num_computed_tokens_np=[42, 1152, 17], prefill_len_np=[41, 1169, 9000])
    assert request_rows(batch, 1536) == (RequestRows(0, 1, 0, 1), RequestRows(1, 18, 1152, 1169),
                                         RequestRows(18, 20, 0, 2), RequestRows(20, 24, 0, 4))


def test_split_prefill_rmsnorm_matches_one_shot_prompt():
    from pyasc_qwen4.group_norm import group_norm

    rng = torch.Generator().manual_seed(194)
    x = torch.randn(1169, 8192, generator=rng).bfloat16().npu()
    scale = torch.randn(8192, generator=rng).npu()
    g = x.float().reshape(-1, 4, 2048)
    expected = ((g * torch.rsqrt(g.square().mean(-1, keepdim=True) + 1e-6)).flatten(1) * scale).bfloat16()
    for lo, hi in ((0, 1152), (1152, 1169)):
        part = group_norm(x[lo:hi], scale, 1e-6, row_offset=lo, logical_rows=1169)
        torch.testing.assert_close(part, expected[lo:hi], atol=0, rtol=0)


@pytest.mark.parametrize("n,k", [(2048, 4096), (256, 8192), (4, 8192)])
def test_wide_projection_uses_logical_prefill_rows(n, k):
    from pyasc_qwen4.projection import wide_projection

    rng = torch.Generator().manual_seed(1169)
    x = torch.randn(1169, k, generator=rng).bfloat16().npu()
    w = torch.randn(n, k, generator=rng).bfloat16().npu()
    expected = F.linear(x, w)
    for lo, hi in ((0, 1152), (1152, 1169)):
        out = wide_projection(x[lo:hi], w, row_offset=lo, logical_rows=len(x))
        torch.testing.assert_close(out, expected[lo:hi], atol=0, rtol=0)
