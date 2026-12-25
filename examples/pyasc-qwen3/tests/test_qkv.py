# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401

from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv


@pytest.mark.parametrize("rows", [5, 32])
def test_rotated_q_and_paged_kv(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(33)
    x = torch.randn(rows, 48, 128, generator=rng).bfloat16()
    qw, kw = torch.randn(2, 128, generator=rng).bfloat16()
    angles = torch.randn(32, 64, generator=rng)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    pos = torch.randperm(32, generator=rng)[:rows]
    slot = torch.randperm(32, generator=rng)[:rows]
    slot[3] = -1

    def rotate(heads, w):
        data = heads.float()
        norm = (data * (data.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w).bfloat16()
        left, right = norm.float().chunk(2, dim=-1)
        cos, sin = table[pos, None].float().chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).bfloat16()

    k = torch.zeros(2, 16, 8, 128, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    kn, vn = k.npu(), v.npu()
    q = prepare_qkv(x.flatten(1).npu(), qw.npu(), kw.npu(), table.npu(), pos.npu(), slot.npu(), kn, vn)
    valid = slot >= 0
    k.flatten(0, 1)[slot[valid]] = rotate(x[:, 32:40], kw)[valid]
    v.flatten(0, 1)[slot[valid]] = x[valid, 40:]
    torch.testing.assert_close(q.cpu(), rotate(x[:, :32], qw), atol=0.016, rtol=0.008)
    torch.testing.assert_close(kn.cpu(), k, atol=0.016, rtol=0.008)
    torch.testing.assert_close(vn.cpu(), v, atol=0, rtol=0)


def test_dense_prefill_heads_match_paged_cache():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    batch, rows = 2, 128
    packed = torch.randn(batch * rows, 6144, device="npu", dtype=torch.bfloat16)
    qw, kw = packed.new_empty(2, 128).normal_()
    rope = packed.new_empty(rows, 128).normal_()
    positions = torch.arange(rows, device=packed.device).repeat(batch)
    slots = torch.arange(batch * rows, device=packed.device).roll(rows)
    cache = packed.new_zeros(2, batch, rows, 8, 128)
    args = (packed, qw, kw, rope, positions, slots)
    query = prepare_qkv(*args, *cache)
    alternate = torch.zeros_like(cache)
    qh, kh, vh = prepare_qkv(*args, *alternate, dense_rows=rows)
    assert torch.equal(cache, alternate)
    for head_count, result, source in ((32, qh, query), (8, kh, cache[0].flatten(0, 1)[slots]),
                                       (8, vh, cache[1].flatten(0, 1)[slots])):
        expected = source.view(batch, rows, head_count, 128).transpose(1, 2).reshape_as(result)
        assert result.dtype == expected.dtype == torch.bfloat16
        assert torch.equal(result, expected)


@pytest.mark.parametrize("rows", [5, 32, 128])
def test_cube_cache_matches_token_major(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(rows, 6144, dtype=torch.bfloat16, device="npu")
    qw, kw = x.new_empty(2, 128).normal_()
    rope = x.new_empty(256, 128).normal_()
    pos = torch.arange(rows, device=x.device)
    slots = torch.randperm(256, device=x.device)[:rows]
    slots[1] = -1
    nd = x.new_zeros(2, 2, 128, 8, 128)
    nz = x.new_zeros(2, 2, 8, 8, 128, 16)
    dense = rows if rows == 128 else 0
    a = prepare_qkv(x, qw, kw, rope, pos, slots, *nd, dense_rows=dense)
    b = prepare_qkv(x, qw, kw, rope, pos, slots, *nz, dense_rows=dense)
    if dense:
        assert all(torch.equal(head, other) for head, other in zip(a, b))
    else:
        assert torch.equal(a, b)
    expected = nd.view(2, 2, 128, 8, 8, 16).permute(0, 1, 3, 4, 2, 5)
    assert torch.equal(nz, expected)
