# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import asc.runtime.config as config
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch
import pytest

from kernels.attention.cube_decode import cube_decode
from kernels.attention.decode_paged_attn import paged_attention
from kernels.attention.split_decode import split_decode


def test_paged_attention():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(91)
    q = torch.randn(3, 32, 128, generator=rng).bfloat16()
    k, v = torch.randn(2, 6, 16, 8, 128, generator=rng).bfloat16()
    pages = torch.tensor([[4, 1, 0], [2, 5, 3]])
    owners = torch.tensor([0, 1, 0])
    ends = torch.tensor([1, 31, 37])
    expected = []
    for row, (owner, end) in enumerate(zip(owners, ends)):
        keys, vals = [t[pages[owner]].flatten(0, 1)[:end].float().repeat_interleave(4, 1) for t in (k, v)]
        scores = torch.einsum("hd,thd->ht", q[row].float(), keys) / 128**0.5
        expected.append(torch.einsum("ht,thd->hd", scores.softmax(-1), vals))
    args = [t.npu() for t in (q, k, v, pages, owners, ends)]
    got = paged_attention(*args).cpu()
    torch.testing.assert_close(got, torch.stack(expected).bfloat16(), atol=0.008, rtol=0.008)
    assert torch.equal(got, paged_attention(*args).cpu())


@pytest.mark.parametrize("attention", [paged_attention, cube_decode, split_decode])
def test_long_context_split_merge(attention):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(381)
    q = torch.randn(3, 32, 128, generator=rng).bfloat16()
    k, v = torch.randn(2, 32, 128, 8, 128, generator=rng).bfloat16()
    pages = torch.randperm(32, generator=rng).unsqueeze(0)
    lengths = torch.tensor([1023, 4095, 4096])
    key, val = [t[pages[0]].flatten(0, 1).float() for t in (k, v)]
    expected = []
    for query, length in zip(q, lengths):
        dots = torch.einsum("hgd,thd->hgt", query.float().view(8, 4, 128), key[:length]) / 128**0.5
        expected.append(torch.einsum("hgt,thd->hgd", dots.softmax(-1), val[:length]).reshape(32, 128))
    args = [t.npu() for t in (q, k, v, pages, torch.zeros_like(lengths), lengths)]
    got = attention(*args, splits=8).cpu()
    torch.testing.assert_close(got, torch.stack(expected).bfloat16(), atol=0.001, rtol=0.008)
    for _ in range(8):
        assert torch.equal(got, attention(*args, splits=8).cpu())


@pytest.mark.parametrize("blocks,last,splits", [(64, 8192, 1), (73, 9253, 2)])
def test_split_decode_mixed_lengths(blocks, last, splits):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(153)
    # Exercise each side of the 16-token copy alignment and the half-page cutoff.
    lengths = torch.tensor([0, 1, 129, 143, 144, 145, 191, 192, 193, last])
    q = torch.randn(len(lengths), 32, 128, generator=rng).bfloat16()
    k, v = torch.randn(2, blocks, 128, 8, 128, generator=rng).bfloat16()
    pages = torch.randperm(blocks, generator=rng)
    args = [t.npu() for t in (q, k, v, pages.unsqueeze(0), torch.zeros_like(lengths), lengths)]
    got = split_decode(*args, splits=splits).cpu()
    assert got[0].count_nonzero() == 0
    for row in range(1, len(q)):
        key, val = [t[pages].flatten(0, 1)[:lengths[row]].float() for t in (k, v)]
        scores = torch.einsum("hgd,thd->hgt", q[row].float().view(8, 4, 128), key) / 128**0.5
        expected = torch.einsum("hgt,thd->hgd", scores.softmax(-1), val).reshape(32, 128)
        torch.testing.assert_close(got[row].float(), expected, atol=0.004, rtol=0.008)
    assert torch.equal(got, split_decode(*args, splits=splits).cpu())
    nz = [t.view(blocks, 128, 8, 8, 16).permute(0, 2, 3, 1, 4).contiguous() for t in args[1:3]]
    packed_result = split_decode(args[0], *nz, *args[3:], splits=splits)
    assert torch.equal(got, packed_result.cpu())
    # The scheduler may pad a captured decode row with a large stale position.
    # Its negative slot must prevent every page read and produce zeros.
    table = args[3].expand(len(q), -1)
    slots = args[-1].clone()
    slots[0] = -1
    pos = args[-1] - 1
    pos[0] = 20000
    out = torch.empty_like(args[0])
    split_decode(args[0], *nz, table, slots, pos, splits=splits, scheduled=True, output=out)
    assert torch.equal(got, out.cpu())


def test_pipelined_decode_matches_each_request():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(2418)
    batch, blocks = 17, 20
    q = torch.randn(batch, 32, 128, generator=rng).bfloat16().npu()
    key, value = torch.randn(2, blocks, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    table = torch.stack([torch.randperm(blocks, generator=rng) for _ in range(batch)]).int().npu()
    # Different Cube cores see short, long and empty first requests. Later
    # jobs reuse both scratch slots, including in the incomplete final wave.
    lengths = torch.tensor([128, 2177, 0, 1153, 2049, 1, 7, 2560, 95, 0, 751, 1024, 2143, 15, 16, 2180, 1]).npu()
    slots = torch.where(lengths > 0, 0, -1)
    positions = torch.where(lengths > 0, lengths - 1, 10000)

    def run(rows):
        return split_decode(q[rows], key, value, table[rows], slots[rows], positions[rows], 1, scheduled=True)

    expected = torch.cat([run(slice(i, i + 1)) for i in range(batch)]).cpu()
    for _ in range(3):
        assert torch.equal(run(slice(None)).cpu(), expected)
