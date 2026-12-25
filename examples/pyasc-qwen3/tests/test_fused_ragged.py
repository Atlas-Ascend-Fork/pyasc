# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check fused QKV writes, including untouched pages and padding, against the two-kernel path."""

import pytest
import torch
import torch_npu  # noqa: F401
import asc.runtime.config as config

from adapters.vllm_plugin.ragged_graph import build_plan, fused_destinations, host_plan
from kernels.attention.ragged_tiles import prepare_and_attend, ragged_attention
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv


@pytest.mark.parametrize(
    "counts,lengths,reserved",
    [
        ([1, 511, 1024], [48, 1024, 1024], 16),
        ([6, 99, 104], [1024, 349, 266], 0),
        ([1024, 1024], [1024, 1024], 0),
        ([1, 511, 1024], [48, 1024, 1024], 32),
    ],
)
def test_fused_destinations_preserve_kv(counts, lengths, reserved):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(419)
    decodes = int(counts[0] == 1)
    total = sum(counts[decodes:])
    padded = (total + 511) // 512 * 512
    rows = reserved + padded
    qcap, kcap = padded + 2048, max(4608, 2 * padded) + 2048
    full, tasks, bounds, scatter = build_plan(counts, lengths, decodes, reserved, rows, qcap, kcap)
    tiles, dest = fused_destinations(counts, lengths, decodes, reserved, rows)
    geometry = tuple(counts[decodes:]), tuple(lengths[decodes:])
    host = host_plan(*geometry, reserved, rows, qcap, kcap, torch.int32)
    fields = ([len(tiles)] + [v for tile in tiles for v in tile], tasks, bounds, scatter, dest)
    for data, field in zip(host, fields):
        assert torch.equal(data, torch.tensor(field, dtype=torch.int32).flatten())

    def indices(data):
        return torch.tensor(data, device="npu", dtype=torch.int32)

    def descriptors(items):
        return indices([len(items)] + [v for item in items for v in item])

    def bf16(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=rng).npu()

    common = indices(tasks), indices(bounds), indices(scatter), qcap, kcap
    ref_plan = (descriptors(full), *common)
    fused_plan = (descriptors(tiles), *common, indices(dest))
    table = torch.stack([torch.arange(36) + 36 * (i % 3) for i in range(64)]).int()
    positions = torch.zeros(padded, dtype=torch.int64)
    slots = torch.full((padded, ), -1, dtype=torch.int64)
    start = 0
    for owner, (count, length) in enumerate(zip(counts[decodes:], lengths[decodes:]), reserved):
        pos = torch.arange(length - count, length)
        positions[start:start + count] = pos
        slots[start:start + count] = table[owner, pos // 128].long() * 128 + pos % 128
        start += count
    positions, slots, table = positions.npu(), slots.npu(), table.npu()
    packed, qw, kw, rope = bf16(padded, 6144), bf16(128), bf16(128), bf16(4608, 128)
    key, value = bf16(108, 8, 8, 128, 16), bf16(108, 8, 8, 128, 16)
    ref_key, ref_value = key.clone(), value.clone()
    query = packed.new_zeros((rows, 32, 128))
    query[reserved:] = prepare_qkv(packed, qw, kw, rope, positions, slots, ref_key, ref_value)
    expected = packed.new_zeros((rows, 4096))
    actual = torch.zeros_like(expected)
    ragged_attention(query, ref_key, ref_value, table, ref_plan, expected)
    prepare_and_attend(packed, qw, kw, rope, positions, slots, key, value, table, fused_plan, actual)
    torch.testing.assert_close(key, ref_key, rtol=0, atol=0)
    torch.testing.assert_close(value, ref_value, rtol=0, atol=0)
    active = slice(reserved, reserved + total)
    torch.testing.assert_close(actual[active], expected[active], rtol=0, atol=0)
