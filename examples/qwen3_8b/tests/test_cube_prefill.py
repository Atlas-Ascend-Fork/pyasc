# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch
import asc.runtime.config as config

from kernels.attention.cube_prefill import cube_prefill
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
from models.qwen3_8b.prefill_fwd import prefill_chunk


@pytest.mark.parametrize("rows,prefix", [(129, 0), (1024, 0), (513, 512), (195, 191)])
def test_chunked_cube_attention(rows, prefix):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(580)
    pages = (prefix + rows + 127) // 128
    key, value = torch.randn(2, pages, 128, 8, 128, generator=rng).bfloat16()
    q = torch.randn(rows, 32, 128, generator=rng).bfloat16()
    order = torch.randperm(pages, generator=rng)
    actual = cube_prefill(q.npu(), key.npu(), value.npu(), order.int().npu(), prefix).cpu()
    k, v = (x[order].flatten(0, 1)[:prefix + rows].transpose(0, 1).repeat_interleave(4, 0).float()
            for x in (key, value))
    mask = torch.arange(prefix + rows)[None, :] <= prefix + torch.arange(rows)[:, None]
    expected = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1).float(), k, v, mask)
    torch.testing.assert_close(actual.float(), expected.transpose(0, 1), rtol=0.015, atol=0.012)


def test_two_prefills_with_distinct_pages():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(337)
    rows, prefix = 135, 31
    q = torch.randn(2 * rows, 32, 128, generator=rng).bfloat16().npu()
    k, v = torch.randn(2, 4, 128, 8, 128, generator=rng).bfloat16().npu()
    pages = torch.tensor([[2, 0, -1], [3, 1, -1]], dtype=torch.int32, device="npu")[:, :2]
    expected = torch.cat([cube_prefill(x, k, v, p, prefix) for x, p in zip(q.chunk(2), pages)])
    output = torch.empty_like(q)
    cube_prefill(q, k, v, pages, prefix, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    nz = [t.view(4, 128, 8, 8, 16).permute(0, 2, 3, 1, 4).contiguous() for t in (k, v)]
    cube_prefill(q, *nz, pages, prefix, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,prefix", [(2048, 2048), (195, 191), (63, 2049)])
def test_nz_continuation_matches_token_major(rows, prefix):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(17)
    page_count = (rows + prefix + 127) // 128
    key, value = torch.randn(2, page_count, 128, 8, 128, generator=rng).bfloat16().npu()
    query = torch.randn(rows, 32, 128, generator=rng).bfloat16().npu()
    pages = torch.randperm(page_count, generator=rng).int().npu().view(1, -1)
    expected = cube_prefill(query, key, value, pages, prefix)
    nz = [t.view(page_count, 128, 8, 8, 16).permute(0, 2, 3, 1, 4).contiguous() for t in (key, value)]
    actual = cube_prefill(query, *nz, pages, prefix)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_aligned_continuations_with_distinct_cached_prefixes():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(727)
    rows, prefix = 128, 128
    pages = torch.tensor([[2, 0, -1], [1, 3, -1]], dtype=torch.int32, device="npu")[:, :2]
    pos = torch.arange(prefix, prefix + rows, device="npu").repeat(2)
    slots = (pages[:, 1:] * 128 + torch.arange(rows, device="npu")).flatten()

    def bf16(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().npu()

    packed, qw, kw, rope = bf16(2 * rows, 6144), bf16(128), bf16(128), bf16(256, 128)
    key, value = bf16(2, 4, 8, 8, 128, 16)
    ref_key, ref_value = key.clone(), value.clone()
    q = prepare_qkv(packed, qw, kw, rope, pos, slots, ref_key, ref_value)
    expected = cube_prefill(q, ref_key, ref_value, pages, prefix)
    actual = prefill_chunk(packed, qw, kw, rope, pos, slots, key, value, pages, rows, prefix)
    for result, reference in ((actual, expected), (key, ref_key), (value, ref_value)):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
