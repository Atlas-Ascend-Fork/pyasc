# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""910B4 correctness checks for strict opt-in prefill implementations."""

from importlib.util import find_spec

import pytest

if find_spec("torch_npu") is None:
    pytest.skip("Requires torch_npu", allow_module_level=True)
import torch
import torch_npu  # noqa: F401
import asc.runtime.config as config
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from kernels.attention import cube_prefill_v2 as v2
from kernels.attention import cube_prefill_v3 as v3
from kernels.attention.cube_prefill import attend_packed_heads, cube_prefill
from kernels.attention.cube_prefill_opt import attend_packed_heads as pipelined_heads
from kernels.attention.paged_prefill import paged_cube_prefill
from models.qwen3_8b.prefill_fwd import _eager_query, prefill_chunk


@pytest.fixture(autouse=True)
def platform():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))


def tensors(batch, count, prefix):
    rng = torch.Generator().manual_seed(771)
    length = prefix + count
    pages = (length + 127) // 128
    table = torch.full((batch, pages + 2), -1, dtype=torch.int32)
    order = torch.randperm(batch * pages, generator=rng).view(batch, pages)
    table[:, :pages] = order
    q = torch.randn(batch, count, 32, 128, generator=rng).bfloat16()
    cache = torch.randn(2, batch * pages, 128, 8, 128, generator=rng).bfloat16()
    if length % 128:
        cache[:, order[:, -1], length % 128:] = float("nan")
    nz = cache.view(2, batch * pages, 128, 8, 8, 16).permute(0, 1, 3, 4, 2, 5).contiguous()
    logical = cache[:, order].flatten(2, 3)[:, :, :length].transpose(2, 3).contiguous()
    return q, logical, nz.npu(), table.npu()[:, :pages]


@pytest.mark.parametrize("batch,count,prefix", [
    (1, 64, 0),
    (1, 128, 64),
    (1, 513, 512),
    (1, 63, 2049),
    (2, 192, 128),
    (2, 195, 191),
    (2, 192, 448),
    (2, 1024, 128),
    (1, 2048, 0),
])
def test_paged_and_dense_prefill(batch, count, prefix):
    q, logical, nz, table = tensors(batch, count, prefix)
    query = q.flatten(0, 1).npu()
    heads = q.transpose(1, 2).reshape(batch * 32, count, 128).contiguous().npu()
    if batch == 1:
        table = table[0].long()
    baseline = cube_prefill(query, *nz, table, prefix).cpu()
    out = query.new_empty((batch * count, 4096))
    for packed, src in [(False, query), (True, heads)]:
        for attend in (paged_cube_prefill, v2.paged_cube_prefill, v3.paged_cube_prefill):
            out.fill_(float("nan"))
            actual = attend(src, *nz, table, prefix, out, packed_query=packed)
            assert actual.data_ptr() == out.data_ptr()
            host = actual.cpu()
            torch.testing.assert_close(host.float(), baseline.float(), rtol=0, atol=1e-3)
            if attend is v2.paged_cube_prefill:
                paired = host
            elif attend is v3.paged_cube_prefill:
                torch.testing.assert_close(host.float(), paired.float(), rtol=0, atol=1e-3)

    if prefix % 64 == 0 and count % 64 == 0:
        k, v = logical.flatten(1, 2).npu()
        dense = attend_packed_heads(heads, k, v, count, prefix).cpu()
        opt = pipelined_heads(heads, k, v, count, prefix).cpu()
        opt_v2 = v2.attend_packed_heads(heads, k, v, count, prefix).cpu()
        torch.testing.assert_close(dense, baseline, rtol=0, atol=0)
        torch.testing.assert_close(opt.float(), dense.float(), rtol=0, atol=1e-3)
        torch.testing.assert_close(opt_v2.float(), dense.float(), rtol=0, atol=1e-3)

    wide = paged_cube_prefill(heads, *nz, table, prefix, packed_query=True, kv_tile=1024).cpu()
    actual = host
    # Check every output at short lengths and sample query rows at longer lengths.
    pos = torch.arange(0, count, max(count // 32, 1))
    mask = torch.arange(count + prefix) <= pos[:, None] + prefix
    for group in range(8):
        sl = slice(group * 4, group * 4 + 4)
        k, v = logical[:, :, group:group + 1].float()
        scores = q[:, pos, sl].transpose(1, 2).float() @ k.transpose(-1, -2)
        weights = (scores * (128**-0.5)).masked_fill(~mask, -torch.inf).softmax(-1)
        expected = (weights @ v).transpose(1, 2)
        for result in (paired, actual, wide):
            torch.testing.assert_close(result.view_as(q)[:, pos, sl].float(), expected, rtol=0.015, atol=0.012)


@pytest.mark.parametrize("attend", [paged_cube_prefill, v2.paged_cube_prefill, v3.paged_cube_prefill])
def test_graph_replay_uses_current_page_table(attend):
    q, _, nz, table = tensors(2, 192, 128)
    heads = q.transpose(1, 2).reshape(64, 192, 128).contiguous().npu()
    attend(heads, *nz, table, 128, packed_query=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        actual = attend(heads, *nz, table, 128, packed_query=True)
    table.copy_(table.flip(0))
    graph.replay()
    expected = cube_prefill(heads, *nz, table, 128, packed_query=True)
    torch.testing.assert_close(actual.cpu().float(), expected.cpu().float(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("attention,module", [("paged_v2", v2), ("paged_v3", v3)])
def test_eager_scratch_is_stream_local_and_graph_independent(attention, module):
    count = 128
    _, _, nz, table = tensors(1, count, 0)
    pos = torch.arange(count, device="npu")
    values = torch.randn(2, count, 6144).bfloat16().npu()
    weight = torch.ones(128, dtype=torch.bfloat16, device="npu")
    rope = torch.ones(count, 128, dtype=torch.bfloat16, device="npu")

    def run(i, cache):
        return prefill_chunk(values[i], weight, weight, rope, pos, pos, *cache, table, count, 0, attention=attention)

    caches = [nz.clone(), nz.clone()]
    refs = [run(i, caches[i]).cpu() for i in range(2)]
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    torch.npu.synchronize()
    _eager_query.cache_clear()
    module._eager_buffers.cache_clear()
    outputs = []
    for _ in range(2):
        for i, stream in enumerate(streams):
            with torch.npu.stream(stream), torch_npu_launch_batch(synchronize=False):
                outputs.append(run(i, caches[i]))
    torch.npu.synchronize()
    for i, result in enumerate(outputs):
        assert torch.equal(result.cpu(), refs[i % 2])
    for cache in (_eager_query, module._eager_buffers):
        assert (cache.cache_info().hits, cache.cache_info().misses) == (2, 2)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        actual = run(0, caches[0])
    for cache in (_eager_query, module._eager_buffers):
        assert (cache.cache_info().hits, cache.cache_info().misses) == (2, 2)
        cache.cache_clear()
    graph.replay()
    assert torch.equal(actual.cpu(), refs[0])


@pytest.mark.parametrize("count,prefix", [(1088, 0), (576, 448), (195, 191)])
@pytest.mark.parametrize("attend", [v2.paged_cube_prefill, v3.paged_cube_prefill])
def test_paired_causal_diagonal(count, prefix, attend):
    """A future sentinel must vanish exactly. Visible sentinels identify the KV group."""
    pages = (count + prefix + 127) // 128
    order = torch.arange(pages - 1, -1, -1)
    table = order.int().npu()
    q = torch.zeros(32, count, 128, dtype=torch.bfloat16, device="npu")
    key = torch.zeros(pages, 8, 8, 128, 16, dtype=torch.bfloat16, device="npu")
    # Cross a page and a 512-column tile where possible. Leave padding poisoned.
    for pos in sorted({0, min(count - 1, 512 - prefix), count - 1}):
        absolute = prefix + pos
        raw = torch.zeros(pages, 128, 8, 128, dtype=torch.bfloat16)
        raw.view(-1, 8, 128)[count + prefix:] = float("nan")
        raw.view(-1, 8, 128)[absolute] = 128 * torch.arange(1, 9)[:, None]
        value = raw[order].view(pages, 128, 8, 8, 16).permute(0, 2, 3, 1, 4).contiguous().npu()
        out = attend(q, key, value, table, prefix, packed_query=True).cpu()
        assert torch.count_nonzero(out[:pos]) == 0
        heads = (torch.arange(32) // 4 + 1) * 128
        denom = (prefix + torch.arange(pos, count) + 1).float()
        expected = (heads / denom[:, None]).bfloat16()
        torch.testing.assert_close(out[pos:], expected[:, :, None].expand(-1, -1, 128), rtol=0, atol=0)


@pytest.mark.parametrize("count,prefix", [(128, 0), (192, 448), (135, 31)])
def test_prefill_chunk_writes_cache_and_output(count, prefix):
    batch = 2
    _, _, nz, table = tensors(batch, count, prefix)
    pos = torch.arange(prefix, prefix + count).repeat(batch, 1)
    slots = table.cpu().gather(1, pos // 128).long() * 128 + pos % 128
    rng = torch.Generator().manual_seed(904)

    def values(*shape):
        return torch.randn(shape, generator=rng).bfloat16().npu()

    args = (values(batch * count,
                   6144), values(128), values(128), values(prefix + count,
                                                           128), pos.flatten().npu(), slots.flatten().npu())
    cache = nz.clone()
    ref = prefill_chunk(*args, *cache, table, count, prefix, attention="baseline")
    for variant in ("pipelined", "paged", "pipelined_v2", "paged_v2", "paged_v3"):
        kv = nz.clone()
        out = ref.new_empty((batch * count, 4096))
        result = prefill_chunk(*args, *kv, table, count, prefix, output=out, attention=variant)
        assert result.data_ptr() == out.data_ptr()
        torch.testing.assert_close(kv.cpu(), cache.cpu(), rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(result.cpu().float(), ref.cpu().float(), rtol=0, atol=1e-3)
