# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check private graph staging, dummy capture and replay with changing page ownership."""

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config

from qwen4_35b_a3b.kernels.deltanet.speculative import decode_conv_spec, ple_conv_spec, recurrent_spec
from qwen4_35b_a3b.kernels.runtime.launch import prepare_submission
from qwen4_35b_a3b.vllm_plugin import spec_graph
from qwen4_35b_a3b.vllm_plugin.paged_qsa import AttentionPages, _batched, step_tensors


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)
    prepare_submission()
    torch.manual_seed(104)


def _ids(data):
    return torch.tensor(data, dtype=torch.int32, device="npu")


def _rand(*sz):
    return torch.randn(sz, dtype=torch.bfloat16, device="npu")


def _layer(pages):
    norm = SimpleNamespace(pyasc_scale=torch.ones(128, device="npu"), variance_epsilon=1e-6)
    raw = SimpleNamespace(key_cache=_rand(3, 8, 1, 128),
                          rope_position_cache=torch.zeros(3, 8, 1, 3, device="npu", dtype=torch.int64))
    bank = SimpleNamespace(kv_cache=_rand(2 * pages + 1, 32, 1, 128))
    idx = SimpleNamespace(raw_key_cache=raw, compressed_key_cache=bank, q_layernorm=norm, k_layernorm=norm,
                          rotary_emb=SimpleNamespace(pyasc_frequencies=_rand(16384, 64)))
    return SimpleNamespace(kv_cache=tuple(_rand(2, 2 * pages + 1, 128, 2, 256)), indexer=idx, q_norm=norm)


@pytest.mark.parametrize("width,limit", [(1, 2048), (2, 2048), (3, 2048), (4, 2048), (3, 8192), (2, 16384)])
def test_uniform_graph(monkeypatch, width, limit):
    batch, pages = 2, limit // 128
    n = width * batch
    layer = _layer(pages)
    raw = layer.indexer.raw_key_cache
    cache = [*layer.kv_cache, layer.indexer.compressed_key_cache.kv_cache, raw.key_cache, raw.rope_position_cache]
    scale = torch.ones(256, device="npu")
    ctx = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(spec_graph, "get_forward_context", lambda: ctx)
    owner = SimpleNamespace()
    captured = []

    def run(packed, axes):
        meta = ctx.attn_metadata
        step = step_tensors.get()
        captured.append(True)
        co = packed[:, :64].view(1, n, 64)
        si = packed[:, 64:128].view(1, n, 64)
        return _batched(layer, meta["main"], meta["raw"], meta["comp"], packed, axes, co, si, packed[:, -640:-128],
                        packed[:, -128:], (scale, scale), step)

    for i in range(3):
        starts = [127 + i, limit // 2 - 1 + i]
        table = [list(range(1, pages + 1)), list(range(1 + pages, 1 + 2 * pages))]
        if i == 1:
            table.reverse()
        meta = {}
        for key, mapping in [("main", table), ("comp", table), ("raw", [[2], [1]] if i == 1 else [[1], [2]])]:
            meta[key] = AttentionPages(_ids(mapping), _ids([0, width, n]), _ids([s + width for s in starts]), 2, n)
        ctx.attn_metadata = meta
        axes = torch.tensor([s + t for s in starts for t in range(width)], device="npu").repeat(3, 1)
        inputs = _rand(n, 9856), axes
        before = [x.clone() for x in cache]
        step = step_tensors.set({"uniform": (batch, width, limit)})
        try:
            expected = run(*inputs).clone()
        finally:
            step_tensors.reset(step)
        reference = [x.clone() for x in cache]
        for dst, src in zip(cache, before, strict=True):
            dst.copy_(src)
        captured.clear()
        got = spec_graph.replay(owner, run, inputs, batch, width, limit, draft=True)
        assert ctx.attn_metadata is meta and len(captured) == (2 if not i else 0)
        torch.testing.assert_close(got.cpu(), expected.cpu(), atol=0, rtol=0)
        for a, b in zip(cache, reference, strict=True):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_graph_state_rollback(monkeypatch, width):
    ctx = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(spec_graph, "get_forward_context", lambda: ctx)
    batch, n = 2, width * 2
    owner = SimpleNamespace(pyasc_spec_prefix="gdn")
    pages = 1 + n
    conv, ple = _rand(pages, 2 + width, 8192), _rand(pages, 8 + width, 8192)
    taps = _rand(4, 8192)
    state = torch.randn(pages, 32, 128, 128, device="npu")
    caches = conv, state, ple
    g, beta = torch.rand(n, 32, device="npu").neg(), _rand(n, 32)

    def run(x, pos):
        m = ctx.attn_metadata["gdn"]
        args = m.spec_state_indices_tensor, m.spec_query_start_loc, m.num_accepted_tokens
        y = decode_conv_spec(x, conv, taps, *args)
        z = recurrent_spec(y, g, beta, state, *args)
        p = ple_conv_spec(x, ple, taps, ctx.attn_metadata["ple"].spec_state_indices_tensor, *args[1:], 3)
        return z, p

    spans = [(0, width, 10), (width, n, 20)]
    for accepted in range(1, width + 1):
        slots = _ids(list(range(1, n + 1))).view(batch, width)
        if accepted % 2:
            slots = slots.flip(0)
        common = dict(num_spec_decodes=batch, num_prefills=0, num_decodes=0, num_spec_decode_tokens=n,
                      num_accepted_tokens=_ids([accepted,
                                                width + 1 - accepted]), spec_query_start_loc=_ids([0, width, n]))
        ctx.attn_metadata = {
            "gdn": SimpleNamespace(**common, spec_state_indices_tensor=slots), "ple":
            SimpleNamespace(**common, spec_state_indices_tensor=slots[:, 0])
        }
        inputs = _rand(n, 8192), _ids(list(range(n)))
        before = [t.clone() for t in caches]
        expected = run(*inputs)
        after = [t.clone() for t in caches]
        for dst, src in zip(caches, before, strict=True):
            dst.copy_(src)
        got = spec_graph.target_graph(owner, run, inputs, spans)
        for x, y in zip([*got, *caches], [*expected, *after], strict=True):
            torch.testing.assert_close(x.cpu(), y.cpu(), atol=0, rtol=0)
    assert len(owner.pyasc_verify_graphs) == 1
    ctx.attn_metadata["gdn"].num_prefills = 1
    assert spec_graph.target_graph(owner, run, inputs, spans) is None
