# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare paged speculative state against one committed token at a time."""

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config

from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import decode_conv
from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent
from qwen4_35b_a3b.kernels.deltanet.speculative import decode_conv_spec, ple_conv_spec, recurrent_spec
from qwen4_35b_a3b.kernels.layers.group_norm import group_norm, inject_norm
from qwen4_35b_a3b.kernels.layers.ple_gate import gate_table, normalized_gate_values
from qwen4_35b_a3b.vllm_plugin import paged_delta, paged_ple
from qwen4_35b_a3b.vllm_plugin.packed_rows import reduction_groups
from qwen4_35b_a3b.vllm_plugin.paged_qsa import step_tensors


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(100)


def _ids(x):
    return torch.tensor(x, dtype=torch.int32, device="npu")


def _rand(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="npu")


def _exact(x, y):
    torch.testing.assert_close(x.cpu(), y.cpu(), rtol=0, atol=0)


_CASES = [(k, a, q) for k in range(1, 4) for a in range(1, k + 2) for q in range(1, k + 2)]


@pytest.mark.parametrize("k,a,q", _CASES)
def test_prefixes(k, a, q):
    # Non-monotone physical slots, empty row, null row, and a second request with a different prefix.
    width = k + 1
    slots = _ids([[8, 5, 3, 7, 0], [0] * 5, [-1] * 5, [2, 1, 6, 4, 0]])[:, :width]
    starts, accepted = _ids([0, q, q, q + 1, q + 2]), _ids([a, 1, 1, width])
    x = _rand(q + 2, 8256)[:, :8192]
    taps = _rand(4, 8192)
    rows = [(0, 0, q, a - 1), (3, q + 1, 1, k)]
    for d in (1, 3):
        h = 3 * d
        state = _rand(9, h + k + 2, 8192)
        expected = state.clone()
        if d == 1:
            y = decode_conv_spec(x, state, taps, slots, starts, accepted)
        else:
            y = ple_conv_spec(x, state[:, 2:], taps, slots[:, 0], starts, accepted, d)
        ref = torch.zeros_like(y)
        for r, lo, length, offset in rows:
            page = int(slots[r, 0])
            base = 0 if d == 1 else 2
            past = expected[page, base + offset:base + offset + h].clone()
            buf = torch.stack([past, past])
            for t in range(lo, lo + length):
                ref[t:t + 1] = decode_conv(x[t:t + 1], buf, _ids([1]), taps, d)
            expected[page, base:base + h + length - 1] = torch.cat([past, x[lo:lo + length]])[1:]
        _exact(y, ref)
        _exact(state, expected)
    ssm = _rand(9, 32, 128, 128).float()
    expected = ssm.clone()
    g, beta = -torch.rand(q + 2, 32, device="npu"), torch.rand_like(_rand(q + 2, 32))
    result = recurrent_spec(y, g, beta, ssm, slots, starts, accepted)
    reference = torch.zeros_like(result)
    for r, lo, length, offset in rows:
        scratch = expected[:2].clone()
        scratch[1].copy_(expected[int(slots[r, offset])])
        for i in range(length):
            t = lo + i
            qkv = [z.view(1, 1, -1, 128) for z in y[t:t + 1].split((2048, 2048, 4096), -1)]
            recurrent(*qkv, g[None, t:t + 1], beta[None, t:t + 1], scratch, slots=_ids([1]), out=reference[None,
                                                                                                           t:t + 1])
            expected[int(slots[r, i])].copy_(scratch[1])
    _exact(result, reference)
    _exact(ssm, expected)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("fold_decode", [False, True])
def test_mixed_state(k, fold_decode):
    # A cold prefill first in PLE order, followed by spec and a warm one-token decode.
    q = k + 1
    n = 3 + q
    meta = SimpleNamespace(num_spec_decodes=1, num_spec_decode_tokens=q, num_actual_tokens=n, num_decodes=1,
                           num_prefills=1, num_decode_tokens=1, num_prefill_tokens=2,
                           spec_token_indx=_ids(list(range(2, n - 1))), non_spec_token_indx=_ids([n - 1, 0, 1]),
                           spec_state_indices_tensor=_ids([2]), spec_query_start_loc=_ids([0, q]),
                           num_accepted_tokens=_ids([k]), non_spec_query_start_loc=_ids([0, 1, 3]),
                           state_indices_tensor=_ids([1, 3]), non_spec_state_indices_tensor=_ids([1]),
                           prefill_state_indices=_ids([3]), prefill_has_initial_state=_ids([0]),
                           prefill_query_start_loc=_ids([0, 2]), checkpoint=None)
    layer = SimpleNamespace(short_conv_dilation=3, pyasc_taps=_rand(4, 8192))
    x, state = _rand(n, 8192), _rand(4, 9 + k, 8192)
    expected = state.clone()
    y = paged_ple._spec_conv(layer, meta, x, state, [(0, 2, 0), (2, n - 1, 10), (n - 1, n, 7)])
    ref = torch.empty_like(y)
    for lo, hi, slot, offset in [(0, 2, 3, 0), (2, n - 1, 2, k - 1), (n - 1, n, 1, 0)]:
        past = expected[slot, offset:offset + 9].clone()
        if not lo:
            past.zero_()
        buf = torch.stack([past, past])
        for t in range(lo, hi):
            ref[t:t + 1] = decode_conv(x[t:t + 1], buf, _ids([1]), layer.pyasc_taps, 3)
        expected[slot, :9] = buf[1]
        if slot == 2:
            expected[slot] = torch.cat([past, x[lo:hi]])[1:]
    _exact(y, ref)
    _exact(state, expected)
    layer.pyasc_conv_taps = layer.pyasc_taps
    layer.pyasc_dt_bias, layer.pyasc_rate = _rand(32), -torch.rand(32, device="npu")
    layer.kv_cache = (_rand(7, 3 + k, 8192), _rand(7, 32, 128, 128).float())
    saved = tuple(t.clone() for t in layer.kv_cache)
    meta.spec_state_indices_tensor = _ids([[2, 6, 4, 5]])[:, :q]
    out = _rand(n, 32, 128)
    ref = torch.empty_like(out)
    b, a = _rand(n, 32), _rand(n, 32)
    # Ascend's GDN builder can represent ordinary decodes as length-one prefills.
    batch = SimpleNamespace(**vars(meta))
    if fold_decode:
        batch.num_decodes = batch.num_decode_tokens = 0
        batch.num_prefills, batch.num_prefill_tokens = 2, 3
        batch.non_spec_token_indx = _ids([0, 1, n - 1]).long()
        batch.spec_token_indx = batch.spec_token_indx.long()
        batch.prefill_query_start_loc = _ids([0, 2, 3])
        batch.prefill_state_indices = _ids([3, 1])
        batch.prefill_has_initial_state = _ids([0, 1])
    ctx = step_tensors.set({})
    try:
        paged_delta.run_layer(layer, batch, x, b, a, out)
        updated, layer.kv_cache = layer.kv_cache, saved
        for lo, hi, spec, dec, pre in [(0, 2, 0, 0, 1), (2, n - 1, 1, 0, 0), (n - 1, n, 0, 1, 0)]:
            m = SimpleNamespace(**vars(meta))
            m.num_actual_tokens, m.num_spec_decodes = hi - lo, spec
            m.num_decodes, m.num_decode_tokens, m.num_prefills = dec, dec, pre
            paged_delta.run_layer(layer, m, x[lo:hi], b[lo:hi], a[lo:hi], ref[lo:hi])
        _exact(out, ref)
        for got, want in zip(updated, saved, strict=True):
            _exact(got, want)
    finally:
        step_tensors.reset(ctx)


@pytest.mark.parametrize("rows", [13, 55, 65, 128])
def test_serving_reductions_ignore_packed_neighbors(rows):
    # A live request can move from a decode-only batch into a packed prefill and back.
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    base, key = _rand(2, rows, 8192)
    update, gate = _rand(rows, 2048), _rand(rows, 4)
    table = gate_table(base.device)

    def outputs(s):
        hc = group_norm(base[s], norm.pyasc_scale, norm.eps, reduction_rows=1)
        residual = inject_norm(base[s], update[s], gate[s], norm, reduction_rows=1)
        ple = normalized_gate_values(base[s], key[s], update[s], table, norm, norm, norm, reduction_rows=1)
        return hc, *residual, *ple

    for batch, alone in zip(outputs(slice(None)), outputs(slice(-1, None)), strict=True):
        _exact(batch[-1:], alone)


@pytest.mark.parametrize("rows", [65, 89, 128])
def test_output_projection_packed_decode(rows):
    from qwen4_35b_a3b.vllm_plugin.model import _projection

    layer = SimpleNamespace(weight=_rand(2048, 4096))
    x = _rand(rows, 4096)
    spans = [(lo, min(lo + 4, rows), 10) for lo in range(0, rows, 4)]
    step = step_tensors.set({"reduction_groups": reduction_groups(spans)})
    try:
        packed = _projection(layer, x)
    finally:
        step_tensors.reset(step)
    _exact(packed, torch.cat([_projection(layer, batch) for batch in x.split(4)]))


@pytest.mark.parametrize("lengths", [(4, 4, 4, 61), (55, 1, 106), (4, 256, 256)])
def test_mixed_projection_and_norm_match_individual_requests(lengths):
    from qwen4_35b_a3b.vllm_plugin.model import _combine_and_mix, _projection
    from qwen4_35b_a3b.vllm_plugin.packed_rows import packed_apply

    rows = sum(lengths)
    base, key = _rand(2, rows, 8192)
    branch, gates, attn = _rand(rows, 2048), _rand(rows, 4), _rand(rows, 4096)
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    mixer = SimpleNamespace(hc_norm=norm, use_combine=True, pyasc_gate_weights=_rand(272, 8192) * 0.01,
                            input_mix_weight_up=SimpleNamespace(weight=_rand(8192, 256)))
    ple = SimpleNamespace(norm_key=norm, norm_query=norm, norm_conv=norm, pyasc_gate_table=gate_table(base.device))
    proj = SimpleNamespace(weight=_rand(2048, 4096))

    def compute(s):
        hc = _combine_and_mix(mixer, base[s], branch[s], gates[s])
        g = packed_apply(paged_ple._gate_rows, ple, base[s], key[s], branch[s])
        return *hc, *g, _projection(proj, attn[s])

    spans = [(sum(lengths[:i]), sum(lengths[:i + 1]), 20 if n <= 4 else 0) for i, n in enumerate(lengths)]
    step = step_tensors.set({"reduction_groups": reduction_groups(spans)})
    try:
        batch = compute(slice(None))
    finally:
        step_tensors.reset(step)
    for lo, hi, _ in spans:
        for packed, alone in zip(batch, compute(slice(lo, hi)), strict=True):
            _exact(packed[lo:hi], alone)
