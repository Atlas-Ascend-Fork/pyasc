# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card worker integration. Run separately with QWEN4_MODEL pointing at the BF16 checkpoint."""

import os
import pickle
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif("QWEN4_MODEL" not in os.environ, reason="Requires the Qwen4 BF16 checkpoint")


def _config(k):
    from vllm import EngineArgs
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    return EngineArgs(model=os.environ["QWEN4_MODEL"], dtype="bfloat16", enforce_eager=True, trust_remote_code=True,
                      max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=False,
                      gpu_memory_utilization=0.94, speculative_config={"method": "mtp", "num_speculative_tokens":
                                                                       k}).create_engine_config()


def _check_config(cfg):
    configs = cfg.model_config.hf_config, cfg.speculative_config.draft_model_config.hf_config
    for c, kind in zip(configs, ("qwen4_exp", "qwen4_exp_mtp"), strict=True):
        assert c.model_type == c.to_dict()["model_type"] == kind
        assert type(c).from_dict(c.to_dict()).model_type == kind
        assert pickle.loads(pickle.dumps(c)).model_type == kind
    assert configs[1].architectures == ["Qwen4ExpMTP"]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_mtp_config(k):
    cfg = _config(k)
    assert cfg.speculative_config.num_speculative_tokens == k
    _check_config(cfg)


def _norm(x, weight, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * (1 + weight.float())).to(x.dtype)


def _mix(layer, base):
    w = layer.hc_norm.weight.view(4, 2048)
    x = _norm(base.view(-1, 4, 2048), w, layer.config.rms_norm_eps).flatten(1)
    down = layer.input_mix_weight_down_block_inject if layer.use_combine else layer.input_mix_weight_down
    gates = F.linear(x, down.weight) / 4
    logits = F.linear(F.silu(gates[:, :256]), layer.input_mix_weight_up.weight)
    y = (x * logits.sigmoid()).view(-1, 4, 2048).mean(dim=1)
    return y, gates[:, 256:260].sigmoid() * 2 if layer.use_combine else None


def _moe(mlp, x):

    def expert(x, w13, w2):
        gate, up = F.linear(x, w13).chunk(2, -1)
        return F.linear(F.silu(gate) * up, w2)

    shared = mlp.shared_expert
    routed = mlp.experts.routed_experts
    dense = expert(x, shared.gate_up_proj.weight, shared.down_proj.weight)
    dense = dense * F.linear(x, mlp.shared_expert_gate.weight).sigmoid()
    weights, ids = F.linear(x, mlp.gate.weight).float().softmax(-1).topk(8)
    if mlp.pyasc_normalize_routes:
        weights = weights / weights.sum(-1, keepdim=True)
    weights = weights.to(x.dtype)
    result = torch.zeros_like(x)
    for i, row in enumerate(ids.tolist()):
        for j, e in sorted(enumerate(row), key=lambda pair: pair[1]):
            result[i] += weights[i, j] * expert(x[i:i + 1], routed.w13_weight[e], routed.w2_weight[e])[0]
    return result + dense


def _attention(layer, x):
    n = len(x)

    def rotate(y, norm):
        y = _norm(y, norm.weight, norm.variance_epsilon)
        c, s = layer.rotary_emb.pyasc_frequencies[:n, None].chunk(2, -1)
        a, b = y[..., :32], y[..., 32:64]
        return torch.cat([a * c - b * s, b * c + a * s, y[..., 64:]], -1)

    qg, k, v = F.linear(x, layer.qkv_proj.weight).split([8192, 512, 512], -1)
    q, gate = qg.view(n, 16, 512).chunk(2, -1)
    q = rotate(q, layer.q_norm).transpose(0, 1)
    k = rotate(k.view(n, 2, 256), layer.k_norm).transpose(0, 1).repeat_interleave(8, 0)
    v = v.view(n, 2, 256).transpose(0, 1).repeat_interleave(8, 0)
    score = (q @ k.transpose(1, 2)).float() / 16
    causal = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
    weights = score.masked_fill(causal, -torch.inf).softmax(-1).to(x.dtype)
    ctx = (weights @ v).transpose(0, 1) * gate.sigmoid()
    return F.linear(ctx.flatten(1), layer.o_proj.weight)


def _reference(draft, ids, hidden):

    def inject(base, y, gate):
        return base + (y[:, None] * gate[:, :, None]).flatten(1)

    m = draft.model
    eps = m.config.rms_norm_eps
    emb = F.embedding(ids, m.embed_tokens.weight)
    e = F.linear(_norm(emb, m.pre_fc_norm_embedding.weight, eps), m.fc_embedding.weight)
    h = _norm(hidden, m.pre_fc_norm_hidden.weight, eps)
    base = (F.linear(h.view(-1, 4, 2048), m.fc_hidden.weight) + e[:, None]).flatten(1)
    layer = m.layers[0]
    mixed, gates = _mix(layer.attn_hyper_connection, base)
    base = inject(base, _attention(layer.self_attn, mixed), gates)
    mixed, gates = _mix(layer.mlp_hyper_connection, base)
    feedback = inject(base, _moe(layer.mlp, mixed), gates)
    sample, _ = _mix(m.hyper_connection_mixer, feedback)
    return sample, feedback, F.linear(sample, draft.lm_head.weight)


def _pages(attn, n, storage, start=0):
    from qwen4_35b_a3b.vllm_plugin import paged_qsa

    raw = attn.indexer.raw_key_cache
    comp = attn.indexer.compressed_key_cache
    if start == 0:
        attn.kv_cache = storage.new_zeros((2, 2, 128, 2, 256))
        raw.kv_cache = storage.new_zeros((2, 8, 1, raw.head_size))
        comp.kv_cache = storage.new_zeros((2, 128, 1, 128))

    def ids(data):
        return torch.tensor(data, device=storage.device, dtype=torch.int32)

    mapping = ids(list(range(128 + start, 128 + start + n)))
    pages = paged_qsa.AttentionPages(ids([[1]]), ids([0, n]), ids([start + n]), 1, n, mapping)
    return {name: pages for name in (attn.layer_name, raw.prefix, comp.prefix)}


@torch.inference_mode()
def test_worker_mtp():
    from vllm import ModelRegistry
    from vllm.forward_context import set_forward_context
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    from vllm_ascend.models import register_model

    from qwen4_35b_a3b.vllm_plugin import register_mtp

    cfg = _config(3)
    register_model()
    register_mtp()
    assert ModelRegistry.models["Qwen4ExpMTP"].class_name == "PyAscQwen4ExpMTP"
    # Force the unfavorable plugin order just before construction of the real target.
    register_model()
    assert ModelRegistry.models["Qwen4ExpMTP"].class_name == "AscendQwen4ExpMTP"
    executor = UniProcExecutor(cfg)
    try:
        worker = executor.driver_worker.worker
        _check_config(worker.vllm_config)
        runner = worker.model_runner
        assert runner.rejection_sampler is not None
        assert runner.rejection_sampler.sampler is runner.sampler
        draft = runner.get_draft_model()
        assert type(draft).__name__ == "PyAscQwen4ExpMTP"
        assert len(draft.pyasc_loaded_names) == 31
        target = runner.model.language_model
        assert draft.model.embed_tokens.weight.data_ptr() == target.model.embed_tokens.weight.data_ptr()
        assert draft.lm_head.weight.data_ptr() == target.lm_head.weight.data_ptr()
        torch.manual_seed(104)
        for n in (1, 4):
            pages = _pages(draft.model.layers[0].self_attn, n, draft.lm_head.weight)
            ids = torch.tensor([114, 27, 863, 921][:n], device="npu")
            hidden = torch.randn(n, 8192, device="npu", dtype=torch.bfloat16)
            pos = torch.arange(n, device="npu")
            with set_forward_context(pages, cfg, num_tokens=n):
                sample, feedback = draft(ids, pos, hidden)
            actual = sample, feedback, draft.compute_logits(sample)
            expected = _reference(draft, ids, hidden)
            for name, got, ref in zip(("sample", "feedback", "logits"), actual, expected, strict=True):
                cos = F.cosine_similarity(got.cpu().double(), ref.cpu().double()).min().item()
                print(f"MTP n={n} {name} min_cos={cos:.8f}")
                assert got.shape == ref.shape and cos > 0.999
        groups = draft.model.layers[0].self_attn.pyasc_groups
        groups[:4].copy_(torch.arange(4 * 514, dtype=torch.int32).view(4, 514))
        draft.model.compact_topk_indices(torch.tensor([3, 0, 2], device="npu"))
        assert groups[:3, 0].tolist() == [3 * 514, 0, 2 * 514]
        draft.model.set_skip_topk(True)
        assert draft.model.layers[0].self_attn.indexer.skip_topk
        draft.model.set_skip_topk(False)
        _check_target(target.model, cfg)
        _check_lexical_batch(target.model, cfg)
        _check_index_sharing(draft, cfg)
    finally:
        executor.shutdown()


def _target_step(text, cfg, tokens, start, n, accepted):
    from vllm.forward_context import set_forward_context
    from qwen4_35b_a3b.vllm_plugin.paged_qsa import request_spans, step_tensors

    def ids(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    meta = {}
    common = dict(num_spec_decodes=1, num_spec_decode_tokens=n, num_actual_tokens=n, num_decodes=0, num_prefills=0,
                  num_decode_tokens=0, num_prefill_tokens=0, spec_query_start_loc=ids([0, n]),
                  num_accepted_tokens=ids([accepted]))
    w = text.embed_tokens.weight
    for layer in text.layers:
        if layer.ple is not None:
            ple = layer.ple
            if not start:
                ple.kv_cache = (w.new_zeros(2, 3 * ple.short_conv_dilation + 3, 8192), )
            meta[ple.prefix] = SimpleNamespace(**common, spec_state_indices_tensor=ids([1]))
        if layer.layer_type == "linear_attention":
            delta = layer.linear_attn
            if not start:
                delta.kv_cache = (w.new_zeros(5, 6, 8192), w.new_zeros(5, 32, 128, 128, dtype=torch.float32))
            meta[delta.prefix] = SimpleNamespace(**common, spec_state_indices_tensor=ids([[1, 2, 3, 4]]))
        else:
            meta.update(_pages(layer.self_attn, n, w, start))
    spans = request_spans.set(((0, n, start), ))
    step = step_tensors.set({})
    try:
        with set_forward_context(meta, cfg, num_tokens=n):
            text._mtp_hidden_buffer[:n].fill_(float("nan"))
            pos = torch.arange(start, start + n, device="npu")
            sample = text(tokens[start + 2:start + 2 + n], pos, query_start_loc=ids([0, n]),
                          ngram_context=tokens[None, start:start + 2])
            return sample, text._mtp_hidden_buffer[:n].clone()
    finally:
        step_tensors.reset(step)
        request_spans.reset(spans)


def _check_target(text, cfg):
    # Verify four, reject the final two, and replace them with different inputs.
    tokens = torch.tensor([1, 2, 114, 27, 863, 921], device="npu")
    sample, feedback = _target_step(text, cfg, tokens, 0, 4, 1)
    tokens[-2:] = torch.tensor([802, 31], device="npu")
    after = _target_step(text, cfg, tokens, 2, 2, 2)
    serial = [_target_step(text, cfg, tokens, i, 1, 1) for i in range(4)]
    for j, first in enumerate((sample, feedback)):
        actual = torch.cat((first[:2], after[j])).cpu().double()
        expected = torch.cat([row[j] for row in serial]).cpu().double()
        cosine = F.cosine_similarity(actual, expected)
        print(f"Target rollback stream={j} min_cos={cosine.min().item():.8f}")
        assert cosine.min() > 0.999


def _check_lexical_batch(text, cfg):
    from vllm.forward_context import set_forward_context
    from qwen4_35b_a3b.vllm_plugin.paged_qsa import request_spans

    def ids(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    ple = next(layer.ple for layer in text.layers if layer.ple is not None)
    history = 3 * ple.short_conv_dilation
    state = torch.randn(4, history + 5, 8192, device="npu", dtype=torch.bfloat16)
    initial = state.clone()
    tokens = ids([124, 32, 561, 781, 349, 27, 17])
    context = ids([[1, 1], [61, 82], [659, 702]])
    x = torch.randn(7, 8192, device="npu", dtype=torch.bfloat16)

    def run(meta, spans, hidden, inputs, ngram):
        saved = request_spans.set(spans)
        try:
            with set_forward_context({ple.prefix: meta}, cfg, num_tokens=len(inputs)):
                return ple(hidden, inputs, ids([0] + [hi for _, hi, _ in spans]), ngram)
        finally:
            request_spans.reset(saved)

    meta = SimpleNamespace(num_spec_decodes=1, num_spec_decode_tokens=4, num_decodes=1, num_decode_tokens=1,
                           num_prefills=1, num_prefill_tokens=2, spec_state_indices_tensor=ids([2]),
                           spec_token_indx=ids([2, 3, 4, 5]), non_spec_token_indx=ids([6, 0, 1]),
                           state_indices_tensor=ids([1, 3]), num_accepted_tokens=ids([1]),
                           spec_query_start_loc=ids([0, 4]), non_spec_query_start_loc=ids([0, 1, 3]))
    ple.kv_cache = (state, )
    y = run(meta, [(0, 2, 0), (2, 6, 7), (6, 7, 12)], x, tokens, context)
    ple.kv_cache = (initial, )
    for r, (lo, hi, start, slot) in enumerate([(0, 2, 0, 3), (2, 6, 7, 2), (6, 7, 12, 1)]):
        m = SimpleNamespace(num_spec_decodes=0, state_indices_tensor=ids([slot]))
        ref = run(m, [(0, hi - lo, start)], x[lo:hi], tokens[lo:hi], context[r:r + 1])
        torch.testing.assert_close(y[lo:hi].cpu(), ref.cpu(), rtol=0, atol=0)
        if slot == 2:
            torch.testing.assert_close(state[slot, -history:].cpu(), initial[slot, 2:2 + history].cpu())
        else:
            torch.testing.assert_close(state[slot].cpu(), initial[slot].cpu(), rtol=0, atol=0)
    # Padded leading storage and the three speculative rows of a cold prefill stay intact.
    assert torch.count_nonzero(state[3, :2]) and torch.count_nonzero(state[3, -3:])


def _check_index_sharing(draft, cfg):
    from vllm.forward_context import set_forward_context
    from qwen4_35b_a3b.vllm_plugin.paged_qsa import AttentionPages

    attn = draft.model.layers[0].self_attn
    raw, comp = attn.indexer.raw_key_cache, attn.indexer.compressed_key_cache
    w = draft.lm_head.weight
    attn.kv_cache = w.new_zeros((2, 18, 128, 2, 256))
    raw.kv_cache = w.new_zeros((2, 8, 1, raw.head_size))
    comp.kv_cache = w.new_zeros((6, 128, 1, 128))

    def ids(data):
        return torch.tensor(data, device="npu", dtype=torch.int32)

    def forward(start, n):
        page = AttentionPages(ids([list(range(1, 18))]), ids([0, n]), ids([start + n]), 1, n,
                              ids(list(range(128 + start, 128 + start + n))))
        meta = {attn.layer_name: page, raw.prefix: page, comp.prefix: page}
        with set_forward_context(meta, cfg, num_tokens=n):
            sample, _ = draft(ids([987] * n), torch.arange(start, start + n, device="npu"),
                              torch.randn(n, 8192, device="npu", dtype=torch.bfloat16))
            assert torch.isfinite(sample).all()

    forward(2048, 3)
    draft.model.compact_topk_indices(ids([2]))
    saved = attn.pyasc_groups[0, :512].clone()
    assert saved.tolist() == list(range(512))
    draft.model.set_skip_topk(True)
    try:
        forward(2051, 1)
        assert torch.equal(saved, attn.pyasc_groups[0, :512])
        assert torch.count_nonzero(raw.key_cache[1, 3]) and torch.count_nonzero(comp.kv_cache[5, 0])
        for cache in attn.kv_cache:
            assert torch.count_nonzero(cache[17, 3])
    finally:
        draft.model.set_skip_topk(False)
    forward(2052, 1)
    assert attn.pyasc_groups[0, 512].item() == 2053


def test_custom_sampler_preserves_runner_rejection(monkeypatch):
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from qwen4_35b_a3b.vllm_plugin import sampling
    from qwen4_35b_a3b.vllm_plugin.paged_qsa import ModelState

    installed = []
    monkeypatch.setattr(sampling, "install_sampler", installed.append)
    sampler = Sampler.__new__(Sampler)
    state = ModelState.__new__(ModelState)
    # A truthy pair, even (sampler, None), bypasses the V2 RejectionSampler constructor.
    assert state.custom_sampler(sampler) is None
    assert installed == [sampler]
