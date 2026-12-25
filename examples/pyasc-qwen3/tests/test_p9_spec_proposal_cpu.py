# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Local tests of host proposals, real input preparation and greedy commit control flow."""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.vllm_plugin.spec_policy import (
    CausalGate,
    VERIFY_BUCKETS,
    VERIFY_MS,
    _survival,
    allocate,
    baseline_drafts,
    continuation,
    match_suffix,
    packed_drafts,
    policy_name,
)

ROOT = Path(__file__).resolve().parents[1]


def config(**changes):
    return NS(
        **dict(dict(k=63, min_n=1, max_n=4, wide_draft_max_reqs=16, max_model_len=40960, max_rows=4608), **changes))


def test_baseline_default_and_explicit_routing(monkeypatch):
    for key in ("PYASC_SPEC_BUCKET_PACK", "PYASC_SPEC_ADAPTIVE", "PYASC_SPEC_POLICY"):
        monkeypatch.delenv(key, raising=False)
    assert policy_name({}) == "baseline"
    monkeypatch.setenv("PYASC_SPEC_BUCKET_PACK", "1")
    assert policy_name({}) == "bucket_pack"
    monkeypatch.setenv("PYASC_SPEC_ADAPTIVE", "1")
    assert policy_name({}) == "adaptive"
    monkeypatch.setenv("PYASC_SPEC_POLICY", "baseline")
    assert policy_name({}) == "baseline"
    assert policy_name({"pyasc_spec_policy": "adaptive"}) == "adaptive"
    with pytest.raises(ValueError):
        policy_name({"pyasc_spec_policy": "auto"})


def test_suffix_backoff_and_request_boundaries():
    ids = np.array([4, 5, 1, 4, 5, 2, 3, 4, 5], dtype=np.int32)
    assert match_suffix(ids, 1, 4) == (5, 2)
    assert match_suffix(ids, 3, 4) == (0, 0)
    assert continuation(ids, 1, 4, 8, True).tolist() == [2, 3, 4, 5]
    histories = np.array([[3, 4] * 48, list(range(96)), [3, 4] * 48], dtype=np.int32)
    histories[0, 64:] = -1  # uncommitted/stale draft tail
    assert match_suffix(histories[0, :64], 1, 4) == (62, 40)
    for policy in (baseline_drafts, packed_drafts):
        assert policy(config(), 3, [0, 1], [64] * 3, histories, 5) == [[3, 4, 3, 4, 3], [], []]


def test_packing_at_graph_and_scheduler_boundaries():
    assert VERIFY_BUCKETS == (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 448, 512)
    assert [VERIFY_MS[k] for k in (64, 128, 192)] == [33.175, 38.747, 40.413]
    matches = np.array([0] * 20 + [10] * 12)
    limits = np.full(32, 15)
    lengths = allocate(matches, limits, 512).tolist()
    assert lengths == [0] * 20 + [14] * 4 + [13] * 8
    assert 32 + sum(lengths) == 192
    assert 32 + sum(allocate(matches, limits, 160)) == 160
    assert 32 + sum(allocate(np.full(32, 40), np.full(32, 31), 512)) == 512
    assert not any(allocate(np.array([1] + [0] * 7), np.full(8, 2), 256))  # 8 -> 16 loses
    assert sum(allocate(np.array([10] + [0] * 7), np.full(8, 15), 256)) == 15
    histories = np.ones((32, 128), dtype=np.int32)
    assert [len(d) for d in baseline_drafts(config(), 32, range(32), [64] * 32, histories)] == [15] * 32
    assert [len(d) for d in packed_drafts(config(), 32, range(32), [64] * 32, histories)] == [15] * 32
    assert not any(packed_drafts(config(), 8, range(8), [64] * 8, histories, 0))
    assert len(packed_drafts(config(max_model_len=67), 1, [0], [64], histories)[0]) == 2


def test_small_allocations_match_exhaustive_throughput_optimum():
    rng = random.Random(97)
    for _ in range(80):
        count = rng.randrange(1, 5)
        matches = np.array(rng.choices([0, 1, 2, 6, 10, 40], k=count))
        limits = np.array([rng.randrange(7) if m else 0 for m in matches])
        budget = rng.randrange(count, count + 20)
        priors = [_survival(m) for m in matches]

        def rate(lengths):
            rows = count + sum(lengths)
            if rows > budget:
                return 0.
            expected = sum(a / (1 + b * j) for (a, b), n in zip(priors, lengths) for j in range(n))
            return (count + expected) / VERIFY_MS[next(k for k in VERIFY_BUCKETS if k >= rows)]

        optimum = max(rate(x) for x in product(*(range(limit + 1) for limit in limits)))
        result = allocate(matches, limits, budget)
        assert np.all((0 <= result) & (result <= limits))
        assert rate(result) == pytest.approx(optimum)


def test_gate_only_learns_from_previous_small_proposal():
    gate = CausalGate()
    owner = object()
    gate.observe(owner, 8, 1)
    for i in range(4):
        assert gate.allow(8 + i)
        gate.observe(owner, 9 + i, 1)
    assert not gate.allow(12)
    gate.observe(owner, 13, 1)  # A skipped step cannot increase the miss streak.
    assert gate.allow(13)
    gate.observe(owner, 16, 3)
    assert gate.misses == 0 and gate.allow(16)
    gate.observe(owner, 20, 1)  # discontinuous callback
    assert not gate.misses
    gate.skip = 4
    gate.observe(object(), 8, 1)
    assert gate.allow(8)


def load_source(name, relative):
    spec = spec_from_file_location(name, ROOT / relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Buffer:
    """Minimal scalar buffer interface for executing the actual commit_rows body on CPU."""

    def __init__(self, *args):
        self.data = []

    def set_global_buffer(self, data):
        self.data = data

    def get_value(self, index):
        return self.data[index]

    def set_value(self, index, value):
        self.data[index] = value

    def get(self, dtype):
        return self

    def __add__(self, offset):
        return self.data[offset:]


@pytest.fixture(scope="module")
def host():
    # No runtime or device initialization. Replace only external imports and
    # scalar DSL primitives. Reuse the existing CPU runner and real metadata code.
    with pytest.MonkeyPatch.context() as patch:

        def stub(name, **attrs):
            module = ModuleType(name)
            vars(module).update(attrs)
            patch.setitem(sys.modules, name, module)
            return module

        class Base:

            def __init__(self, cfg, runner):
                self.runner = runner
                vars(self).update(vars(config(max_rows=cfg.scheduler_config.max_num_batched_tokens)))

        noop = lambda *args: None
        asc = stub("asc", jit=lambda fn=None, **opts: fn or (lambda f: f), GlobalAddress=int, ConstExpr=list, int32=int,
                   GlobalTensor=Buffer, TBuf=Buffer, TPosition=NS(VECCALC=0), range=range,
                   TPipe=lambda: NS(init_buffer=noop), HardEvent=NS(V_S=0, S_MTE3=1), set_flag=noop, wait_flag=noop,
                   get_block_idx=lambda: asc.row,
                   duplicate=lambda buf, value, count: buf.set_global_buffer([value] * count),
                   data_copy=lambda dst, src, count: dst.data.__setitem__(slice(count), src.data))
        asc.runtime = stub("asc.runtime")
        asc.runtime.config = stub("asc.runtime.config", KernelType=NS(AIV_ONLY=0))
        stub("asc.runtime.launcher", torch_npu_graph_capture=None, torch_npu_launch_batch=None)
        stub("kernels.sampling", greedy=None, greedy_active=None)
        stub("kernels.gemm.raw_prefill_mm", lm_head_active=None)
        stub("kernels.verified_sampling", commit_greedy_active=None)
        stub("vllm.forward_context", get_forward_context=None, override_forward_context=None)
        stub("vllm.v1.spec_decode.metadata", SpecDecodeMetadata=NS)
        stub("vllm_ascend").ops = stub("vllm_ascend.ops")
        stub("vllm_ascend.utils", lmhead_tp_enable=lambda: False, vllm_version_is=lambda v: v == "0.23.0")
        stub("vllm_ascend.spec_decode.ngram_proposer", AscendNgramProposer=Base)
        stub("vllm_ascend.attention.attention_v1", AscendAttentionState=NS(DecodeOnly=0, SpecDecoding=1,
                                                                           PrefillNoCache=2, ChunkedPrefill=3))
        plugin = "adapters.vllm_plugin."
        stub(plugin + "lookahead", single_row_hidden=None)
        graph = load_source(plugin + "verification_graph", "adapters/vllm_plugin/verification_graph.py")
        patch.setitem(sys.modules, plugin + "verification_graph", graph)
        fast = load_source(plugin + "fast_inputs", "adapters/vllm_plugin/fast_inputs.py")
        patch.setitem(sys.modules, plugin + "fast_inputs", fast)
        ngram = load_source(plugin + "ngram", "adapters/vllm_plugin/ngram.py")
        runner = load_source("cpu_runner", "tests/test_fast_inputs.py")
        commit = load_source("cpu_commit", "kernels/verified_sampling.py")
        yield NS(graph=graph, fast=fast, make_runner=runner._make_runner, proposer=ngram.AdaptiveNgramProposer,
                 commit=commit.commit_rows, asc=asc)


def commit_cpu(host, selected, meta, id_stride=1):
    stride = (max(meta.num_draft_tokens) + 8) // 8 * 8
    output = Buffer()
    output.data = np.full((len(meta.num_draft_tokens) * stride, ), -999, dtype=np.int32)
    args = [
        t.tolist()
        for t in (meta.draft_token_ids, meta.cu_num_draft_tokens, meta.target_logits_indices, meta.bonus_logits_indices)
    ]
    for row in range(len(meta.num_draft_tokens)):
        host.asc.row = row
        host.commit(selected, *args, output, stride, id_stride)
    return output.data.reshape(-1, stride).tolist()


def set_requests(runner, sizes, prompts, maxima):
    batch = runner.input_batch
    batch.num_reqs = len(sizes)
    batch.req_ids = [f"r{i}" for i in range(batch.num_reqs)]
    batch.req_id_to_index = {key: i for i, key in enumerate(batch.req_ids)}
    batch.num_tokens_no_spec = sizes
    batch.num_prompt_tokens[:batch.num_reqs] = prompts
    batch.num_computed_tokens_cpu[:batch.num_reqs] = np.array(sizes) - 1
    batch.sampling_metadata = NS(all_greedy=True, no_penalties=True, max_num_logprobs=None)
    batch.spec_decode_unsupported_reqs = set()
    runner.requests = {
        key:
        NS(
            num_tokens=size, sampling_params=NS(max_tokens=maximum, min_tokens=0, logit_bias=None, bad_words=None,
                                                allowed_token_ids=None, structured_outputs=None, extra_args=None,
                                                thinking_token_budget=None))
        for key, size, maximum in zip(batch.req_ids, sizes, maxima)
    }


@pytest.mark.parametrize("policy", ["baseline", "bucket_pack", "adaptive"])
def test_real_proposer_reserves_kv_output_and_final_bonus(host, policy):
    runner, _ = host.make_runner(max_blocks=1, max_model_len=256)
    cfg = NS(additional_config={"pyasc_spec_policy": policy}, model_config=NS(logits_processors=[]),
             scheduler_config=NS(max_num_batched_tokens=64))
    runner.vllm_config = cfg
    set_requests(runner, [124, 66, 70, 65, 64], [60] * 5, [96, 9, 11, 20, 10])
    batch = runner.input_batch
    batch.token_ids_cpu[:] = 2
    batch.spec_decode_unsupported_reqs.add("r3")
    proposer = host.proposer(cfg, runner)
    result = proposer.propose([[2], [2], [2], [2], []])
    assert list(map(len, result)) == ([31, 31, 31, 0, 0] if policy == "baseline" else [3, 2, 0, 0, 0])
    batch.sampling_metadata.all_greedy = False
    assert proposer.propose([[2], [2], [2], [2], []]) == [[2] * 31] * 3 + [[], []]


def test_adaptive_small_calls_shared_owners_and_reused_id(host):
    runner, _ = host.make_runner(max_model_len=4096)
    cfg = NS(additional_config={"pyasc_spec_policy": "adaptive"}, model_config=NS(logits_processors=[]),
             scheduler_config=NS(max_num_batched_tokens=256))
    runner.vllm_config = cfg
    set_requests(runner, [32, 32], [24, 24], [64, 64])
    proposer = host.proposer(cfg, runner)
    calls = []

    def small(history, request, ngram):
        calls.append(len(history))
        return [31] * 6

    proposer.small_draft = NS(depth=6, capacity=2048, propose=small)
    assert proposer.propose([[3], [4]]) == [[], []]
    batch = runner.input_batch
    batch.num_reqs, batch.req_ids = 1, ["r0"]
    assert proposer.propose([[5]]) == [[]]
    set_requests(runner, [32], [24], [64])  # new state, same string ID
    for size in range(32, 38):
        batch.num_tokens_no_spec[0] = size
        result = proposer.propose([[1]])
        assert result == ([[]] if size == 36 else [[31] * 6])
    assert calls == [32, 33, 34, 35, 37]
    set_requests(runner, [32], [24], [11])
    assert proposer.propose([[1]]) == [[31, 31]]
    batch.token_ids_cpu[0, :32] = 7
    assert proposer.propose([[1]]) == [[7, 7]]  # don't switch a clipped copy to 0.6B
    set_requests(runner, [2043], [2000], [64])
    assert proposer.propose([[1]]) == [[]]
    assert len(calls) == 6


def prepare(runner, prep, drafts, prefill=0):
    batch = runner.input_batch
    spec = {}
    lengths = []
    for row, (req, draft) in enumerate(zip(batch.req_ids, drafts)):
        start = int(batch.num_computed_tokens_cpu[row]) + 1
        if draft:
            spec[req] = draft
            batch.token_ids_cpu[row, start:start + len(draft)] = draft
        lengths.append(1 + len(draft))
    if prefill:
        lengths[-1] = prefill
    scheduler = NS(total_num_scheduled_tokens=sum(lengths), num_scheduled_tokens=dict(zip(batch.req_ids, lengths)),
                   scheduled_spec_decode_tokens=spec)
    return prep(scheduler, np.array(lengths, dtype=np.int32))


@pytest.mark.parametrize("widths", [[1, 18, 32, 4], [64, 3, 1, 16], [5] * 32, [16] * 32])
def test_ragged_verifier_replay_and_commit(host, monkeypatch, widths):
    n, rows = len(widths), sum(widths)
    bucket = next(b for b in VERIFY_BUCKETS if b >= rows)
    runner, bt = host.make_runner(max_reqs=n, max_blocks=4, max_tokens=512, max_model_len=512)
    runner._model_forward = None
    runner.vllm_config = NS(additional_config={}, model_config=NS(logits_processors=[]))
    starts = [125 + i % 4 for i in range(n)]
    set_requests(runner, [s + 1 for s in starts], [100] * n, [256] * n)
    bt.block_table.np[:] = np.arange(n * 4).reshape(n, 4)[:, ::-1] + 7
    drafts = [[100 * i + j for j in range(d - 1)] for i, d in enumerate(widths)]
    indices, meta, actual = prepare(runner, host.fast.FastSyncInputPrep(runner), drafts)
    stops = np.cumsum(widths).tolist()
    assert actual == rows and indices.tolist() == list(range(rows))
    assert runner._pyasc_padded_to == bucket
    assert runner.query_start_loc.gpu.tolist() == [0, *stops]
    assert runner.query_lens.tolist() == widths
    assert meta.num_draft_tokens == [d - 1 for d in widths]
    assert meta.bonus_logits_indices.tolist() == [s - 1 for s in stops]
    assert meta.draft_token_ids.tolist() == [t for d in drafts for t in d]
    positions = [p for start, width in zip(starts, widths) for p in range(start, start + width)]
    owners = [i for i, d in enumerate(widths) for _ in range(d)]
    slots = [int(bt.block_table.np[i, p // 128]) * 128 + p % 128 for i, p in zip(owners, positions)]
    assert len(set(slots)) == rows
    assert bt.slot_mapping.gpu[:bucket].tolist() == slots + [-1] * (bucket - rows)
    assert runner.positions[:bucket].tolist() == positions + [0] * (bucket - rows)

    # Supply an already-captured graph with CPU backing buffers. The production
    # replay method still stages group descriptors and trims selected logits.
    graph = host.graph.VerificationGraphs(runner)
    table = bt.block_table.gpu
    groups = torch.zeros(4 + 4 * bucket, dtype=torch.int32)
    staging = torch.zeros_like(groups)
    buffers = (runner.input_ids.gpu, runner.positions, bt.slot_mapping.gpu, table, groups, staging, staging.numpy())
    selected = torch.arange(bucket) if bucket <= 64 else None
    graph.graphs[bucket, table.size(1), True, False] = (NS(replay=lambda: None), buffers, torch.ones(
        (bucket, 2)), selected, None)
    full_model = NS(_pyasc_verified_selected=None)
    runner.get_model = lambda: full_model
    attn = NS(num_prefills=0, actual_seq_lengths_q=stops, slot_mapping=bt.slot_mapping.gpu, block_tables=table)
    monkeypatch.setattr(host.graph, "get_forward_context", lambda: NS(attn_metadata={"layer": attn}))
    assert len(graph.replay(rows, runner.input_ids.gpu[:rows], runner.positions[:rows])) == rows
    if selected is not None:
        assert full_model._pyasc_verified_selected.tolist() == list(range(rows))
    else:
        assert full_model._pyasc_verified_selected is None
    packed = host.graph.pack_verify_groups(stops, bucket)
    assert groups[:len(packed)].tolist() == packed
    assert packed[1:4] == [rows, 1, 0]
    covered = []
    for owner, start, length, _ in np.array(packed[4:]).reshape(-1, 4):
        assert 1 <= length <= 16 and start == len(covered)
        if start < rows:
            assert owners[start:start + length] == [owner] * length
        covered.extend(range(start, start + length))
    assert covered == list(range(bucket))

    targets, expected = [], []
    for i, draft in enumerate(drafts):
        hits = (0, len(draft), len(draft) // 2)[i % 3]
        accepted = draft[:hits] + [9000 + i]
        targets.extend(accepted + [8888] * (len(draft) - hits))
        expected.append(accepted)
    output = commit_cpu(host, targets, meta)
    strided = [-999] * (16 * len(targets))
    strided[::16] = targets
    assert commit_cpu(host, strided, meta, id_stride=16) == output
    for result, truth in zip(output, expected):
        assert result == truth + [-1] * (len(result) - len(truth))


def test_mixed_prefill_uses_only_last_prompt_logit_and_row_owners(host):
    runner, _ = host.make_runner()
    set_requests(runner, [125, 100, 1], [90, 90, 128], [128] * 3)
    indices, meta, total = prepare(runner, host.fast.FastSyncInputPrep(runner), [[5] * 17, [], []], 128)
    assert runner.with_prefill and total == 147 and runner._pyasc_padded_to == 0
    assert indices.tolist() == [*range(19), 146]
    assert meta.bonus_logits_indices.tolist() == [17, 18, 19]
    assert meta.draft_token_ids.tolist() == [5] * 17
    desc = host.graph.pack_verify_groups([18, 19], 64, row_owners=True)
    assert desc[4:16] == [0, 0, 16, 0, 16, 16, 2, 0, 18, 18, 1, 0]


def test_randomized_greedy_equivalence_mixed_arrivals_and_eos(host):
    rng = random.Random(90217)
    eos = 1001
    cases = []
    for i in range(1056):
        period = rng.randint(1, 7)
        prefix = rng.choices(range(32), k=period)
        prompt = (prefix * 160)[:rng.randint(24, 145)]
        maximum = rng.randint(1, 37)
        stop = rng.randrange(maximum) if i % 3 == 0 else maximum + 1
        cases.append((prompt, maximum, stop, period, rng.randrange(3)))

    def target(i, history):
        prompt, _, stop, period, mode = cases[i]
        offset = len(history) - len(prompt)
        if offset == stop:
            return eos
        if mode == 0 or (mode == 1 and offset % 7):
            return history[-period]
        return (history[-1] * 17 + history[-3] * 13 + i + offset) % 97

    def pure(i):
        prompt, maximum, *_ = cases[i]
        result = []
        while len(result) < maximum:
            result.append(target(i, prompt + result))
            if result[-1] == eos:
                break
        return result

    truth = [pure(i) for i in range(len(cases))]

    def generate(propose):
        runner, bt = host.make_runner(max_reqs=32, max_tokens=512, max_model_len=256, max_blocks=2)
        bt.block_table.np[:] = np.arange(64).reshape(32, 2)
        prep = host.fast.FastSyncInputPrep(runner)
        outputs = [[] for _ in cases]
        active = []
        waiting = 0
        while active or waiting < len(cases):
            for _ in range(min(7, 32 - len(active), len(cases) - waiting)):
                i = waiting
                waiting += 1
                prompt, maximum, *_ = cases[i]
                outputs[i].append(target(i, prompt))
                if outputs[i][-1] != eos and maximum > 1:
                    active.append(i)
            if not active:
                continue
            active.reverse()  # row order and owners change after completions
            n = len(active)
            histories = [cases[i][0] + outputs[i] for i in active]
            sizes = list(map(len, histories))
            maxima = [cases[i][1] for i in active]
            rooms = [cases[i][1] - len(outputs[i]) - 1 for i in active]
            set_requests(runner, sizes, [len(cases[i][0]) for i in active], maxima)
            ids = runner.input_batch.token_ids_cpu
            for row, history in enumerate(histories):
                ids[row, :len(history)] = history
            kwargs = {"rooms": rooms} if propose is packed_drafts else {}
            drafts = propose(config(max_model_len=256), n, range(n), sizes, ids, **kwargs)
            drafts = [d[:room] for d, room in zip(drafts, rooms)]
            _, meta, _ = prepare(runner, prep, drafts)
            # Evaluate even the invalid suffix after a mismatch on its own
            # hypothetical history. Its logits must never escape the verifier.
            selected = [target(i, h + d[:j]) for i, h, d in zip(active, histories, drafts) for j in range(len(d) + 1)]
            chunks = commit_cpu(host, selected, meta) if meta else [[token] for token in selected]
            running = []
            for i, chunk in zip(active, chunks):
                assert chunk[0] >= 0
                for token in chunk:
                    if token < 0:
                        break
                    outputs[i].append(token)
                    if token == eos:
                        break
                assert len(outputs[i]) <= cases[i][1]
                if outputs[i][-1] != eos and len(outputs[i]) < cases[i][1]:
                    running.append(i)
            active = running
        return outputs

    assert generate(baseline_drafts) == generate(packed_drafts) == truth


def test_replay_controls_no_modeled_low_hit_regression():
    sim = load_source("p9_sim", "tests/perf/sim_p9_spec_proposal.py")
    for name, case in sim.controls():
        base = sim.replay(*case, "baseline")
        packed = sim.replay(*case, "bucket_pack")
        adaptive = sim.replay(*case, "adaptive")
        assert packed["decode_tok_s"] >= base["decode_tok_s"], name
        assert adaptive["decode_tok_s"] >= packed["decode_tok_s"], name
        if name == "reject/c1":
            assert 0 < adaptive["small_calls"] < base["small_calls"]
            assert adaptive["small_hits"] == 0
