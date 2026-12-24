# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run P10's actual packet, scheduler guards, commit bodies and runner hooks on CPU."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from adapters.vllm_plugin import VERIFY_BUCKETS, VERIFY_CLEAN
from kernels import p6
from kernels.gemm.verify_plan import verify_scope
from models.qwen3_8b.decode_step import prepare_verify_workspace, verify_mode

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = spec_from_file_location("p10", ROOT / path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


helpers = module("tests/test_p7_draft_rocket_cpu.py")
load, fake_runner = helpers.load, helpers.fake_runner
fast = module(helpers.PLUGIN + "fast_spec_step.py")
verify = load(helpers.VERIFY, "pack_verify_groups", "_fill_verify_groups", "is_plain_greedy", "VerificationGraphs",
              VERIFY_BUCKETS=VERIFY_BUCKETS)
BUCKETS = verify.VerificationGraphs.buckets


class Scalar(int):

    def cast(self, dtype):
        return self


class Buffer:

    def __init__(self):
        self.data = np.full(64, -1, dtype=np.int32)

    def set_global_buffer(self, data):
        self.data = data

    def get_value(self, i):
        return Scalar(self.data[i])

    def set_value(self, i, value):
        self.data[i] = value


def commits():
    # Execute both the reference and compact PyAsc kernel bodies. Addresses
    # are int32 offsets into the destination array, including the DMA tail.
    asc = NS(GlobalTensor=Buffer, range=range, int32=int, TPosition=NS(VECCALC=0), get_block_idx=lambda: asc.block,
             TPipe=lambda: NS(init_buffer=lambda *a: None), TBuf=lambda kind: NS(get=lambda dtype: Buffer()),
             HardEvent=NS(S_MTE3=0, V_S=1), set_flag=lambda *a: None, wait_flag=lambda *a: None,
             duplicate=lambda buf, value, count: buf.data.fill(value))

    def write(dst, src, count):
        assert dst.data % 8 == 0 and count % 8 == 0
        asc.result[dst.data:dst.data + count] = src.data[:count]

    asc.data_copy = write
    api = load("kernels/verified_sampling.py", "_commit_pairs", "_commit_packed", "_commit_row", asc=asc)

    class Address:

        def __init__(self, words):
            self.words = words

        def __add__(self, offset):
            return self.words[offset:]

        def __getitem__(self, offset):
            return self.words[offset]

    def replay(p, selected, *, packed=None, committed=None, id_stride=1):
        rows = len(selected)
        if id_stride != 1:
            storage = np.full(rows * id_stride, -999, dtype=np.int32)
            storage[::id_stride] = selected
            selected = storage
        if packed is not None:
            asc.result = committed.numpy()
            for asc.block in range(rows):
                api._commit_packed(selected, Address(packed.numpy()), p.buffers[4].numpy(), 0, id_stride)
        asc.result = p.pairs.numpy().ravel()
        for asc.block in range(len(p.pairs) // 4):
            api._commit_pairs(selected, p.buffers[0].numpy(), p.ends.numpy(), p.buffers[4].numpy(), 0, id_stride)

    def reference(selected, meta, n):
        if meta is None:
            return [[int(token)] for token in selected]
        asc.result = np.full(n * 64, -999, dtype=np.int32)
        for row in range(n):
            api._commit_row(selected, meta.draft_token_ids.numpy(), meta.cu_num_draft_tokens.numpy(),
                            meta.target_logits_indices.numpy(), meta.bonus_logits_indices.numpy(), 0, row, 64, 64)
        return [line[line >= 0].tolist() for line in asc.result.reshape(n, 64)]

    return replay, reference


def packet(r, bt):
    return fast.PackedStep(r.input_ids.gpu, r.positions, bt.slot_mapping.gpu, bt.block_table.gpu, BUCKETS[-1],
                           verify._fill_verify_groups)


def test_opt_in(monkeypatch):
    monkeypatch.delenv("PYASC_SPEC_FAST_LOOP", raising=False)
    assert not fast.enabled({})
    assert fast.enabled({"pyasc_fast_spec_step": True})
    monkeypatch.setenv("PYASC_SPEC_FAST_LOOP", "1")
    assert fast.enabled({}) and not fast.enabled({"pyasc_fast_spec_step": False})


@pytest.mark.parametrize("n", [1, 3, 8, 32])
def test_one_copy_each_way_stable_views_and_page_reuse(n, monkeypatch):
    _, r, bt = fake_runner(n, True)
    bt.slot_mapping.gpu = bt.slot_mapping.gpu.long()
    p = packet(r, bt)
    p.pages[:] = bt.block_table.np
    copies = []
    original = torch.Tensor.copy_

    def audit(dst, src, non_blocking=False):
        assert non_blocking and dst.is_contiguous() and src.is_contiguous()
        copies.append((dst.data_ptr(), src.data_ptr(), dst.numel() * dst.element_size()))
        return original(dst, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", audit)
    p.pairs.fill_(0)
    for i in range(2):
        p.pack(n + 1, np.full(n, 128, dtype=np.int32), np.arange(n) + i, [[] for _ in range(n)])
        p.upload(n)
        p.download(n)
        p.wait()
        size = p.dynamic + (0 if i else n * p.row_words)
        assert copies == [(p.device.data_ptr(), p.host.data_ptr(), size * 4),
                          (p.result.data_ptr(), p.pairs.data_ptr(), n * 8)]
        copies.clear()
        ids, pos, slots, pages, groups = p.graph_views(n + 1)
        assert ids.tolist() == [*range(i, n + i), 0]
        assert pos.tolist() == [128] * n + [0]
        assert slots.tolist() == (p.pages[:, 1] * 128).tolist() + [-1]
        assert np.array_equal(pages.numpy(), p.pages)
        assert groups[2:4].tolist() == [64 + n, 0]
        assert all(view.untyped_storage().data_ptr() == p.device.data_ptr() for view in (*p.buffers, p.ends))
    with pytest.raises(RuntimeError):
        p.result[0, 0] = 1
        p.unpack([[] for _ in range(n)], 151936)


@pytest.mark.parametrize("n", [1, 3, 8, 32])
def test_random_trajectories_against_p7_and_p2p3(n):
    """4 batch sizes x 128 independent histories x 6 consecutive steps."""
    replay, reference = commits()
    prep, r, bt = fake_runner(n, True)
    b = r.input_batch
    p = packet(r, bt)
    b.req_id_to_index = {req: i for i, req in enumerate(b.req_ids)}
    rng = np.random.default_rng(2710 + n)
    for _ in range(128):
        p.pages_live = False
        p.pages[:] = bt.block_table.np[:] = rng.integers(1, 50000, p.pages.shape)
        starts = b.num_computed_tokens_cpu
        starts[:] = rng.integers(120, 129, n) + 128 * rng.integers(1, 32, n)
        last = rng.integers(1, 151936, n)
        for step in range(6):
            widths = rng.integers(0, 12, n, dtype=np.int32)
            if step in (0, 5):
                widths[:] = 0  # Z
            if step == 1:
                widths[0] = 63
            drafts = [rng.integers(0, 151936, w).tolist() for w in widths]
            selected = []
            for i, (pos, draft) in enumerate(zip(starts, drafts)):
                b.token_ids_cpu[i, pos:pos + 1 + len(draft)] = [last[i], *draft]
                accepted = int(rng.integers(len(draft) + 1))
                selected.extend(draft[:accepted] + rng.integers(0, 151936, len(draft) + 1 - accepted).tolist())
            total = len(selected)
            sched = NS(scheduled_spec_decode_tokens={req: d
                                                     for req, d in zip(b.req_ids, drafts)
                                                     if d}, total_num_scheduled_tokens=total,
                       num_scheduled_tokens=dict(zip(b.req_ids, widths + 1)))
            _, meta, _ = prep(sched, widths + 1)
            bucket = next(size for size in BUCKETS if size >= total)
            p.pack(bucket, starts, last, drafts)
            p.upload(n)
            ids, pos, slots, pages, groups = p.graph_views(bucket)
            assert torch.equal(ids, r.input_ids.gpu[:bucket])
            assert torch.equal(pos, r.positions[:bucket])
            assert torch.equal(slots, bt.slot_mapping.gpu[:bucket])
            assert torch.equal(pages, bt.block_table.gpu)
            stops = (widths + 1).cumsum().tolist()
            assert p.ends.tolist() == stops
            expected = verify.pack_verify_groups(stops, bucket)
            expected[2] = 64 + n
            assert groups[:len(expected)].tolist() == expected
            replay(p, selected, id_stride=16 if step % 2 else 1)
            p.download(n)
            baseline = reference(selected, meta, n)
            assert p.unpack(drafts, 151936) == baseline
            assert p.result.tolist() == [[len(row) - 1, row[-1]] for row in baseline]
            starts += np.array(list(map(len, baseline)), dtype=np.int32)
            last = [row[-1] for row in baseline]


def make_loop():
    prep, r, bt = fake_runner(3, True)
    b = r.input_batch
    b.sampling_metadata = NS(all_greedy=True, no_penalties=True, max_num_logprobs=None)
    b.vocab_size = 151936
    b.req_id_to_index = {req: i for i, req in enumerate(b.req_ids)}
    b.num_tokens = b.num_computed_tokens_cpu + 1
    b.num_tokens_no_spec = b.num_tokens.copy()
    b.is_token_ids = np.zeros_like(b.token_ids_cpu, dtype=bool)
    params = NS(min_tokens=0, logit_bias=None, bad_words=None, allowed_token_ids=None, structured_outputs=None,
                extra_args=None, thinking_token_budget=None, prompt_logprobs=None)
    r.requests = {req: NS(sampling_params=params, num_tokens=1024, output_token_ids=[]) for req in b.req_ids}
    r.vllm_config.model_config = NS(logits_processors=[])
    r.vllm_config.speculative_config = NS(num_speculative_tokens=63)
    r.max_model_len = 8192
    r._prepare_inputs = prep
    events = []
    r.execute_model = lambda *a: events.append("ordinary")
    r.sample_tokens = lambda *a: "original"
    r.take_draft_token_ids = lambda: "original drafts"
    r._update_states = lambda s: events.append("states")
    r.drafter = NS(propose=lambda outputs: [row[-1:] for row in outputs])
    p = packet(r, bt)
    p.ready = NS(record=lambda: events.append("D2H"), synchronize=lambda: events.append("join"))
    replay, _ = commits()

    def run():
        events.append("graph")
        replay(p, [10, 151645, 9, 22, 19, 0])

    graphs = NS(buckets=BUCKETS, head_max=512, single_row=True,
                graphs={(8, 64, True, True): (NS(replay=run), p.graph_views(8), None, True, None)})
    loop = fast.FastSpecStep(r, graphs, p, verify.is_plain_greedy, NS, NS)
    cached = NS(req_ids=b.req_ids[::-1], num_computed_tokens=[1023] * 3, resumed_req_ids=set(),
                new_block_ids=[None, ([], ), None])
    s = NS(total_num_scheduled_tokens=6, scheduled_spec_decode_tokens={"0": [10, 151645], "2": [29]},
           num_scheduled_tokens={"0": 3, "1": 1, "2":
                                 2}, scheduled_new_reqs=[], finished_req_ids=set(), scheduled_cached_reqs=cached)
    loop.remember()
    return loop, s, events


def test_submission_order_eos_and_real_cpu_history():
    loop, s, events = make_loop()
    assert loop.execute_model(s) is None
    assert events == ["graph", "D2H", "states"]
    with pytest.raises(RuntimeError):
        loop.execute_model(s)
    output = loop.sample_tokens(None)
    assert events[-1] == "join"
    # Preserve tokens through the first mismatch, including an EOS in the
    # accepted prefix. Only Scheduler can honor ignore_eos and stop criteria.
    assert output.sampled_token_ids == [[10, 151645, 9], [22], [19]]
    b = loop.runner.input_batch
    for i, row in enumerate(output.sampled_token_ids):
        assert loop.runner.requests[str(i)].output_token_ids == row
        assert b.token_ids_cpu[i, 1024:1024 + len(row)].tolist() == row
        assert b.is_token_ids[i, 1024:1024 + len(row)].all()
        assert b.num_tokens_no_spec[i] == b.num_tokens[i] == 1024 + len(row)
    assert loop.take_draft_token_ids().draft_token_ids == [[9], [22], [19]]
    assert loop.take_draft_token_ids() == "original drafts"
    s.finished_req_ids = {"0"}
    loop.execute_model(s)
    assert events[-1] == "ordinary" and loop.snapshot is None


@pytest.mark.parametrize("cause", [
    "arrival", "finish", "preempt", "resume", "order", "reuse_id", "page", "remap", "rollback", "prefill", "grammar",
    "sample", "budget", "cold", "head", "unsupported", "prompt_logprobs"
])
def test_invalidation_before_submission(cause):
    loop, s, events = make_loop()
    r = loop.runner
    b, cached = r.input_batch, s.scheduled_cached_reqs
    if cause == "arrival":
        s.scheduled_new_reqs.append("3")
    elif cause == "finish":
        s.finished_req_ids.add("0")
    elif cause == "preempt":
        s.preempted_req_ids = {"1"}
    elif cause == "resume":
        cached.resumed_req_ids.add("2")
    elif cause == "order":
        b.req_ids.reverse()
    elif cause == "reuse_id":
        r.requests["1"] = NS(**vars(r.requests["1"]))
    elif cause == "page":
        cached.new_block_ids[0] = ([555], )
    elif cause == "remap":
        b.block_table.block_tables[0].block_table.np[0, 1] = 777
    elif cause == "rollback":
        cached.num_computed_tokens[-1] -= 1
    elif cause == "prefill":
        b.num_prompt_tokens[2] = 1100
    elif cause == "grammar":
        s.has_structured_output_requests = True
    elif cause == "sample":
        b.sampling_metadata.all_greedy = False
    elif cause == "budget":
        r.max_model_len = 1050
    elif cause == "cold":
        loop.graphs.graphs.clear()
    elif cause == "head":
        loop.graphs.head_max = 4
    elif cause == "unsupported":
        r.use_async_scheduling = True
    elif cause == "prompt_logprobs":
        r.requests["0"].sampling_params.prompt_logprobs = 1
    loop.execute_model(s)
    assert events == ["ordinary"] and loop.snapshot is None
    assert loop.sample_tokens(None) == "original" and not loop.packed.pages_live


def test_ordinary_commit_pitches_do_not_touch_pairs():
    replay, _ = commits()
    loop, _, _ = make_loop()
    p = loop.packed
    p.pairs.fill_(-1)
    for stride in (1, 8, 16, 32, 64):
        p.buffers[4][2:4] = torch.tensor([stride, 3], dtype=torch.int32)
        replay(p, [])
        assert torch.all(p.pairs == -1)


@pytest.mark.parametrize("mode", ["B", "Z", "C", "fast"])
def test_profiler_queued_batches_and_event_boundaries(mode):
    profiler = module("tests/perf/profile_sync_bubble.py")
    clock = [0]

    class Event:

        def __init__(self, enable_timing=False):
            self.time = None

        def record(self):
            self.time = clock[0]

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return (other.time - self.time) / 1000

    class Tensor:

        def __init__(self, device):
            self.device = NS(type=device)

        def numel(self):
            return 2

        def element_size(self):
            return 4

        def copy_(self, src, **kw):
            clock[0] += 10
            return self

        def to(self, *a):
            return self

        cpu = item = tolist = to

    class Output:

        def get_output(self):
            Event().synchronize()

    class Forward:

        def __init__(self):
            self.graphs = {1: (NS(replay=self.graph), )}

        def graph(self):
            clock[0] += 35000

        def __call__(self):
            self.graphs[1][0].replay()

    def schedule():
        return NS(total_num_scheduled_tokens=1, num_scheduled_tokens={"r": 1}, scheduled_spec_decode_tokens={},
                  scheduled_new_reqs=[], finished_req_ids=set())

    cpu, device = Tensor("cpu"), Tensor("npu")
    scheduler = NS(schedule=schedule, update_from_output=lambda *a: None, update_draft_token_ids=lambda *a: None)
    r = NS(_model_forward=Forward(), _sample=lambda: None, _bookkeeping_sync=lambda: None,
           _prepare_inputs=lambda: device.copy_(cpu, non_blocking=True), _update_states=lambda: None)
    if mode != "B":
        r.drafter = NS(propose=lambda: None, small_draft=None)

    def execute_model(output):
        clock[0] += 3000
        r._prepare_inputs()
        if mode == "fast":
            r._model_forward.graphs[1][0].replay()
            cpu.copy_(device, non_blocking=True)
        else:
            r._model_forward()
        r._update_states()

    def sample_tokens(grammar):
        if mode == "fast":
            Event().synchronize()
        else:
            r._sample()
            cpu.copy_(device, non_blocking=mode == "B")
            r._bookkeeping_sync()
        if mode != "B":
            r.drafter.propose()
        else:
            return Output()

    r.execute_model, r.sample_tokens = execute_model, sample_tokens
    fake = NS(Tensor=Tensor, npu=NS(Event=Event, current_stream=lambda: 1, synchronize=lambda: None))
    delayed = []
    warmup = schedule()
    queued = [(None, warmup, None)] if mode == "B" else []
    with profiler.Timeline(fake, scheduler, r, 1, queued) as trace:
        trace.install()
        if mode == "B":
            scheduler.update_from_output(warmup, None)
            assert not trace.steps and not trace.warmup_outputs
            with pytest.raises(KeyError):
                scheduler.update_from_output(warmup, None)
        for _ in range(4):
            s = scheduler.schedule()
            r.execute_model(s)
            out = r.sample_tokens(None)
            if mode == "B":
                delayed.append((s, out))
                if len(delayed) == 1:
                    continue
                s, out = delayed.pop(0)
                out.get_output()
            scheduler.update_from_output(s, out)
        for s, out in delayed:
            out.get_output()
            scheduler.update_from_output(s, out)
    assert not trace.pending and not trace.async_steps
    assert r.execute_model is execute_model and r.sample_tokens is sample_tokens
    rows = trace.results(1)
    assert len(rows) == 2
    for row in rows:
        assert row["H2D"] == 10 and row["NPU_exec"] == 35000
        assert row["H2D_calls"] == row["D2H_calls"] == 1
        assert row["D2H_bytes"] == 8 and row["fast"] == (mode == "fast")
        assert row["exposed_host_bubble_ms"] == pytest.approx(3 if mode in ("fast", "B") else 3.01)
        assert row["CPU_sched_update"] > 0
        if mode == "B":
            assert row["CPU_async_output"] > 0


def test_packed_graph_fallback_restages_descriptors_and_padding(monkeypatch):
    """Run the real graph selector on a cold hit and after a direct packet."""
    from contextlib import nullcontext
    from copy import copy
    from functools import partial
    import logging
    import sys

    monkeypatch.setenv("PYASC_FLASH_VERIFY", "baseline")
    loop, _, _ = make_loop()
    r, p = loop.runner, loop.packed
    r.vllm_config.additional_config.update(pyasc_in_graph_commit=True)
    r._model_forward = None
    model = NS(model=NS(forward=lambda ids, *a: ids[:, None]),
               lm_head=NS(quant_method=NS(apply=lambda head, hidden: hidden)), _pyasc_verified_selected=None)
    r.get_model = lambda: model
    r.logits_indices = torch.arange(6)
    bt = r.input_batch.block_table.block_tables[0]
    bt.block_table.gpu.copy_(bt.block_table.cpu)
    meta = NS(slot_mapping=bt.slot_mapping.gpu, block_tables=bt.block_table.gpu, actual_seq_lengths_q=[3, 4, 6],
              num_prefills=0)
    ctx = NS(attn_metadata={"layer": meta})
    recorded = []
    monkeypatch.setattr(
        torch, "npu",
        NS(graph=lambda *a, **kw: nullcontext(), graph_pool_handle=object,
           NPUGraph=lambda: NS(replay=lambda: recorded.append("replay"))), raising=False)
    monkeypatch.setitem(
        sys.modules, "kernels.verified_sampling",
        NS(commit_greedy_pairs=lambda ids, tokens, ends, header, result: recorded.append(
            (tokens.data_ptr(), ends.data_ptr(), result.data_ptr()))))
    api = load(helpers.VERIFY, "VerificationGraphs", "_stage_groups", "_fill_verify_groups", "_commit_stride",
               "is_plain_greedy", VERIFY_BUCKETS=VERIFY_BUCKETS, verify_mode=verify_mode, VERIFY_CLEAN=VERIFY_CLEAN,
               verify_scope=verify_scope, p6=p6, prepare_verify_workspace=prepare_verify_workspace,
               get_forward_context=lambda: ctx, override_forward_context=lambda c: nullcontext(),
               nullcontext=nullcontext, torch_npu_launch_batch=lambda **kw: nullcontext(),
               torch_npu_graph_capture=nullcontext, partial=partial, logging=logging, copy=copy,
               replace=lambda ctx, **kw: NS(**kw), greedy=lambda logits, **kw: logits[:, 0],
               commit_greedy_active=lambda ids, *a: torch.zeros(len(ids) * 64, dtype=torch.int32))
    graphs = api.VerificationGraphs(r)
    graphs.packed, graphs.group_layouts = p, None
    ids, pos = torch.arange(6, dtype=torch.int32), torch.arange(6, dtype=torch.int64) + 127
    graphs.replay(6, ids, pos)
    assert recorded == [(p.buffers[0].data_ptr(), p.ends.data_ptr(), p.pairs.data_ptr())] * 2
    assert graphs.spec is not None
    p.pack(8, np.full(3, 200), [1, 2, 3], [[2, 3], [4], [6, 7]])
    p.upload(3)
    assert p.buffers[4][2:4].tolist() == [67, 0]
    graphs.replay(6, ids + 20, pos)
    assert recorded[-1] == "replay"
    assert p.buffers[4][2:4].tolist() == [1, 0]
    assert p.buffers[0][:8].tolist() == [20, 21, 22, 23, 24, 25, 0, 0]
    assert p.buffers[1][6:8].tolist() == [0, 0]
    assert p.buffers[2][6:8].tolist() == [-1, -1]
