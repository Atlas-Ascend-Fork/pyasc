# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU contracts for Draft Rocket. No vLLM, PyAsc or accelerator imports."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import logging
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "adapters/vllm_plugin/"
DRAFT = PLUGIN + "causal_draft.py"
VERIFY = PLUGIN + "verification_graph.py"
RAW = "kernels/gemm/raw_decode.py"


def load(path, *names, **symbols):
    """Exercise actual function bodies, replacing only unavailable imports/decorators."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(tree.body) == len(names)
    for node in tree.body:
        node.decorator_list = []
    scope = dict(torch=torch, np=np, SimpleNamespace=NS)
    scope.update(symbols)
    exec(compile(tree, path, "exec"), scope)
    return NS(**{name: scope[name] for name in names})


def test_events_and_mixed_pipe_ownership():
    events = mixed = 0
    for path in (ROOT / "kernels").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and call.args and getattr(call.args[0], "attr", "") == "M_MTE1":
                events += 1
                assert ast.unparse(call.args[1]) in {"3", "4", "5", "3 + slot", "3 + bank", "3 + half",
                                                     "4 - half"}, (path, call.lineno)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

        def check(node, aiv=False):
            if isinstance(node, ast.If) and ast.unparse(node.test) == "asc.ascend_is_aiv()":
                for child in node.body:
                    check(child, True)
                for child in node.orelse:
                    check(child, aiv)
                return
            if isinstance(node, ast.Call):
                if ast.unparse(node.func) == "asc.TPipe":
                    assert aiv, (path, node.lineno)
                if isinstance(node.func, ast.Name) and node.func.id in functions:
                    check(functions[node.func.id], aiv)
            for child in ast.iter_child_nodes(node):
                check(child, aiv)

        for fn in functions.values():
            if any("MIX_AIC" in ast.unparse(dec) for dec in fn.decorator_list):
                mixed += 1
                check(fn)
    assert mixed >= 6 and events >= 20


@pytest.mark.parametrize("m", [1, 5, 8, 32])
@pytest.mark.parametrize("n,k,width", [(1024, 2048, 64), (1024, 3072, 64), (6144, 1024, 128)])
def test_draft_tiles_and_ordered_k_panels(m, n, k, width):
    """Emulate DMA, L0 operands and every MMAD interval using unique element addresses."""
    project = load(DRAFT, "draft_projection", direct=lambda *a, **kw: (a, kw)).draft_projection
    x, w = torch.empty((m, k), device="meta"), torch.empty((n, k), device="meta")
    baseline, _ = project(x, w)
    args, kw = project(x, w, rocket=True)
    assert baseline[2:] == (n, 256, 64, True, 256)
    assert args[2:] == (n, width, 16384 // width, True, 256)
    assert kw == {"mma_k": 64}  # No Split-K or partial sums.
    assert n // width == (16 if n == 1024 else 48)
    calls = []
    launch = NS(npu=NS(current_stream=lambda: NS(npu_stream=0)))
    direct = load(RAW, "direct", torch=launch, ctypes=NS(c_void_p=int),
                  direct_kernel={(n // width, 0): lambda *a: calls.append(a)}).direct
    direct(*args, **kw)
    tm = calls[0][6]
    assert tm == (16 if m <= 16 and width >= 128 else 32)
    step = args[4]
    assert 2 * width * step * 2 <= 65536 and 2 * tm * step * 2 <= 65536
    a = np.arange(m * k, dtype=np.int32).reshape(m, k)
    weight = np.arange(n * k, dtype=np.int32).reshape(n, k)
    packed = weight.reshape(-1, 256, k // 16, 16).transpose(0, 2, 1, 3).flatten()

    class GM:

        def set_global_buffer(self, data):
            self.data = data

        def __getitem__(self, key):
            return self.data[key]

    def copy(dst, src, params=None, *, count=None):
        if count is not None:
            dst[:count] = src[:count]
        elif len(params) == 8:
            _, rows, cols, _, stride, pitch, _, _ = params
            for j in range(rows):
                dst[:cols * pitch].reshape(-1, pitch, 16)[:, j] = src[j * stride:][:cols].reshape(-1, 16)
        else:
            blocks, size, gap, _ = params
            for j in range(blocks):
                dst[j * size * 16:][:size * 16] = src[j * (size + gap) * 16:][:size * 16]

    def load_data(dst, src, params):
        _, count, stride, *_ = params
        dst[:count * 256] = src.reshape(-1, 256)[::stride][:count].ravel()

    def mm(cp, left, right, params):
        nonlocal offset
        assert params.cmatrix_init_val == (offset == 0)
        assert (params.m, params.n, params.k) == (tm, width, 64)
        av = left[:tm * 64].reshape(tm // 16, 4, 16, 16).transpose(0, 2, 1, 3).reshape(tm, 64)
        bv = right[:width * 64].reshape(4, width, 16).transpose(1, 0, 2).reshape(width, 64)
        assert np.array_equal(av[:m], a[:, offset:offset + 64])
        assert np.array_equal(bv, weight[tile * width:][:width, offset:offset + 64])
        offset += 64

    flags = set()
    asc = NS(get_block_idx=lambda: tile, GlobalTensor=GM, range=range, static_range=range,
             TPosition=NS(A1=1, B1=2, A2=3, B2=4, CO1=5), bfloat16=int, float32=float,
             LocalTensor=lambda dtype, kind, start, num: np.empty(num, dtype=np.int32), data_copy=copy,
             load_data=load_data, Nd2NzParams=lambda *a: a, DataCopyParams=lambda *a: a,
             HardEvent=NS(MTE1_MTE2=0, MTE2_MTE1=1, M_MTE1=2, MTE1_M=3,
                          M_FIX=4), set_flag=lambda *args: flags.add(args), wait_flag=lambda *args: flags.remove(args),
             MmadParams=NS, mmad=mm, LoadData2DParams=lambda *a: a, FixpipeParamsV220=NS, QuantModes=NS(F322BF16=0),
             FixpipeConfig=NS(cfg_row_major=lambda: 0), fixpipe=lambda dst, *args: writes.append(dst.data),
             pipe_barrier=lambda *args: None, PipeID=NS(PIPE_ALL=0))
    kernel = load(RAW, "direct_kernel", asc=asc).direct_kernel
    writes = []
    for tile in range(n // width):
        offset = 0
        kernel(a.ravel(), packed, 0, m, n, k, tm, width, step, 256, 64)
        assert offset == k and not flags
    assert writes == list(range(0, n, width))


def test_head_qkv_and_prefill_keep_layout():
    project = load(DRAFT, "draft_projection", direct=lambda *a, **kw: a[2:], tiled_projection=lambda x, w, panel:
                   ("prefill", panel)).draft_projection
    for n, panel in ((151936, 128), (4096, 256)):
        for m in (1, 5, 8, 32):
            assert project(torch.empty(m, 1024), torch.empty(n, 1024, device="meta"), panel,
                           rocket=True) == (n, panel, 16384 // panel, True, panel)
    assert project(range(1024), None, rocket=True) == ("prefill", 256)
    with pytest.raises(ValueError, match="MMAD"):
        load(RAW, "direct").direct(torch.empty(8, 1024), None, 1024, 64, 256, True, 256, mma_k=48)


def test_block_captured_once_without_host_roundtrip():
    cls = ast.parse((ROOT / DRAFT).read_text(encoding="utf8"))
    methods = {f.name: f for f in ast.walk(cls) if isinstance(f, ast.FunctionDef)}
    captures = [
        node for node in ast.walk(methods["_init_runtime"])
        if isinstance(node, ast.With) and "torch.npu.graph(self.graph," in ast.unparse(node)
    ]
    assert len(captures) == 1 and "self._block()" in ast.unparse(captures[0])
    for method in ("_forward", "_block"):
        calls = {
            node.func.attr
            for node in ast.walk(methods[method])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert not calls.intersection({"tolist", "cpu", "item", "synchronize", "replay", "numpy"})


def fake_draft(rocket):
    """Causal integer oracle. Prefix sums make each ID depend on all preceding KV."""
    cpu = NS(inference_mode=torch.inference_mode, long=torch.long, int32=torch.int32,
             zeros=lambda n, dtype, device: torch.zeros(n, dtype=dtype),
             empty=lambda n, dtype, pin_memory: torch.empty(n, dtype=dtype),
             tensor=lambda data, **kw: torch.tensor(data), cat=torch.cat)
    api = load(DRAFT, "QwenCausalDraft", "_DraftInputs", "_draft_groups", torch=cpu,
               torch_npu_launch_batch=lambda **kw: nullcontext())
    m = object.__new__(api.QwenCausalDraft)
    m.rocket = rocket
    m.width, m.chunk_width, m.prefill_len = 8, 32, 1024
    m._inputs, m._chunks = api._DraftInputs(8, 6), api._DraftInputs(32, 65)
    m.tokens, m.start, m.offsets = m._inputs.tokens, m._inputs.start, torch.arange(8)
    m._refine_groups = api._draft_groups(5, True)
    m.prefill_tokens = torch.zeros(1024, dtype=torch.long)
    m.prefill_positions = torch.arange(1024)
    m._host_prefill = torch.zeros_like(m.prefill_tokens)
    m._host_prefill_np = m._host_prefill.numpy()
    m._host_result = torch.empty(14, dtype=torch.long)
    m._history, m._equal = np.empty(2048, dtype=np.int64), np.empty(2048, dtype=bool)
    m.cached_ids, m.previous_draft, m.previous_start, m.request = [], [], 0, None
    m.kv = torch.full((2048, ), -1, dtype=torch.long)
    m.calls = []

    def forward(tokens, positions, *, groups=None, logit_rows=None, project_logits=True, **kwargs):
        m.kv[positions] = tokens.reshape(-1)
        if not project_logits:
            return
        ids = m.kv.cumsum(0)[positions] % 151936
        if logit_rows is not None:
            ids = ids[logit_rows]
        m.calls.append((len(positions), len(ids)))
        if len(positions) == 5:
            assert groups[0].tolist() == [[0, 0, 2, 0], [0, 2, 3, 0]]
        return ids[None]

    def replay():
        m.output, m.used_tokens, m.packed_result = m._block()

    def restore(ring):
        forward(ring.tokens, ring.start + torch.arange(ring.tokens.numel()), project_logits=False)

    m._forward = forward
    m.graph = NS(replay=replay)
    m.update_graph = NS(replay=lambda: restore(m._inputs))
    m.chunk_graph = NS(replay=lambda: restore(m._chunks))
    m.prefill_graph = NS(replay=lambda: forward(m.prefill_tokens, m.prefill_positions, project_logits=False))
    return m


def test_device_feedback_and_proposal_cache_match_through_rollback():
    base, rocket = fake_draft(False), fake_draft(True)
    history = np.random.default_rng(17).integers(0, 151936, 2048, dtype=np.int32)
    request = object()
    for length in (133, 1029, 1031, 1032, 1039, 1080, 1081, 1019, 2042, 3):
        if length in (1029, 3):
            request = object()
        if length == 1081:
            history[17] ^= 1  # In-place edit in a reused runner buffer.
        a, b = (model.propose(history[:length], request, [7, 12]) for model in (base, rocket))
        assert a == b and len(b) == 6
        assert base.calls[-2:] == [(8, 8), (8, 8)] and rocket.calls[-2:] == [(8, 5), (5, 5)]
        assert torch.equal(base.packed_result, rocket.packed_result)
        assert torch.equal(base.kv, rocket.kv)
        assert base.cached_ids == rocket.cached_ids.tolist()
        history[length:length + 6] = b
    for length in (2, 2043):
        assert rocket.propose(history[:length], request, [99]) == [99]


def fake_runner(n, fast):
    states = NS(DecodeOnly=0, SpecDecoding=1, PrefillNoCache=2, ChunkedPrefill=3)
    builder = load("tests/test_fast_inputs.py", "_FakeCpuGpuBuffer", "_make_runner", AscendAttentionState=states)
    runner, bt = builder._make_runner(max_reqs=n, max_tokens=4096, max_blocks=64, max_model_len=8192)
    runner.vllm_config = NS(additional_config={"pyasc_fast_verify_inputs": fast})
    prep_cls = load(PLUGIN + "fast_inputs.py", "FastSyncInputPrep", _lmhead_tp_enabled=lambda: False,
                    SpecDecodeMetadata=NS, AscendAttentionState=states,
                    VerificationGraphs=NS(buckets=(1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 512)))
    prep = prep_cls.FastSyncInputPrep(runner)
    prep.capture_spec_buffer()
    batch = runner.input_batch
    batch.num_reqs = n
    batch.req_ids = list(map(str, range(n)))
    batch.num_computed_tokens_cpu[:] = 4095 if n == 8 else 1023
    batch.num_prompt_tokens[:] = 128
    runner.requests = {req: NS(num_tokens=700) for req in batch.req_ids}
    bt.block_table.np[:] = np.arange(n * 64).reshape(n, 64)
    return prep, runner, bt


@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("fast", [False, True])
def test_z_c_metadata_against_row_oracle(n, fast):
    prep, runner, bt = fake_runner(n, fast)
    batch = runner.input_batch
    rng = np.random.default_rng(n)
    identity_ptr = None
    for step in range(30):
        rng.shuffle(batch.req_ids)
        batch.req_id_to_index = {req: i for i, req in enumerate(batch.req_ids)}
        widths = rng.integers(0, 10, n, dtype=np.int32)
        if step % 4 == 0:
            widths.fill(0)
        if step == 1:
            widths[0] = 63
        counts = widths + 1
        if step % 5 == 4:
            counts[-1] += 17  # Mixed prefill. Only the last draft+1 rows are sampled.
        drafts = {req: [9] * int(w) for w, req in zip(widths, batch.req_ids) if w}
        scheduler = NS(total_num_scheduled_tokens=int(counts.sum()), scheduled_spec_decode_tokens=drafts,
                       num_scheduled_tokens=dict(zip(batch.req_ids, counts)))
        logits, meta, total = prep(scheduler, counts)
        expected_ids, slots, chosen, targets, bonuses, candidates = [], [], [], [], [], []
        for i, (width, count) in enumerate(zip(widths, counts)):
            begin = batch.num_computed_tokens_cpu[i]
            for pos in range(begin, begin + count):
                slots.append(bt.block_table.np[i, pos // 128] * 128 + pos % 128)
                expected_ids.append(batch.token_ids_cpu[i, pos])
            targets.extend(range(len(chosen), len(chosen) + width))
            chosen.extend(range(len(expected_ids) - width - 1, len(expected_ids)))
            bonuses.append(len(chosen) - 1)
            if width:
                candidates.extend(expected_ids[-width:])
        assert runner.input_ids.gpu[:total].tolist() == expected_ids
        assert bt.slot_mapping.gpu[:total].tolist() == slots
        assert logits.tolist() == chosen
        dense = total == len(chosen)
        assert runner._pyasc_commit_meta is (meta if dense else None)
        if not drafts:
            assert meta is None
            if fast and dense:
                if identity_ptr is None:
                    identity_ptr = logits.data_ptr()
                assert logits.data_ptr() == identity_ptr != prep.spec_gpu.data_ptr()
        else:
            assert meta.num_draft_tokens == widths.tolist()
            assert meta.draft_token_ids.tolist() == candidates
            assert meta.target_logits_indices.tolist() == targets
            assert meta.bonus_logits_indices.tolist() == bonuses
            assert meta.cu_num_draft_tokens.tolist() == widths.cumsum().tolist()
            assert meta.cu_num_sampled_tokens.tolist() == (widths + 1).cumsum().tolist()
            assert meta.cu_num_draft_tokens.data_ptr() == prep.spec_gpu.data_ptr()
    runner.use_async_scheduling = True
    assert prep(scheduler, counts) == ("fallback", None, 0)
    assert runner._pyasc_commit_meta is None


def test_descriptor_cache_uploads_only_when_layout_changes():
    api = load(VERIFY, "pack_verify_groups", "_fill_verify_groups", "_stage_groups")
    cache, copies = {}, []
    bucket = 64
    host = torch.empty(4 + bucket * 4, dtype=torch.int32)

    class Sink:

        def __getitem__(self, key):
            return self

        def copy_(self, payload, non_blocking):
            assert non_blocking
            copies.append(payload.tolist())

    buffers = (None, ) * 4 + (Sink(), host, host.numpy())
    for key, stops, pitch, changes in [(0, [], 0, True), (0, [1], 0, True), (0, [1], 0, False), (0, [3, 18], 16, True),
                                       (0, [3, 18], 16, False), (0, [3, 18], 0, True), (0, [4, 18], 0, True),
                                       (1, [4, 18], 0, True), (0, [4, 18], 0, False)]:
        count = len(copies)
        api._stage_groups(buffers, stops, bucket, pitch, cache, key)
        assert len(copies) == count + int(changes)
        if changes:
            expected = api.pack_verify_groups(stops, bucket)
            if pitch:
                expected[2:4] = [pitch, len(stops)]
            assert copies[-1] == expected
        stops.clear()  # The scheduler is free to mutate its original list.


def test_mixed_prompt_request_tables_cover_every_live_group():
    from dataclasses import make_dataclass, replace
    from copy import copy
    from adapters.vllm_plugin import MIXED_DECODE_LIMIT, VERIFY_BUCKETS
    from models.qwen3_8b.decode_step import prepare_decode_workspace

    groups = load(VERIFY, "_fill_verify_groups")
    Context = make_dataclass("Context", ["attn_metadata", "skip_compiled"])
    cpu = NS(
        npu=NS(is_current_stream_capturing=lambda: False, NPUGraph=lambda: object(), graph_pool_handle=object,
               graph=lambda *a, **kw: nullcontext()), empty=torch.empty, int32=torch.int32)
    api = load(PLUGIN + "prefill_graph.py", "PrefillGraphs", torch=cpu, copy=copy, replace=replace,
               get_forward_context=lambda: ctx, override_forward_context=lambda _: nullcontext(),
               _fill_verify_groups=groups._fill_verify_groups, logging=logging, VERIFY_BUCKETS=VERIFY_BUCKETS,
               MIXED_DECODE_LIMIT=MIXED_DECODE_LIMIT, prepare_decode_workspace=prepare_decode_workspace)
    for widths in ([1], [1, 1], [7, 3], [17, 1, 22]):
        d, requests, p = sum(widths), len(widths), 64
        rows = torch.arange(d + p)
        pages = torch.arange(requests + 1)[:, None] + 40
        stops = np.cumsum([*widths, p]).tolist()
        meta = NS(num_prefills=1, num_decodes=requests, num_decode_tokens=d, max_query_len=p, num_actual_tokens=d + p,
                  actual_seq_lengths_q=stops, seq_lens_list=[800] * requests + [p], block_tables=pages,
                  slot_mapping=rows)
        ctx = Context({"layer": meta}, False)
        graphs = api.PrefillGraphs(speculative=True, fast_verify=True)
        model = NS(forward=lambda ids, *args: ids[:, None])
        result = graphs.run(model, rows, rows)
        assert torch.equal(rows, result.flatten())
        _, buffers, _ = next(iter(graphs.entries.values()))
        tables, desc = buffers[3:5]
        assert tables[-1].item() == pages[-1].item()
        actual = []
        for owner, start, count, _ in desc[4:].view(-1, 4)[:int(desc[0])].tolist():
            if start < d:
                actual.extend([tables[owner].item()] * count)
        assert actual == [40 + i for i, w in enumerate(widths) for _ in range(w)]


def test_benchmark_alternates_device_event_pairs_and_rejects_bit_drift():
    from statistics import median

    trace, records = [], []

    class Event:

        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.start = len(trace)

        def synchronize(self):
            self.done = True

        def elapsed_time(self, end):
            assert end.done
            return sum(trace[self.start:end.start])

    api = load(
        "tests/perf/bench_p7_draft_rocket.py", "compare", "event_ms", "exact", median=median,
        record=lambda case, **kw: records.append(kw), torch=NS(npu=NS(Event=Event,
                                                                      synchronize=lambda: None), equal=torch.equal,
                                                               bfloat16=torch.bfloat16, int16=torch.int16))
    pair = [(NS(replay=lambda n=n: trace.append(n)), torch.tensor([0.0], dtype=torch.bfloat16)) for n in (3, 2)]
    api.compare("forward", pair, NS(warmup=0, iters=2, groups=2))
    assert trace == [3, 2, 3, 3, 2, 2, 2, 2, 3, 3]
    assert records[0]["saved_ms"] == 1
    with pytest.raises(AssertionError):
        api.exact("signed zero", pair[0][1], -pair[1][1])


@pytest.mark.parametrize("rows", [5, 8])
@pytest.mark.parametrize("start", [123, 1017, 1020, 1024])
def test_flash_split_preserves_pv_k_and_boundary_reduction(rows, start):
    """Run both MIX schedules, recording actual QK/PV extents and softmax choices."""
    from collections import Counter

    class Scalar(int):

        def cast(self, dtype):
            return self

    class Tensor:

        def set_global_buffer(self, data):
            self.data = data

        def get_value(self, index):
            return Scalar(self.data[index])

        def __getitem__(self, key):
            return self

    def noop(*args, **kw):
        pass

    asc = NS(GlobalTensor=Tensor, LocalTensor=lambda *a: Tensor(), range=range, static_range=range,
             TPosition=NS(A1=0, A2=1, B1=2, B2=3, CO1=4,
                          VECCALC=5), bfloat16=int, float32=float, int32=int, TPipe=lambda: NS(init_buffer=noop),
             TBuf=lambda kind: NS(get=lambda dtype: Tensor()), get_block_idx=lambda: 2 * core, get_task_ratio=lambda: 2,
             get_sub_block_idx=lambda: sub, array=lambda dtype, n, fill_value: [fill_value] * n,
             PipeID=NS(PIPE_FIX=1, PIPE_S=2, PIPE_MTE3=3, PIPE_V=4), HardEvent=NS(MTE2_V=0, V_MTE3=1, MTE3_V=2,
                                                                                  V_MTE2=3), RoundMode=NS(CAST_RINT=0),
             cross_core_wait_flag=noop, cross_core_set_flag=noop, pipe_barrier=noop, duplicate=noop, data_copy=noop,
             div=noop, cast=noop, BinaryRepeatParams=noop)
    qk, pv, boundary, full = [], [], [], []
    api = load("kernels/attention/flash_verify.py", "_visible_end", "_aic_run", "_aiv_run", asc=asc, MAX_POSITIONS=16,
               PIPE_SLOTS=2, CUBE_CORES=20, PV_DONE_BASE=5, PV_READY_BASE=4, QK_READY_BASE=0, PROB_READY_BASE=1,
               _load_q_to_l0a=noop, _store_heads=noop, fence=noop, _qk_tile=lambda *a: qk.append(a[10:14]),
               _pv_tile=lambda *a: pv.append(a[12:16]), _accum_partial=noop,
               _online_boundary_row=lambda *a: boundary.append(a[-4]), _online_full_chunk=lambda *a: full.append(a[9]))
    groups = load(DRAFT, "_draft_groups", torch=NS(tensor=lambda x, **kw: np.array(x), int32=int))
    desc, meta = groups._draft_groups(rows, True)
    end = start + 8
    pos = list(range(end - rows, end))
    for core in range(20):
        api._aic_run(0, 0, 0, 0, pos, pos, desc.ravel(), meta, 0, 0, 0, rows, 16, 8, True, True, 2, 8)
        for sub in (0, 1):
            api._aiv_run(pos, pos, desc.ravel(), meta, 0, 0, 0, 0, rows, 8, True, True, 2, 8)
    expected = []
    masked = []
    dense = 0
    pages = (end + 127) // 128
    for first in range(0, pages, 8):
        stop = min(first + 8, pages)
        for count in desc[:, 2]:
            expected.extend([(first, stop, end, count * 2)] * 8)
        if stop * 128 <= start + 1:
            dense += rows * 16
        else:
            masked.extend([p + 1 - first * 128 for p in pos] * 16)
    assert Counter(qk) == Counter(pv) == Counter(expected)
    assert sum(full) == dense and Counter(boundary) == Counter(masked)


@pytest.mark.parametrize("fast,prefix", [(False, True), (False, False), (True, False)])
def test_split_k_vector_and_cube_jobs_agree(fast, prefix):
    """AIV owns its pipe through the whole loop. Cube must never construct one."""

    class GM:

        def set_global_buffer(self, value):
            pass

    def pipe():
        assert vector
        return NS(init_buffer=lambda *a: None)

    asc = NS(GlobalTensor=GM, range=range, TPipe=pipe, TBuf=lambda kind: 0, TPosition=NS(VECCALC=0),
             get_block_idx=lambda: core, get_task_ratio=lambda: 1, ascend_is_aic=lambda: not vector,
             ascend_is_aiv=lambda: vector)
    path = "kernels/attention/flash_splitk.py"
    name = "_split_fast" if fast else "_split_kernel"
    for splits in (2, 4):
        cube, vec = [], []
        api = load(path, name, asc=asc, CUBE_CORES=20, _visible_end=lambda a, b, row, s: (1025, 40960)[row],
                   _cube=lambda *a: cube.append((core, a[8] * 8 + a[9], *a[11:14])), _vector=lambda *a: vec.append(
                       (core, a[5], *a[7:10])), _vector_fast=lambda *a: vec.append((core, a[5] // splits, *a[6:9])))
        for core in range(20):
            for vector in (False, True):
                if fast:
                    api._split_fast(*([0] * 10), 2, 320, 8, splits, True)
                else:
                    api._split_kernel(*([0] * 11), 2, 320, 40, 8, splits, True, prefix)
        assert cube and cube == [span for span in vec if span[-2] < span[-1]]


@pytest.mark.parametrize("n", [1, 8, 32])
def test_dense_commit_matches_serial_through_rejections_and_bonus(n):
    """Consume the fast path's real packed indices with the DSL commit body."""
    prep, runner, _ = fake_runner(n, True)
    batch = runner.input_batch
    batch.req_id_to_index = {r: i for i, r in enumerate(batch.req_ids)}

    class Buffer:

        def set_global_buffer(self, data):
            self.data = data

        def get_value(self, i):
            return int(self.data[i])

        def set_value(self, i, token):
            self.data[i] = token

    def copy(dst, src, count):
        result[dst.data:dst.data + count] = src.data[:count]

    asc = NS(GlobalTensor=Buffer, range=range, TPipe=lambda: NS(init_buffer=lambda *a: None),
             TBuf=lambda kind: NS(get=lambda dtype: Buffer()), TPosition=NS(VECCALC=0), int32=int,
             HardEvent=NS(V_S=0, S_MTE3=1), set_flag=lambda *a: None, wait_flag=lambda *a: None,
             duplicate=lambda buf, val, count: buf.set_global_buffer([val] * count), data_copy=copy)
    commit = load("kernels/verified_sampling.py", "_commit_row", asc=asc)._commit_row
    for rejected in (0, 1, 3, 63):
        widths = [63 if i == 0 else i % 8 for i in range(n)]
        counts = np.array(widths, dtype=np.int32) + 1
        sched = NS(total_num_scheduled_tokens=int(counts.sum()),
                   scheduled_spec_decode_tokens={str(i): [0] * k
                                                 for i, k in enumerate(widths)
                                                 if k}, num_scheduled_tokens=dict(zip(batch.req_ids, counts)))
        _, meta, total = prep(sched, counts)
        selected = runner.input_ids.np[:total].copy() + 1
        # Synthetic serial target increments each ID, except for a forced
        # mismatch. Verification must stop at the correction or bonus.
        result = np.empty(n * 64, dtype=np.int32)
        begin = 0
        for row, width in enumerate(widths):
            accepted = min(width, rejected)
            if accepted < width:
                selected[begin + accepted] += 17
            commit(selected, meta.draft_token_ids, meta.cu_num_draft_tokens, meta.target_logits_indices,
                   meta.bonus_logits_indices, 0, row, 64, 64)
            expected = selected[begin:begin + accepted + 1].tolist()
            assert result[row * 64:][:64].tolist() == expected + [-1] * (63 - accepted)
            begin += width + 1
