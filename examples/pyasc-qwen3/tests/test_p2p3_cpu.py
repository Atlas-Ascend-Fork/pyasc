# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU contracts for device address calculations. No vLLM, CANN or NPU imports."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adapters.vllm_plugin.spec_policy import baseline_drafts
from adapters.vllm_plugin.suffix_index import SuffixIndex, continuation

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "adapters/vllm_plugin/"
SPLITK = "kernels/attention/flash_splitk.py"


def functions(path, *names, **symbols):
    """Run selected Python/DSL bodies without their device decorators or imports."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(tree.body) == len(names)
    for node in tree.body:
        node.decorator_list = []
    exec(compile(tree, path, "exec"), symbols)
    return SimpleNamespace(**{name: symbols[name] for name in names})


def test_manual_m_mte1_events_avoid_tpipe_reserved_ids():
    """Audit helpers too, including calls from mixed Cube/Vector kernels."""
    for path in (ROOT / "kernels").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not call.args or getattr(call.args[0], "attr", "") != "M_MTE1":
                continue
            # Only allow explicit safe constants and audited binary selectors (range checked in test_wave1_integration_cpu).
            assert (getattr(call.func, "attr", "") in ("set_flag", "wait_flag")
                    and ast.unparse(call.args[1]) in {"3", "4", "5", "3 + slot", "3 + bank", "3 + half", "4 - half"
                                                      }), (path, call.lineno, ast.unparse(call))


@pytest.mark.parametrize("mode", ["fast", "ordered"])
def test_split_dispatch_on_single_row_decode_and_verification(monkeypatch, mode):
    """Exercise the host routing with CPU tensors and record which mixed kernel would launch."""
    import sys

    calls = []

    def launch(*args, ordered):
        calls.append((len(args[0]), args[8], args[9], ordered))
        return args[6]

    monkeypatch.setitem(sys.modules, "kernels.attention.flash_splitk", SimpleNamespace(run_splitk=launch))
    api = functions("kernels/attention/flash_verify.py", "flash_decode", "flash_decode_splitk", torch=torch,
                    CUBE_CORES=20, DEFAULT_TILE_PAGES=8, SPLITK_MODE=mode, __package__="kernels.attention")
    q = torch.empty(1, 32, 128, dtype=torch.bfloat16)
    cache = torch.empty(2, 1, 8, 8, 128, 16, dtype=q.dtype)
    indices = torch.zeros(1, dtype=torch.int32)
    table = torch.zeros(1, 320, dtype=torch.int32)
    output = torch.empty_like(q)
    backend = functions(PLUGIN + "attention_backend.py", "PyAscAttentionBackend", AscendAttentionBackend=object,
                        DECODE_SPLITS=4, prepare_qkv=lambda *args: q,
                        flash_decode=api.flash_decode).PyAscAttentionBackend
    for attr in (None, "pyasc_flash_groups", "pyasc_decode_groups"):
        meta = SimpleNamespace(num_actual_tokens=1, num_decode_tokens=1, max_query_len=1, block_tables=table,
                               slot_mapping=indices)
        if attr:
            setattr(meta, attr, (None, None))
        backend.forward_packed(q, indices, None, None, None, cache, meta, output)
    assert calls == [(1, 4, True, mode == "ordered")] * 3
    api.flash_decode_splitk(q, *cache, table, indices, indices, scheduled=False, ordered=mode != "ordered")
    assert calls[-1] == (1, 2, False, mode != "ordered")


def test_draft_restore_keeps_every_pinned_transfer_live_until_readback():
    from contextlib import nullcontext

    cpu = SimpleNamespace(long=torch.long, inference_mode=torch.inference_mode,
                          zeros=lambda shape, dtype, device: torch.zeros(shape, dtype=dtype),
                          empty=lambda shape, dtype, pin_memory: torch.empty(shape, dtype=dtype))
    mod = functions(PLUGIN + "causal_draft.py", "_DraftInputs", "QwenCausalDraft", torch=cpu,
                    torch_npu_launch_batch=lambda **kwargs: nullcontext())
    draft = object.__new__(mod.QwenCausalDraft)
    draft.width, draft.chunk_width, draft.prefill_len = 8, 32, 1024
    draft._inputs, draft._chunks = mod._DraftInputs(8, 6), mod._DraftInputs(32, 65)
    draft.prefill_tokens = torch.empty(1024, dtype=torch.long)
    draft.prefill_positions = torch.arange(1024)
    draft._host_prefill = torch.empty_like(draft.prefill_tokens)
    draft._host_prefill_np = draft._host_prefill.numpy()
    history = list(range(2048))
    for start, common in [(7, 2), (31, 1), (133, 0), (1024, 0), (2039, 0), (2039, 1)]:
        draft._inputs.slot = draft._chunks.slot = 0
        writes = []

        def observe(ring):
            # Defer inspecting the host source, as a DMA engine could.
            writes.append((ring.host[ring.slot - 1], ring.device.clone()))

        draft.chunk_graph = SimpleNamespace(replay=lambda: observe(draft._chunks))
        draft.update_graph = SimpleNamespace(replay=lambda: observe(draft._inputs))
        draft.prefill_graph = SimpleNamespace(
            replay=lambda: writes.append((draft._host_prefill, draft.prefill_tokens.clone())))
        draft._forward = lambda tokens, positions, **kw: torch.testing.assert_close(tokens, positions)
        draft._restore_prefix(history, start, common)
        draft._inputs.stage(history[start:start + 8], start)
        observe(draft._inputs)
        for payload, snapshot in writes:
            assert torch.equal(payload, snapshot)
            if len(payload) == draft.prefill_len:
                assert payload.tolist() == history[:1024]
            else:
                begin = payload[-1].item()
                assert payload[:-1].tolist() == history[begin:begin + len(payload) - 1]


def test_sync_indices_follow_identity_not_batch_row():
    cls = functions(PLUGIN + "ngram.py", "AdaptiveNgramProposer", AscendNgramProposer=object,
                    vllm_version_is=lambda version: True, SuffixIndex=SuffixIndex,
                    baseline_drafts=baseline_drafts).AdaptiveNgramProposer
    proposer = object.__new__(cls)
    batch = SimpleNamespace(spec_decode_unsupported_reqs=set())
    runner = SimpleNamespace(input_batch=batch, use_async_scheduling=False, requests={"a": object(), "b": object()})
    vars(proposer).update(runner=runner, indexed=True, indices={}, k=6, min_n=1, max_n=4, wide_draft_max_reqs=4,
                          max_model_len=100)
    histories = {"a": [1, 2, 3, 1], "b": [6, 6, 6, 6]}
    for step, order in enumerate((["a", "b"], ["b", "a"], ["b"], ["a", "b"])):
        if step == 2:
            runner.requests["b"] = object()
            histories["b"] = [8, 1, 9, 1, 3, 1]
        batch.req_ids = order
        batch.token_ids_cpu = np.zeros((len(order), 100), dtype=np.int32)
        batch.num_tokens_no_spec = []
        expected = []
        for row, req in enumerate(order):
            history = histories[req]
            history.append(1)
            batch.token_ids_cpu[row, :len(history)] = history
            batch.num_tokens_no_spec.append(len(history))
            expected.append(continuation(np.array(history, dtype=np.int32), 1, 4, 6, True).tolist())
        assert proposer.propose([[1]] * len(order)) == expected
        assert set(proposer.indices) == set(order)


def test_pinned_descriptor_packing_including_row_owners():
    groups = functions(PLUGIN + "verification_graph.py", "pack_verify_groups", "_fill_verify_groups")
    rng = np.random.default_rng(4)
    host = np.empty(4 + 512 * 4, dtype=np.int32)
    for _ in range(250):
        stops = np.cumsum(rng.integers(1, 34, size=rng.integers(0, 15))).tolist()
        for owners in (True, False):
            expected = groups.pack_verify_groups(stops, 512, row_owners=owners)
            n = groups._fill_verify_groups(host, stops, 512, row_owners=owners)
            assert host[:n].tolist() == expected


def copy_blocks(dst, src, params=None, *, count=None):
    if count is not None:
        dst[:count] = src[:count]
        return
    blocks, width, src_gap, dst_gap = params
    per_block = 32 // src.itemsize
    for i in range(blocks):
        d = i * (width + dst_gap) * per_block
        s = i * (width + src_gap) * per_block
        dst[d:d + width * per_block] = src[s:s + width * per_block]


@pytest.mark.parametrize("ratio", [2, 4])
def test_flash_token_major_writes_all_group_sizes(ratio):
    asc = SimpleNamespace(data_copy=copy_blocks, DataCopyParams=lambda *x: x, range=range)
    store = functions("kernels/attention/flash_verify.py", "_store_heads", asc=asc)._store_heads
    for rows in range(1, 17):
        expected = np.arange((rows + 2) * 8 * ratio * 128, dtype=np.uint16).reshape(rows + 2, 8, ratio, 128)
        out = np.zeros_like(expected)
        for head in range(8):
            for sub, block in enumerate(np.split(expected[1:-1, head].reshape(-1, 128), 2)):
                store(out.ravel(), block.ravel(), 1, rows, head, sub, len(block), True, ratio)
        np.testing.assert_array_equal(out[1:-1], expected[1:-1])
        assert not out[0].any() and not out[-1].any()


class Address:

    def __init__(self, index=0):
        self.index = index

    def __add__(self, offset):
        return Address(self.index + offset)

    def __getitem__(self, key):
        assert isinstance(key, slice) and key.stop is None
        return self + key.start


class Scalar(int):

    def cast(self, dtype):
        return self


class Global:

    def set_global_buffer(self, values):
        self.values = values

    def get_value(self, i):
        return Scalar(self.values[i])

    def __getitem__(self, key):
        return self.values[key]


@pytest.mark.parametrize("bucket", [96, 128, 160, 192, 256, 320, 384, 448, 512])
def test_active_head_and_argmax_job_guards(bucket):
    launched = []
    asc = SimpleNamespace(GlobalTensor=Global, int32=int, get_block_idx=lambda: job)
    head = functions("kernels/gemm/raw_prefill_mm.py", "_active_head_kernel", asc=asc,
                     _cube_tile=lambda *args: launched.append(args[3:6]))._active_head_kernel
    argmax = functions("kernels/sampling.py", "_active_tiles", asc=asc,
                       _reduce_tile=lambda *args: launched.append(args[2]))._active_tiles
    tm = min(128, bucket)
    row_tiles = (bucket + tm - 1) // tm
    for live in (0, 1, 65, bucket - 7, bucket):
        for job in range(row_tiles * 3):
            head(None, None, None, [0, live], row_tiles, tm)
        assert launched == [(row, col, live) for col in range(3) for row in range(0, live, tm)]
        launched.clear()
        for job in range(bucket * 19):
            argmax(None, None, [0, live], 151936, 19, 8192)
        assert launched == list(range(live * 19))
        launched.clear()


def test_packed_commit_offsets_and_address_invalidation():
    calls = []
    asc = SimpleNamespace(GlobalTensor=Global, int32=int, get_block_idx=lambda: row)
    commit = functions("kernels/verified_sampling.py", "_commit_packed", asc=asc,
                       _commit_row=lambda *args: calls.append(args))._commit_packed
    stride = functions(PLUGIN + "verification_graph.py", "_commit_stride")._commit_stride
    for widths in ([0, 2, 3], [0, 0], [63], [7, 6, 15, 1]):
        n = len(widths)
        actual = sum(widths) + n
        spec = torch.empty(2048, dtype=torch.int32)
        meta = SimpleNamespace(num_draft_tokens=widths, max_spec_len=max(widths), cu_num_draft_tokens=spec[:n],
                               logits_indices=spec[3 * n:3 * n + actual])
        pitch = stride(meta, spec, n, actual)
        assert pitch == ((max(widths) + 8) // 8) * 8
        assert stride(meta, spec.clone(), n, actual) == stride(None, spec, n, actual) == 0
        calls.clear()
        for row in range(96):
            commit(None, Address(), [0, actual, pitch, n], None)
        assert len(calls) == n
        for row, call in enumerate(calls):
            assert [p.index for p in call[1:5]] == [3 * n + actual + sum(widths), 0, 3 * n + actual, 2 * n]
            assert call[6:] == (row, pitch, 64, 1)


@pytest.mark.parametrize("splits", [2, 4, 5])
def test_split_jobs_seed_exact_prefix_and_cover_each_tile_once(splits):
    calls = []
    asc = SimpleNamespace(get_block_idx=lambda: core, get_task_ratio=lambda: 2, GlobalTensor=Global, TPipe=lambda: None,
                          TBuf=lambda kind: None, TPosition=SimpleNamespace(VECCALC=1), ascend_is_aic=lambda: True,
                          ascend_is_aiv=lambda: False, range=range)
    kernel = functions("kernels/attention/flash_splitk.py", "_split_kernel", asc=asc, CUBE_CORES=20,
                       _visible_end=lambda *args: length, _cube=lambda *args: calls.append(args))._split_kernel
    for pages in (2, 4, 8):
        for length in (0, 1, 128, 1024, 1025, 4096, 16384, 32768, 40000, 40960):
            tiles = (length + pages * 128 - 1) // (pages * 128)
            for prefix in (False, True):
                calls.clear()
                for core in range(0, 40, 2):
                    kernel(None, None, None, None, [0], [0], Address(), Address(), None, None, None, 1, 320,
                           320 // pages, pages, splits, True, prefix)
                for head in range(8):
                    spans = sorted((c[12], c[13]) for c in calls if c[9] == head)
                    end = tiles * (splits - 1) // splits if prefix else tiles
                    assert [i for a, b in spans for i in range(a, b)] == list(range(end))
                    for p in range(1, splits):
                        assert not any(a < tiles * p // splits < b for a, b in spans)


class Pointer:

    def __init__(self, array):
        self.data = array.ravel()

    def __add__(self, offset):
        return Pointer(self.data[offset:])


def bf16(x):
    return torch.from_numpy(x).bfloat16().view(torch.int16).numpy()


def vector_ops():

    class DeviceTensor(Global):

        def set_global_buffer(self, ptr):
            self.values = ptr.data if ptr is not None else None

    class Local(np.ndarray):

        def get_value(self, i):
            return self[i]

        def set_value(self, i, val):
            self[i] = val

        def reinterpret_cast(self, dtype):
            return self.view(dtype)

    class Buffer:

        def get(self, dtype):
            return self.data.view(dtype).view(Local)

    def init_buffer(buf, size):
        assert size <= 192 * 1024
        buf.data = np.full(size, 255, dtype=np.uint8)

    def binary(op):

        def apply(dst, a, b, *repeat, count=None):
            if repeat:
                mask, rows, strides = repeat
                _, sa, sb, dr, ar, br = strides
                for r in range(rows):
                    left = a[r * ar * 8:][:mask if sa else 8]
                    right = b[r * br * 8:][:mask if sb else 8]
                    dst[r * dr * 8:][:mask] = op(left.reshape(-1, 8), right.reshape(-1, 8)).ravel()
                return
            dst[:count] = op(a[:count], b[:count])

        return apply

    def block_reduce(op):

        def apply(dst, src, repeats, *args):
            dst[:repeats * 8] = op(src[:repeats * 64].reshape(-1, 8), axis=1)

        return apply

    def whole_reduce(op):

        def apply(dst, src, mask, repeat_time, src_rep_stride, **kwargs):
            for i in range(repeat_time):
                dst[i] = op(src[i * src_rep_stride * 8:][:mask])

        return apply

    def cast(dst, x, mode, count):
        dst[:count] = bf16(x[:count])

    def adds(dst, x, val, *repeat, count=None):
        if repeat:
            mask, rows, (_, _, dr, sr) = repeat
            for r in range(rows):
                dst[r * dr * 8:][:mask] = x[r * sr * 8:][:mask] + val
        else:
            np.add(x[:count], val, out=dst[:count])

    return SimpleNamespace(
        GlobalTensor=DeviceTensor, range=range, static_range=range, TPosition=SimpleNamespace(VECCALC=0),
        TPipe=lambda: SimpleNamespace(init_buffer=init_buffer), TBuf=lambda kind: Buffer(), float32=np.float32,
        bfloat16=np.int16, float16=np.float16, HardEvent=SimpleNamespace(MTE2_V=0, V_MTE3=1, V_MTE2=2, MTE3_V=3, V_S=4,
                                                                         S_MTE3=5),
        data_copy=lambda dst, src, *args, **kw: copy_blocks(getattr(dst, "values", dst), getattr(
            src, "values", src), *args, **kw), DataCopyParams=lambda *args: args, BinaryRepeatParams=lambda *args: args,
        PipeID=SimpleNamespace(PIPE_V=0, PIPE_ALL=1, PIPE_S=2, PIPE_MTE3=3), pipe_barrier=lambda pipe: None,
        add=binary(np.add), sub=binary(np.subtract), mul=binary(np.multiply), div=binary(np.divide),
        max=binary(np.maximum), duplicate=lambda dst, val, count: dst[:count].fill(val),
        brcb=lambda dst, src, n, params: np.copyto(dst[:64], np.repeat(src[:8], 8)),
        BrcbRepeatParams=lambda *args: args, ReduceOrder=SimpleNamespace(ORDER_ONLY_VALUE=0),
        block_reduce_max=block_reduce(np.max), block_reduce_sum=block_reduce(np.sum), whole_reduce_max=whole_reduce(
            np.max), whole_reduce_sum=whole_reduce(np.sum), UnaryRepeatParams=lambda *args: args,
        muls=lambda dst, x, val, count: np.multiply(x[:count], val, out=dst[:count]), adds=adds,
        exp=lambda dst, x, count: np.exp(x[:count], out=dst[:count]), cast=cast, RoundMode=SimpleNamespace(CAST_RINT=0))


@pytest.mark.parametrize("pages,tiles", [(8, 1), (8, 5), (8, 40), (4, 80), (2, 160)])
def test_ordered_merge_matches_serial_fp32(pages, tiles):
    """Execute the actual merge's strided reads and rescaling with NumPy vector operations."""
    rng = np.random.default_rng(2026)
    capacity = 320 // pages
    # Use a few unrelated heads to expose incorrect group/lane strides.
    pv = rng.normal(size=(8, capacity, 4, 128)).astype(np.float32)
    peaks = rng.normal(size=(8, capacity, 4)).astype(np.float32)
    sums = rng.uniform(1, 20, size=peaks.shape).astype(np.float32)
    stats = np.empty((8, capacity, 2, 4, 8), dtype=np.float32)
    stats[:, :, 0] = np.maximum.accumulate(peaks, axis=1)[..., None]
    stats[:, :, 1] = sums[..., None]
    output = np.zeros((32, 128), dtype=np.int16)
    asc = vector_ops()
    asc.get_block_idx = lambda: head
    merge = functions(SPLITK, "_merge", asc=asc, fence=lambda kind: None,
                      _visible_end=lambda *args: tiles * pages * 128 - 1)._merge
    for head in (0, 1, 15, 28, 31):
        group, lane = divmod(head, 4)
        acc = pv[group, 0, lane].copy()
        den = sums[group, 0, lane]
        high = peaks[group, 0, lane]
        for i in range(1, tiles):
            peak = max(high, peaks[group, i, lane])
            alpha = np.exp(np.array([high - peak] * 8, dtype=np.float32))[0]
            acc = pv[group, i, lane] + acc * alpha
            den = den * alpha + sums[group, i, lane]
            high = peak
        merge(None, None, Pointer(pv), Pointer(stats), Pointer(output), capacity, pages, True)
        np.testing.assert_array_equal(output[head], bf16(acc / den))


@pytest.mark.parametrize("splits", [2, 4, 5])
def test_fast_single_pass_page_reads_and_workspace(splits):
    """Run the Cube scheduler and count actual QK/PV tile calls on both rows."""
    from collections import Counter
    import ctypes

    class Launch:

        def __getitem__(self, key):
            return lambda *args: calls.append((key[0], args))

    calls = []
    launch = Launch()
    fake_torch = SimpleNamespace(float32=torch.float32,
                                 npu=SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1)))
    run = functions(SPLITK, "run_splitk", torch=fake_torch, ctypes=ctypes, CUBE_CORES=20, _split_fast=launch,
                    _merge_fast=launch, _split_kernel=launch, _merge=launch).run_splitk
    q = torch.empty(2, 32, 128, dtype=torch.bfloat16)
    table = torch.empty(2, 320, dtype=torch.int32)
    run(q, None, None, table, None, None, q, 8, splits, True)
    assert [n for n, _ in calls] == [20, 64]
    partial, out, count = calls[1][1]
    assert count == splits and out is q and partial is calls[0][1][9]
    assert partial.dtype == torch.float32 and partial.numel() == 2 * 32 * splits * 136

    def visit(name, owner, head, stride, begin, stop, *rest):
        reads.update((name, owner, head, p) for p in range(begin, stop))

    asc = SimpleNamespace(get_block_idx=lambda: core, get_task_ratio=lambda: 1, GlobalTensor=Global, TPipe=lambda: None,
                          TBuf=lambda kind: None, LocalTensor=lambda *args: None,
                          TPosition=SimpleNamespace(VECCALC=0, A1=1, A2=2, B1=3, B2=4,
                                                    CO1=5), PipeID=SimpleNamespace(PIPE_FIX=0, PIPE_S=1), float32=float,
                          bfloat16=int, int32=int, ascend_is_aic=lambda: True, ascend_is_aiv=lambda: False, range=range,
                          cross_core_wait_flag=lambda *a, **kw: None, cross_core_set_flag=lambda *a, **kw: None)
    kernel = functions(SPLITK, "_split_fast", "_cube", asc=asc, CUBE_CORES=20, PV_READY_BASE=4,
                       _visible_end=lambda pos, idx, row, sched: pos.get_value(row), _load_q_to_l0a=lambda *a: None,
                       _qk_tile=lambda *a: visit("K", *a[7:]), _pv_tile=lambda *a: visit("V", *a[9:]))._split_fast
    for pages in (2, 4, 8):
        for lengths in ([0, 1], [129, 1025], [40000, 40960]):
            reads = Counter()
            for core in range(20):
                kernel(None, None, None, None, [1, 0], lengths, Address(), Address(), Address(), None, 2, 320, pages,
                       splits, False)
            assert reads == Counter((kind, 1 - row, h, p)
                                    for kind in ("K", "V")
                                    for row, length in enumerate(lengths)
                                    for h in range(8)
                                    for p in range((length + 127) // 128))


@pytest.mark.parametrize("splits", [2, 4, 5])
@pytest.mark.parametrize("pages,length", [(8, 0), (8, 1), (8, 1025), (8, 1152), (2, 2049), (4, 5120), (8, 40000),
                                          (8, 40960)])
def test_fast_online_states_and_merge(pages, length, splits):
    """Emulate the AIV code, supplying QK scores and consuming BF16 P on each Cube handshake."""
    asc = vector_ops()
    asc.get_block_idx = lambda: head
    asc.get_sub_block_idx = lambda: sub
    scale = np.float32(128**-0.5)
    shared = dict(asc=asc, fence=lambda event: None)

    def reduce_row(dst, x, scratch, valid, maximum):
        dst[0] = (np.max if maximum else np.sum)(x[:valid])

    online = functions("kernels/attention/flash_verify.py", "_online_full_chunk", "_online_boundary_row",
                       "_accum_partial", **shared, SCALE=scale, reduce_row=reduce_row)
    fast = functions(SPLITK, "_vector_fast", "_merge_fast", **shared, **vars(online), PV_READY_BASE=4)
    rng = np.random.default_rng(17)
    width = pages * 128
    tiles = (length + width - 1) // width
    scores = rng.standard_normal((4, tiles * width), dtype=np.float32)
    # Different local maxima and a poisoned tail catch missing/incorrect rescaling and masking.
    scores[:, ::width] += rng.uniform(-5, 8, (4, tiles)).astype(np.float32)
    scores[:, length:] = np.nan
    values = rng.standard_normal((length, 128), dtype=np.float32)
    sc = np.empty((2, 4 * width), dtype=np.float32)
    pr = np.empty_like(sc, dtype=np.int16)
    pv = np.empty((2, 4, 128), dtype=np.float32)
    group = 13
    partial = np.full((16, splits, 4, 136), np.nan, dtype=np.float32)
    output = np.zeros((64, 128), dtype=np.int16)
    buf = asc.TBuf(0)
    asc.TPipe().init_buffer(buf, 5120 * 4)

    def wait(flag, **kwargs):
        if flag < 4:
            i = next(incoming)
            assert flag == i % 2 * 2
            start = i * width
            cols = min(width, (length - start + 127) // 128 * 128)
            sc[i % 2, :4 * cols] = (scores[:, start:start + cols] / scale).ravel()
        else:
            assert flag == 4 + next(consumed) % 2 * 2

    def multiply(flag, **kwargs):
        i = next(outgoing)
        assert flag == i % 2 * 2 + 1
        start = i * width
        valid = min(width, length - start)
        cols = (valid + 127) // 128 * 128
        rows = slice(sub * 2, sub * 2 + 2)
        bits = pr[i % 2, :4 * cols].reshape(4, cols)[rows]
        prob = torch.from_numpy(bits).view(torch.bfloat16).float().numpy()
        assert not prob[:, valid:].any()
        pv[i % 2, rows] = np.einsum("ht,td->hd", prob[:, :valid], values[start:start + valid])

    asc.cross_core_wait_flag, asc.cross_core_set_flag = wait, multiply
    for s in range(splits):
        begin, stop = tiles * s // splits, tiles * (s + 1) // splits
        for sub in range(2):
            incoming, outgoing, consumed = (iter(range(begin, stop)) for _ in range(3))
            fast._vector_fast(buf, Pointer(sc), Pointer(pr), Pointer(pv), Pointer(partial), group * splits + s, length,
                              begin, stop, pages)
            assert not any(list(it) for it in (incoming, outgoing, consumed))
        state = partial[group, s]
        if begin == stop:
            assert not state[:, :128].any() and not state[:, 129].any()
            assert (state[:, 128] < -1e20).all()
        else:
            local = scores[:, begin * width:min(length, stop * width)]
            peak = local.max(axis=1)
            np.testing.assert_allclose(state[:, 128], peak, rtol=1e-6)
            np.testing.assert_allclose(state[:, 129], np.exp(local - peak[:, None]).sum(axis=1), rtol=2e-6)
    for head in range(group * 4, group * 4 + 4):
        fast._merge_fast(Pointer(partial), Pointer(output), splits)
    result = torch.from_numpy(output.reshape(16, 4, 128)[group]).view(torch.bfloat16).float()
    if length:
        logits = scores[:, :length]
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        ref = np.einsum("ht,td->hd", prob, values)
        torch.testing.assert_close(result, torch.from_numpy(ref), rtol=0.015, atol=0.012)
    else:
        assert not result.count_nonzero()
