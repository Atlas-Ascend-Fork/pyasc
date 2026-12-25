# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU execution of the actual v3 Cube and Vector helpers without CANN."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from runpy import run_path
import sys
from threading import Condition
from types import SimpleNamespace

import numpy as np
import pytest

v2 = SimpleNamespace(**run_path(str(Path(__file__).with_name("test_p1_prefill_v2_local.py"))))
v1 = v2.v1
SOURCE = v1.ATTENTION / "cube_prefill_v3.py"


def ops(asc):
    env = v2.ops(asc)
    env["lru_cache"] = lru_cache
    tree = ast.parse(SOURCE.read_text(encoding="utf8"))
    tree.body = [
        n for n in tree.body
        if isinstance(n, ast.Assign) or isinstance(n, ast.FunctionDef) and n.name != "prefill_v3_kernel"
    ]
    exec(compile(tree, str(SOURCE), "exec"), env)
    return env


@pytest.mark.parametrize("rows,prefix,batch", [
    (64, 0, 1),
    (192, 448, 2),
    (1024, 0, 1),
    (4096, 0, 1),
    (4096, 36864, 1),
    (3136, 36864, 1),
])
def test_schedule(rows, prefix, batch):
    env = ops(v2.Vector())
    data = env["_schedule"](rows, prefix, batch)
    plan = SimpleNamespace(get_value=data.__getitem__)
    chunks = (rows + 127) // 128
    assert data[0] == 21 and data[20] == len(data) == 21 + batch * 8 * chunks
    seen, loads = [], []
    for core in range(20):
        cost = 0
        for job in range(data[core], data[core + 1]):
            head, start, live, end, tiles = env["_quad_job"](plan, job, rows, chunks, prefix)
            assert head % 4 == 0 and live == min(128, rows - start)
            assert end == prefix + start + live and tiles == (end + 511) // 512
            if rows == 3136 and start == 3072:
                assert (live, end, tiles) == (64, 40000, 79)
            cost += live * (end + 256)
            seen.extend((head + h, start) for h in range(4))
        loads.append(cost)
    assert sorted(seen) == [(h, start) for h in range(batch * 32) for start in range(0, rows, 128)]
    assert max(loads) - min(loads) <= 128 * (rows + prefix + 256)


def bf16_bits(x):
    bits = x.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def floats(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


class Cube(v1.Cube):
    """Use FP32 storage for local fractals and actual BF16 bits in the GM P ring."""
    QuantModes = SimpleNamespace(F322F16=1)

    def __init__(self):
        super().__init__()
        self.q_reads = 0
        self.fixes = []

    def data_copy(self, dst, src, params=None, count=None):
        if params is not None and len(params) == 8:
            if src.dtype == np.uint16:
                src = floats(src[:params[1] * params[2]])
                for i in range(1, (params[2] + 127) // 128):
                    self.touch(0, dst[i * 16384:])
            else:
                self.q_reads += 1
        super().data_copy(dst, src, params, count)

    def fixpipe(self, dst, src, params, config):
        assert (dst.dtype == np.float16) == (getattr(params, "quant_pre", 0) == 1)
        self.fixes.append((src.ctypes.data - self.mem["C"].ctypes.data) // 65536)
        super().fixpipe(dst, src, params, config)


class Vector(v2.Vector):
    RoundMode = SimpleNamespace(CAST_NONE=1, CAST_RINT=0)

    @staticmethod
    def cast(dst, src, mode, count):
        if mode == 1:
            assert src.dtype == np.float16 and dst.dtype == np.float32
            dst[:count] = src[:count]
        else:
            v2.Vector.cast(dst, src, mode, count)


class Handshake:
    """Join both Vector completions, broadcast each Cube completion to both readers."""

    def __init__(self):
        self.pending = set()
        self.cv = Condition()
        self.failure = None
        self.traces = [[], [], []]

    def run(self, core, processor, fn, args):

        def event(flag, mode_id, pipe):
            self.traces[core].append((flag, mode_id, pipe))
            tokens = {(flag, sub) for sub in ((1, 2) if core == 0 else (core, ))}
            with self.cv:
                if mode_id == 0:
                    assert self.cv.wait_for(lambda: tokens <= self.pending or self.failure, timeout=10), (core, flag)
                    if self.failure:
                        raise self.failure
                    self.pending -= tokens
                else:
                    assert tokens.isdisjoint(self.pending)
                    self.pending |= tokens
                    self.cv.notify_all()

        processor.PipeID = Vector.PipeID
        processor.cross_core_wait_flag = processor.cross_core_set_flag = event
        try:
            fn(*args)
        except BaseException as exc:
            with self.cv:
                self.failure = exc
                self.cv.notify_all()
            raise

    def check(self):
        assert not self.pending
        for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            v2.replay(self.traces, order, paired=True)


def run_group(q, k, v, order, rows, prefix, missing, *, paired=False, half=False, packed=True):
    """Run one KV group through all jobs with real aliasing and independently scheduled peers."""
    chunks = (rows + 127) // 128
    out = np.full(rows * 4096, 0xffff, np.uint16)
    for core in range(2 if paired else 1):
        cube = Cube()
        env = ops(cube)
        reads = []

        def page(i):
            reads.append(i)
            return v1.PageId(order[i])

        scores = np.empty(3 * 128 * 512, np.float16 if half else np.float32)
        probs = np.empty(scores.size, np.uint16) if paired else scores.view(np.uint16)
        partial = np.full(2 * 16384, np.nan, np.float32)
        plan = SimpleNamespace(get_value=lambda i: i)
        jobs = (plan, core, 0, chunks, rows, chunks, prefix) if paired else (plan, 0, chunks, rows, chunks, prefix)
        shared = (scores, probs, partial)
        args = (q, k, v, SimpleNamespace(get_value=page), np.zeros(8192), *shared, *jobs, 0, prefix + rows - missing)
        if not paired:
            args += (packed, half, False)
        bus = Handshake()
        vecs = [Vector(i) for i in range(2)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            fn = env["pair_cube" if paired else "_quad_cube"]
            futures = [pool.submit(bus.run, 0, cube, fn, args)]
            for i, vec in enumerate(vecs):
                aiv = ops(vec)
                fn = aiv["_pair_vector" if paired else "_quad_vector"]
                args = (vec, *shared, out, *jobs) + (() if paired else (half, ))
                futures.append(pool.submit(bus.run, i + 1, vec, fn, args))
            for future in futures:
                future.result()
        bus.check()
        assert not cube.flags and cube.event_ids[cube.HardEvent.M_MTE1] == {3, 4, 5}
        assert cube.event_ids[cube.HardEvent.FIX_M] <= {3, 4}
        assert cube.q_reads == (2 if paired else 4) * chunks
        assert Counter(reads) == Counter(i for start in range(0, rows, 128)
                                         for i in range((prefix + min(rows, start + 128) + 127) // 128)
                                         for _ in range(2))
        for vec in vecs:
            assert not vec.events
            assert all(len(b.free) == b.depth and not b.fifo for b in vec.buffers)
            ub = sum(t.nbytes for b in vec.buffers for t in b.free)
            assert ub == (189504 if paired else 186880) and ub < 192 * 1024
    assert np.all(out.reshape(rows, 32, 128)[:, 4:] == 0xffff)
    return out.reshape(rows, 32, 128)[:, :4]


@pytest.mark.parametrize("rows,prefix,missing", [
    (64, 0, 0),
    (128, 448, 0),
    (192, 1024, 19),
    (128, 1472, 0),
    (128, 1920, 0),
])
def test_mixed_kernel_vs_paged_v2(rows, prefix, missing):
    rng = np.random.default_rng(rows + prefix)
    pages = (prefix + rows + 127) // 128
    order = rng.permutation(pages)
    length = prefix + rows - missing

    def data(*shape):
        return floats(bf16_bits(rng.standard_normal(shape, dtype=np.float32)))

    def nz(matrix):
        padded = np.full((pages * 128, 128), np.nan, np.float32)
        padded[:length] = matrix
        raw = np.full((pages, 8, 8, 128, 16), np.nan, np.float32)
        raw[order, 0] = padded.reshape(pages, 128, 8, 16).transpose(0, 2, 1, 3)
        return raw.ravel()

    q = data(4, rows, 128)
    k, v = data(2, length, 128)
    args = (nz(k), nz(v), order, rows, prefix, missing)
    reference = run_group(q.ravel(), *args, paired=True)
    actual = run_group(q.ravel(), *args)
    np.testing.assert_array_equal(actual, reference)
    token_major = np.zeros((rows, 32, 128), np.float32)
    token_major[:, :4] = q.transpose(1, 0, 2)
    np.testing.assert_array_equal(run_group(token_major.ravel(), *args, packed=False), actual)

    # Explicit FP16 at the raw score boundary, FP32 normalization and PV.
    diag = np.arange(length) <= prefix + np.arange(rows)[:, None]
    for use_half in (False, True):
        result = run_group(q.ravel(), *args, half=True) if use_half else actual
        logits = q @ k.T
        if use_half:
            logits = logits.astype(np.float16).astype(np.float32)
        logits = np.where(diag, logits * np.float32(128**-0.5), -np.inf)
        weights = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v
        np.testing.assert_allclose(floats(result).transpose(1, 0, 2), expected, atol=0.012, rtol=0.015)


@pytest.mark.parametrize("rows,prefix,half", [
    (3136, 36864, False),
    (4096, 36864, False),
    (4096, 36864, True),
    (192, 448, False),
])
def test_last_job_trace_and_causality(rows, prefix, half):
    """Last Q tile, request 1, KV head 5. Trace every page and every BF16 P bit."""
    chunks = (rows + 127) // 128
    start = (chunks - 1) * 128
    live, end = rows - start, prefix + rows
    num_pages = (end + 127) // 128
    tiles = (end + 511) // 512
    stride = num_pages + 3
    plan = SimpleNamespace(get_value=lambda i: 14 * chunks - 1)
    jobs = (plan, 0, 1, rows, chunks, prefix)
    reads = []
    cube = Cube()
    traces = [v2.trace_flags(cube)]
    env = ops(cube)
    q, k, v, gm = (v1.Address() for _ in range(4))
    dmas = []
    products = []

    def page(i):
        assert stride <= i < stride + num_pages
        reads.append(i - stride)
        return v1.PageId(stride + num_pages - 1 - i)

    def dma(dst, src, params=None, count=None):
        if count or len(params) == 4:
            assert src % (8 * 16384) == 5 * 16384
        dmas.append((src, params, count))

    cube.data_copy = dma
    cube.load_data = lambda *a: None
    cube.mmad = lambda dst, left, right, params: products.append(params)
    cube.fixpipe = lambda dst, src, params, config: cube.fixes.append(
        (src.ctypes.data - cube.mem["C"].ctypes.data) // 65536)
    workspace = np.empty(3 * 128 * 512, np.float16 if half else np.float32)
    args = (q, k, v, SimpleNamespace(get_value=page), gm, workspace, workspace.view(np.uint16), gm, *jobs, stride, end,
            True, half)
    env["_quad_cube"](*args, False)
    assert not cube.flags and cube.event_ids[cube.HardEvent.M_MTE1] == {3, 4, 5}
    assert Counter(reads) == Counter({i: 2 for i in range(num_pages)})
    assert len(products) == 4 * 2 * num_pages
    assert len(dmas) == 4 + 2 * num_pages + 4 * tiles * (1 if half else 2)
    assert [src for src, *_ in dmas[:4]] == [((52 + h) * rows + start) * 128 for h in range(4)]
    if tiles >= 3:
        # After two startup QKs, full QK+PV steps alternate CO1 without a
        # PV -> next-QK bubble forced by reuse of the same accumulator.
        assert cube.fixes[8:18] == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    # The diagnostic executes all the same transfers, MMADs and FIXes,
    # without depending on a Vector completion or advertising a result.
    counts = len(reads), len(products), len(dmas), len(cube.fixes)
    iso_events = v2.trace_flags(cube)
    env["_quad_cube"](*args, True)
    assert not iso_events and not cube.flags
    assert (len(reads), len(products), len(dmas), len(cube.fixes)) == tuple(2 * n for n in counts)

    for sub in (0, 1):
        vec = Vector(sub)
        traces.append(v2.trace_flags(vec))
        aiv = ops(vec)
        softmax = aiv["_quad_softmax"]
        scores = np.empty(3 * 128 * 512, np.float16 if half else np.float32)
        partial = np.ones(2 * 16384, np.float32)
        out = np.full(live * 4096, 0xffff, np.uint16)

        class Output:

            def __getitem__(self, index):
                return out[index.start - (rows + start) * 4096:]

        def check(*args):
            score, prob = args[2:4]
            nr, diagonal, cols, step = args[-6:-2]
            assert diagonal == prefix + start + sub * nr - step // 4 * 512
            assert nr == live // 2 and cols == min(512, end - step // 4 * 512)
            score[:nr * cols] = 0
            softmax(*args)
            visible = np.arange(cols) <= diagonal + np.arange(nr)[:, None]
            np.testing.assert_array_equal(prob[:nr * cols].reshape(nr, cols), np.where(visible, 0x3f80, 0))

        aiv["_quad_softmax"] = check
        aiv["_quad_vector"](vec, scores, scores.view(np.uint16), partial, Output(), *jobs, half)
        sl = slice(sub * live // 2, (sub + 1) * live // 2)
        actual = out.reshape(live, 32, 128)[sl, 20:24]
        expected = tiles / (prefix + start + 1 + np.arange(live, dtype=np.float32)[sl])
        np.testing.assert_array_equal(actual, np.broadcast_to(bf16_bits(expected)[:, None, None], actual.shape))
        assert not vec.events
    for priority in ((0, 1, 2), (2, 1, 0), (1, 0, 2)):
        v2.replay(traces, priority, paired=True)


@pytest.mark.parametrize("cols", range(64, 513, 64))
def test_compact_state_matches_v2_for_every_width(cols):
    env = ops(Vector())
    rng = np.random.default_rng(5100 + cols)
    triangle = np.empty(256, np.float32).view(v2.Tensor)
    small = np.empty(64, np.float32).view(v2.Tensor)
    env["_init_triangle"](triangle)
    env["_triangle8"](small)
    for diagonal in (-16, 0, cols - 16, cols):
        raw = rng.standard_normal(16 * cols, dtype=np.float32).view(v2.Tensor)
        old, sums = rng.random((2, 16), dtype=np.float32)
        full_sums = sums.repeat(8)
        full_max, full_alpha = np.empty((2, 128), np.float32)
        prob = np.empty(raw.size, np.uint16)
        env["_online"](prob, raw.copy(), full_sums, old.repeat(8), full_max, full_alpha, np.empty(1040, np.float32),
                       triangle, diagonal, cols, 1)
        compact = np.empty_like(prob)
        maxima, alpha, tile_sums = np.empty((3, 16), np.float32)
        for row in (0, 8):
            env["_softmax8"](compact[row * cols:], raw[row * cols:], tile_sums[row:], old[row:], maxima[row:],
                             np.empty(512, np.float32), small, diagonal + row, cols, 1)
        env["_update_sums"](sums, tile_sums, old, maxima, alpha, 16)
        np.testing.assert_array_equal(compact, prob)
        for state, full in ((sums, full_sums), (maxima, full_max), (alpha, full_alpha)):
            np.testing.assert_array_equal(state.repeat(8), full)


def test_fp16_scores_can_exceed_dense_gate():
    # Scores 64 and 64 + 1/32 tie in FP16. Even two visible keys suffice
    # to change the BF16 probability and violate the strict absolute gate.
    q = np.ones(4 * 64 * 128, np.float32)
    k = np.zeros((8, 8, 128, 16), np.float32)
    v = np.zeros_like(k)
    k[0, 0, :2, 0] = 64
    k[0, 0, 1, 1] = 1 / 32
    v[0, :, 0] = -1
    v[0, :, 1] = 1
    args = (q, k.ravel(), v.ravel(), [0], 64, 0, 0)
    strict = run_group(*args)
    np.testing.assert_array_equal(strict, run_group(*args, paired=True))
    half = run_group(*args, half=True)
    assert np.all(half[1] == 0) and np.all(floats(strict)[1] > 1e-3)


def test_manual_event_and_pipe_contract():
    tree = ast.parse(SOURCE.read_text(encoding="utf8"))
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prefill_v3_kernel")
    aiv = next(n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "asc.ascend_is_aiv()")
    pipes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "asc.TPipe"]
    assert len(pipes) == 1 and pipes[0] in ast.walk(aiv)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and ast.unparse(n.func) in ("asc.set_flag", "asc.wait_flag"):
            event, flag = n.args
            if event.attr == "M_MTE1":
                assert ast.unparse(flag) in ("3 + slot", "5")
    assert not any(isinstance(n, ast.Attribute) and n.attr == "PIPE_ALL" for n in ast.walk(tree))


@pytest.mark.parametrize("half,mib", [(False, 17.5), (True, 10)])
def test_workspace_and_padded_launcher(half, mib):
    import ctypes
    import torch

    env = ops(Vector())
    stream = SimpleNamespace(npu_stream=17)
    capture = False
    runtime = SimpleNamespace(current_stream=lambda: stream, is_current_stream_capturing=lambda: capture)
    env.update(ctypes=ctypes, torch=SimpleNamespace(**{**vars(torch), "npu": runtime}))
    prep = v1.tile_functions(Vector(), (("paged_prefill", {"_prepare_paged"}), ))
    prep.update(torch=torch, _bf16_heads=lambda q: q)
    env["_prepare_paged"] = prep["_prepare_paged"]
    calls = []

    class Kernel:

        def __getitem__(self, grid):
            assert (grid[0], grid[1].value) == (20, stream.npu_stream)
            return lambda *args: calls.append(args)

    env["prefill_v3_kernel"] = Kernel()
    q = torch.ones((2 * 195, 32, 128), dtype=torch.bfloat16)
    k = torch.empty((8, 8, 8, 128, 16), dtype=q.dtype)
    blocks = torch.arange(14).view(2, 7)[:, :4]
    out = torch.empty_like(q)

    def launch():
        result = env["paged_cube_prefill"](q, k, k, blocks, 191, out, fp16_scores=half)
        assert result.data_ptr() == out.data_ptr()
        args = calls[-1]
        assert args[10:] == (320, 3, 128, 7, 386, False, half, False)
        assert args[0].shape == (2, 320, 32, 128) and args[4].numel() == 8192
        assert not torch.count_nonzero(args[0][:, :63]) and not torch.count_nonzero(args[0][:, 258:])
        scores, probs, partial = args[6:9]
        assert scores.dtype == (torch.float16 if half else torch.float32)
        assert probs.dtype == torch.bfloat16 and scores.data_ptr() == probs.data_ptr()
        assert partial.dtype == torch.float32 and partial.numel() == 20 * 2 * 16384
        assert scores.nbytes + partial.nbytes == mib * 2**20
        return scores.data_ptr()

    first = launch()
    assert launch() == first
    stream.npu_stream += 1
    assert launch() != first
    capture = True
    assert launch() not in {first, calls[2][6].data_ptr()}
    with pytest.raises(ValueError, match="enough KV"):
        env["paged_cube_prefill"](q, k, k, blocks[:, :3], 191)
    with pytest.raises(ValueError, match="BF16 output"):
        env["paged_cube_prefill"](q, k, k, blocks, 191, out.float())
    packed = torch.ones((32, 64, 128), dtype=q.dtype)
    bench = env["isolated_cube"](packed, k, k, blocks[0], 0, fp16_scores=half)
    assert bench() is None
    assert calls[-1][-3:] == (True, half, True)
    assert calls[-1][6].data_ptr() != calls[-1][7].data_ptr()


@pytest.mark.parametrize("delta", [0, 2**-9])
def test_v3_benchmark_gates_and_isolation(monkeypatch, capsys, delta):
    """Time only strict v3 and still report the isolated Cube on a BF16 failure."""
    import torch

    bench = run_path(str(Path(__file__).parent / "perf" / "bench_p1_prefill_attn.py"))
    assert bench["V3_CASES"] == ("1k", "4k", "40k", "40k-3136")
    run = bench["run_case"]
    seen = []

    def inputs(*args):
        tensors = (torch.zeros(1), (None, None), (None, None), torch.zeros((1, 4)))
        return [SimpleNamespace(npu=lambda t=t: t) for t in tensors]

    def kernel(*args, output, **kwargs):
        output.zero_()

    def strict(*args, output, fp16_scores=False, **kwargs):
        assert not fp16_scores
        output.zero_()
        output[-1, -1, -1] = delta

    def graph_time(fn, out, warmup, iters):
        fn()
        return 10, out.clone() if out is not None else None

    attn = SimpleNamespace(
        cube_prefill=SimpleNamespace(attend_packed_heads=kernel),
        cube_prefill_opt=SimpleNamespace(),
        cube_prefill_v2=SimpleNamespace(paged_cube_prefill=kernel),
        cube_prefill_v3=SimpleNamespace(
            paged_cube_prefill=strict,
            isolated_cube=(lambda *args, fp16_scores=False: lambda: seen.append(fp16_scores))),
    )
    monkeypatch.setitem(sys.modules, "kernels.attention", attn)
    monkeypatch.setitem(sys.modules, "kernels.attention.paged_prefill", SimpleNamespace(paged_cube_prefill=kernel))
    run.__globals__.update(inputs=inputs, graph_time=graph_time, CASES={"1k": (1, 2, 0)}, reference=lambda *a:
                           ([0], torch.zeros((1, 1, 32, 128))))
    failures = run("1k", SimpleNamespace(compare="v3", warmup=0, iters=1, ref_rows=1, skip_eager=True))
    assert seen == [False]
    expected = [f"1k/paged_v3 max_abs_{ref}={delta:.7f}" for ref in ("dense", "paged_v2")]
    assert failures == (expected if delta else [])
    report = capsys.readouterr().out
    assert report.count("equivalent TFLOP/s") == 1 and report.count("max_abs_dense=") == 3


@pytest.mark.parametrize("name,count,prefix,expected", [
    ("paged_v3", 3136, 36864, "v3"),
    ("paged_v3", 195, 191, "v3"),
    ("paged_auto", 195, 1853, "v2"),
    ("paged_auto", 195, 1854, "v3"),
])
def test_model_dispatch(name, count, prefix, expected):
    source = v1.ATTENTION.parents[1] / "models" / "qwen3_8b" / "prefill_fwd.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prefill_chunk"]
    paged = run_path(str(v1.ATTENTION / "__init__.py"))["PAGED_ATTN"]

    def kernel(version):
        return SimpleNamespace(paged_cube_prefill=lambda query, *args, **kw: (version, query, kw))

    env = dict(PREFILL_ATTN=name, PAGED_ATTN=paged, _DENSE_ATTN={},
               torch=SimpleNamespace(npu=SimpleNamespace(is_current_stream_capturing=lambda: True)),
               prepare_qkv=lambda *args, **kw: kw, cube_prefill_v2=kernel("v2"), cube_prefill_v3=kernel("v3"))
    exec(compile(tree, str(source), "exec"), env)
    version, query, flags = env["prefill_chunk"](range(count), *([None] * 5), SimpleNamespace(ndim=5), None, None,
                                                 count, prefix, output="out")
    assert version == expected
    assert query == dict(dense_rows=count if count == 3136 else 0, query_only=True, query_out=None)
    assert flags == dict(output="out", packed_query=count == 3136)
