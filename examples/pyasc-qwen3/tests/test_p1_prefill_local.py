# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only checks of the actual PyAsc tile bodies, without a CANN installation.

The model follows 16x16 BF16 fractals and per-pipe happens-before edges.
It checks addressing and dependencies, not instruction latency or rounding.
"""

import ast
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ATTENTION = Path(__file__).resolve().parents[1] / "kernels" / "attention"


@pytest.mark.parametrize("delta", [2**-10, 2**-9, float("nan")])
def test_fast_gate(monkeypatch, capsys, delta):
    """Exercise the five real dispatch choices with tiny CPU stand-ins for device storage."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    fast = run_path(str(Path(__file__).parent / "perf" / "bench_p1_prefill_attn.py"))["run_fast"]
    seen = []

    class Tensor(np.ndarray):

        def float(self):
            return self.astype(np.float32)

        def contiguous(self):
            return self.copy()

    def inputs(batch, count, prefix):
        assert (batch, count, prefix) == (1, 4096, 36864)
        q = SimpleNamespace(new_empty=lambda shape: np.empty((shape[0], 2)).view(Tensor))
        tensors = (q, np.empty((2, 1, 40960)).view(Tensor), (None, None), np.empty((1, 323)))
        return [SimpleNamespace(npu=lambda t=t: t) for t in tensors]

    def kernel(name):

        def attend(q, k, v, rows, prefix, *, output, packed_query=False, kv_tile=512):
            if packed_query:
                assert rows.shape == (1, (prefix + 4096) // 128)
            else:
                assert rows == 4096 and k.shape[1] == v.shape[1] == prefix + rows
            variant = f"paged{kv_tile}" if name == "paged" else name
            seen.append((variant, prefix))
            output.fill(0)
            if variant == "paged1024" and prefix == 16384:
                output[-1] = delta

        return attend

    def graph_time(launch, out, warmup, iters):
        launch()
        return 1000 * len(out), out.copy()

    attention = SimpleNamespace(
        cube_prefill=SimpleNamespace(attend_packed_heads=kernel("baseline")),
        cube_prefill_opt=SimpleNamespace(attend_packed_heads=kernel("dense_opt")),
        cube_prefill_v2=SimpleNamespace(paged_cube_prefill=kernel("paged_v2")),
    )
    monkeypatch.setitem(sys.modules, "kernels.attention", attention)
    paged = SimpleNamespace(paged_cube_prefill=kernel("paged"))
    monkeypatch.setitem(sys.modules, "kernels.attention.paged_prefill", paged)
    fast.__globals__.update(inputs=inputs, graph_time=graph_time)
    args = SimpleNamespace(warmup=1, iters=1)
    if delta <= 1e-3:
        fast(args)
    else:
        with pytest.raises(AssertionError, match="paged1024 prefix=16384"):
            fast(args)
    names = ("baseline", "dense_opt", "paged512", "paged_v2", "paged1024")
    assert sorted(seen) == sorted((name, prefix) for name in names for prefix in range(0, 40960, 4096))
    report = capsys.readouterr().out
    for name, prefix in (("4k_fresh", 0), ("4k_chunk", 4096), ("40k_tail", 36864)):
        assert f"{name}  count=4096 prefix={prefix}" in report
    assert report.count("360.00 ms/36L") == report.count("1374.42 TFLOP/s") == 5


@pytest.mark.parametrize("module", ["cube_prefill", "cube_prefill_opt", "cube_prefill_v2", "raw_prefill_tiles"])
def test_prefill_manual_fences(module):
    """Cover single-ID fences in the baseline, mask, gather and mixed kernels."""
    tree = ast.parse((ATTENTION / f"{module}.py").read_text(encoding="utf8"))
    for fn in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
        calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
        if any(ast.unparse(call.func) == "asc.ascend_is_aic" for call in calls):
            aiv = next(node for node in fn.body
                       if isinstance(node, ast.If) and ast.unparse(node.test) == "asc.ascend_is_aiv()")
            assert all(call in ast.walk(aiv) for call in calls if ast.unparse(call.func) == "asc.TPipe")
        for call in calls:
            if ast.unparse(call.func) in ("asc.set_flag", "asc.wait_flag"):
                event, event_id = call.args
                expected = 5 if module == "cube_prefill_v2" and event.attr == "MTE1_MTE2" else 3
                assert ast.literal_eval(event_id) == expected, (fn.name, call.lineno)


def tile_functions(asc, files=(("raw_prefill_tiles", {"copy_a_l0"}), ("raw_prefill_tiles_opt", None))):
    # Execute only the device helpers, bypassing decorators and imports of the
    # native runtime. Neither the installed asc module nor sys.path is changed.
    env = {"asc": asc}
    for file, names in files:
        path = ATTENTION / (file + ".py")
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [
            n for n in tree.body
            if isinstance(n, ast.Assign) or isinstance(n, ast.FunctionDef) and (names is None or n.name in names)
        ]
        exec(compile(tree, str(path), "exec"), env)
    return env


class Cube:
    jit = staticmethod(lambda fn: fn)
    ConstExpr = list
    static_range = range
    range = range
    bfloat16, float32, int64 = 2, 4, int
    TPosition = SimpleNamespace(A1="L1", B1="L1", A2="A", B2="B", CO1="C")
    HardEvent = SimpleNamespace(MTE2_MTE1=(0, 1), MTE1_MTE2=(1, 0), MTE1_M=(1, 2), M_MTE1=(2, 1), M_FIX=(2, 3),
                                FIX_M=(3, 2))
    Nd2NzParams = DataCopyParams = LoadData2DParams = staticmethod(lambda *args: args)
    FixpipeParamsV220 = MmadParams = SimpleNamespace
    FixpipeConfig = SimpleNamespace(cfg_row_major=lambda: None)

    def __init__(self):
        self.mem = {
            name: np.full(size, np.nan, np.float32)
            for name, size in (("L1", 262144), ("A", 32768), ("B", 32768), ("C", 32768))
        }
        self.time = np.zeros((4, 4), dtype=int)
        self.flags = {}
        self.event_ids = {event: set() for event in vars(self.HardEvent).values()}
        self.access = {}

    def LocalTensor(self, size, pos, offset, count):
        buf = self.mem[pos][offset // size:offset // size + count]
        assert len(buf) == count
        return buf

    def set_flag(self, event, event_id):
        assert 3 <= event_id <= 7, "TPipe reserves low IDs and A2 has only eight IDs per pair"
        assert (event, event_id) not in self.flags
        self.event_ids[event].add(event_id)
        self.flags[event, event_id] = self.time[event[0]].copy()

    def wait_flag(self, event, event_id):
        dst = event[1]
        self.time[dst] = np.maximum(self.time[dst], self.flags.pop((event, event_id)))

    def touch(self, pipe, *tensors):
        # A slot has one reader pipe and one writer pipe. Their accesses
        # must be ordered by the pipe queues and explicit events alone.
        self.time[pipe, pipe] += 1
        for tensor in tensors:
            base = tensor.base
            key = (id(base), (tensor.ctypes.data - base.ctypes.data) // (16384 * 4))
            prev, tick = self.access.get(key, (pipe, 0))
            assert self.time[pipe, prev] >= tick, f"unordered slot use from pipe {prev} to {pipe}"
            self.access[key] = pipe, self.time[pipe, pipe]

    def data_copy(self, dst, src, params=None, count=None):
        self.touch(0, dst)
        if count is not None:
            dst[:count] = src[:count]
        elif len(params) == 8:
            _, n, d, _, stride, pitch, _, _ = params
            for j in range(d // 16):
                off = j * pitch * 16
                dst[off:off + n * 16] = src[np.arange(n)[:, None] * stride + j * 16 + np.arange(16)].ravel()
        else:
            blocks, size, src_gap, dst_gap = params
            for i in range(blocks):
                a, b = i * (size + dst_gap) * 16, i * (size + src_gap) * 16
                dst[a:a + size * 16] = src[b:b + size * 16]

    def load_data(self, dst, src, params):
        self.touch(1, dst, src)
        _, repeats, stride, _, _, transpose, _ = params
        data = src[:((repeats - 1) * stride + 1) * 256].reshape(-1, 16, 16)[::stride]
        dst[:repeats * 256] = (data.transpose(0, 2, 1) if transpose else data).ravel()

    def mmad(self, dst, left, right, params):
        self.touch(2, dst, left, right)
        m, n, k = params.m, params.n, params.k
        a = left[:m * k].reshape(m // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(m, k)
        b = right[:k * n].reshape(k // 16, n // 16, 16, 16).transpose(0, 3, 1, 2).reshape(k, n)
        if params.cmatrix_init_val:
            dst[:m * n] = 0
        dst[:m * n] += (a @ b).ravel()

    def fixpipe(self, dst, src, params, config):
        self.touch(3, src)
        m, n = params.m_size, params.n_size
        assert params.src_stride == m
        dst[np.arange(m)[:, None] * params.dst_stride + np.arange(n)] = src[:m * n].reshape(m, n)


class PageId(int):

    def cast(self, dtype):
        return dtype(self)


@pytest.mark.parametrize("rows", [64, 128])
@pytest.mark.parametrize("paged", [False, True])
def test_double_buffered_products(rows, paged):
    cube = Cube()
    ops = SimpleNamespace(**tile_functions(cube))
    rng = np.random.default_rng(842)

    def data(*shape):
        return rng.integers(-3, 4, size=shape).astype(np.float32)

    q = data(rows, 128)
    q1 = cube.LocalTensor(2, "L1", 131072, 16384)
    ops.prime_slots()
    cube.data_copy(q1, q.ravel(), cube.Nd2NzParams(1, rows, 128, 0, 128, 128, 1, 0))
    # Keep the same flags and physical slots across every QK -> PV -> QK.
    for cols in (64, 128, 192, 256, 320, 448, 512, 1024, 64, 512):
        p = data(rows, cols)
        k, v = data(2, cols, 128)
        first, head = 2, 5
        blocks = (cols + 127) // 128
        order = rng.permutation(blocks)
        stride = first + blocks + 3
        table = np.full(2 * stride, -1)
        table[stride + first:stride + first + blocks] = order
        pages = SimpleNamespace(get_value=lambda i: PageId(table[i]))
        missing = (cols // 64 * 13) % 64 if paged else 0
        k[cols - missing:] = v[cols - missing:] = 0

        def storage(matrix):
            if not paged:
                return np.concatenate([np.full(32 + first * 16384, np.nan, np.float32), matrix.ravel()])
            raw = np.full((blocks, 128, 128), np.nan, np.float32)
            raw.reshape(-1, 128)[:cols - missing] = matrix[:cols - missing]
            nz = np.full((blocks, 8, 8, 128, 16), np.nan, np.float32)
            nz[order, head] = raw.reshape(blocks, 128, 8, 16).transpose(0, 2, 1, 3)
            return nz.ravel()

        for pv, right, expected in ((False, k, q @ k.T), (True, v, p @ v)):
            result = np.full_like(expected, np.nan)
            ops.product(q1, p.ravel(), storage(right), result.ravel(), pages, np.zeros(8192), stride if paged else 32,
                        head, first, first * 128 + cols - missing, rows, cols, pv, paged)
            np.testing.assert_array_equal(result, expected)
    ops.drain_slots()
    assert not cube.flags
    for event, ids in cube.event_ids.items():
        assert ids == ({3, 4, 5} if event == cube.HardEvent.M_MTE1 else {3, 4})


class Address:

    def __getitem__(self, key):
        return key.start


@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("rows,prefix", [(64, 0), (192, 448), (1024, 128), (4096, 36864)])
def test_cube_vector_handshake(width, rows, prefix):
    """Trace the real task loops. Replace only transfers and math with probes."""
    cube = Cube()
    cube.PipeID = SimpleNamespace(PIPE_FIX="fix", PIPE_MTE3="write", PIPE_S="scalar")
    trace = []
    cube.cross_core_set_flag = lambda flag, mode_id, pipe: trace.append((flag, mode_id, pipe))
    cube.cross_core_wait_flag = lambda flag, mode_id, pipe: trace.append((flag, mode_id, pipe))
    cube.data_copy = lambda *args: None
    env = tile_functions(cube, (
        ("raw_prefill_tiles_opt", set()),
        ("cube_prefill", {"_run_aiv_task", "_process_aiv_tile", "_finish_aiv_task"}),
        ("cube_prefill_opt", {"_task"}),
    ))
    chunks = (rows + 127) // 128
    job = 56 * chunks - 1  # request 1, Q head 23, KV head 5
    start = prefix + (chunks - 1) * 128
    end = prefix + rows
    counts = [min(width, end - offset) for offset in range(0, end, width)]
    stride = (end + 127) // 128 + 3
    gm = Address()
    products = [[], []]

    def product(q1, prob, right, dest, pages, zeros, base, head, first, length, live, cols, pv, paged):
        assert (base, head, length, live, paged) == (stride, 5, end, end - start, True)
        assert first * 128 == len(products[pv]) * width
        products[pv].append(cols)

    def softmax(sq, mq, pq, score, prob, mask, sums, maxima, alpha, tmp, nr, cols, pitch, scale, inner, masked):
        assert score == prob and pitch == width and cols == counts[inner]
        offset = (score - inner % 2 * 128 * width) // cols
        assert 0 <= offset < offset + nr <= end - start
        for row in (0, nr - 1):
            valid = max(0, min(cols, start + offset + row + 1 - inner * width))
            limit = max(0, min(cols, mask // width + row - 127)) if masked else cols
            assert valid == limit

    env.update(product=product, _run_softmax_rows=softmax, _accumulate_partial=lambda *a: None,
               _normalize_and_store=lambda *a: None)
    env["_task"](gm, gm, gm, gm, gm, gm, gm, gm, job, rows, chunks, prefix, stride, end, False, True, width)
    assert products == [counts, counts]
    aic = trace.copy()
    for sub in range(2):
        trace.clear()
        env["_run_aiv_task"](*([gm] * 16), 0, job, rows, 128, 128**-0.5, 128, chunks, 64, sub, prefix, width, 0)
        # Replay both program orders. Block waits until the peer posts,
        # and reject a second signal on any outstanding binary flag.
        queues = [aic.copy(), trace.copy()]
        flags = set()
        while any(queues):
            advanced = False
            for queue in queues:
                if queue:
                    flag, mode, pipe = queue[0]
                    assert 0 <= flag <= 7
                    if mode == 0 and flag not in flags:
                        continue
                    if mode == 2:
                        assert pipe == ("write" if flag % 2 else "fix")
                        assert flag not in flags
                        flags.add(flag)
                    else:
                        assert mode == 0 and pipe == "scalar"
                        flags.remove(flag)
                    queue.pop(0)
                    advanced = True
            assert advanced, "Both cores waiting for the other"
        assert not flags
