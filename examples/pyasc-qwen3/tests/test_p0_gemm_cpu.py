# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute the prefill kernels' Python control flow without a device or PyAsc.

Each BF16 16x16 fractal carries its source GM index instead of 256 numbers.
Check every job's tile mapping, then trace one core through representative
jobs including the final tile. This models addresses and flags, not timing.
"""

import ast
import csv
import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
ROWS = (64, 96, 128, 192, 256, 1024, 3136, 4096, 4624)


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _module(ROOT / "tests/perf/bench_p0_gemm.py")


def _fields(*fields):
    assert all(0 <= value <= 65535 for value in fields)
    return fields


class _Buffer:

    def __init__(self, dtype=None, position=None, address=0, size=0):
        self.data = [None] * (size // 256)
        if position in ("A1", "B1"):
            assert address + size * 2 <= 512 * 1024
        else:
            assert size <= 32768

    def set_global_buffer(self, data):
        self.data = data

    def __getitem__(self, key):
        return self.data, key.start


class _Trace:
    GlobalTensor = LocalTensor = _Buffer
    static_range = range
    DataCopyParams = Nd2NzParams = LoadData2DParams = staticmethod(_fields)
    MmadParams = FixpipeParamsV220 = SimpleNamespace
    FixpipeConfig = SimpleNamespace(cfg_nz=lambda: True, cfg_row_major=lambda: False)
    QuantModes = SimpleNamespace(F322BF16=0)
    bfloat16, float32, GlobalAddress, ConstExpr = "bf16", "fp32", int, list
    TPosition = SimpleNamespace(**{p: p for p in ("A1", "B1", "A2", "B2", "CO1")})
    HardEvent = SimpleNamespace(
        **{e: e
           for e in ("M_MTE1", "MTE1_M", "M_MTE2", "MTE2_M", "MTE1_MTE2", "MTE2_MTE1", "FIX_M", "M_FIX")})
    runtime = SimpleNamespace(config=SimpleNamespace(KernelType=SimpleNamespace(AIC_ONLY=0)))

    def __init__(self, monkeypatch):
        for name, module in (("asc", self), ("asc.runtime", self.runtime), ("asc.runtime.config", self.runtime.config)):
            monkeypatch.setitem(sys.modules, name, module)
        self.opt = _module(ROOT / "kernels/gemm/prefill_opt.py")
        self.index = self.opt._tile_index
        self.opt._launch = self.launch

    @staticmethod
    def jit(fn=None, **options):
        if fn is not None:
            return fn
        assert options["insert_sync"] is False and options["auto_sync"] is False
        return lambda kernel: kernel

    def set_flag(self, event, slot):
        assert slot in ((3, 4) if event == "M_MTE1" else range(8))
        assert (event, slot) not in self.flags
        self.flags.add((event, slot))

    def wait_flag(self, event, slot):
        self.flags.remove((event, slot))

    def get_block_num(self):
        return min(self.jobs, 20)

    def get_block_idx(self):
        return (self.jobs - 1) % self.get_block_num()

    def range(self, *args):
        if len(args) == 1:
            return range(*args)
        # Consecutive jobs exercise both B2 accumulator slots on an even grid.
        return range(*args)[-2:]

    def data_copy(self, dst, src, params=None, *, count=None):
        buf, start = dst
        gm, base = src
        if count is not None:
            # count is uint32 elements. DataCopyParams uses uint16 blocks.
            params = _fields(1, count // 16, 0, 0)
        if len(params) == 8:
            nd, live, width, _, stride, pitch, gap, _ = params
            assert (nd, stride, gap) == (1, self.k, 1)
            row, channel = divmod(base, stride)
            # Give the synthetic ND source the indices of its NZ equivalent.
            base = channel * self.m + row * 16
            params = _fields(width // 16, live, self.m - live, pitch - live)
        blocks, length, skip, pad = params
        assert start % 256 == base % 256 == length % 16 == 0
        for _ in range(blocks):
            a, b, size = start // 256, base // 256, length // 16
            assert a + size <= len(buf) and b + size <= len(gm)
            buf[a:a + size] = gm[b:b + size]
            start += (length + pad) * 16
            base += (length + skip) * 16

    def load_data(self, dst, src, params):
        buf, start = dst
        data, base = src
        bank = start // 16384
        credit = ("M_MTE2", bank) if isinstance(data, range) else ("M_MTE1", 3 + bank)
        assert credit not in self.flags
        first, repeat, stride, sid, gap, transpose, mode = params
        assert not any((first, sid, gap, transpose, mode, start % 256, base % 256))
        assert 0 < repeat < 256 and start // 256 + repeat <= len(buf)
        i = base // 256
        values = data[i:i + repeat * stride:stride]
        assert len(values) == repeat
        buf[start // 256:start // 256 + repeat] = values

    def expected_operands(self, row, col, step, live, tn):
        if self.panel:
            i = (step * self.m + row) // 4
            a = list(range(i, i + live // 4))
        else:
            a = [(step * 4 + lane) * (self.m // 16) + r
                 for r in range(row // 16, (row + live) // 16)
                 for lane in range(4)]
        j = col // 256 * self.k + step * 64 + col % 256 // 16
        b = [j + lane * 16 + c for lane in range(4) for c in range(tn // 16)]
        return a, b

    def mmad(self, co, a, b, p):
        offset = 0 if isinstance(co, _Buffer) else co[1]
        step = self.steps.get(offset, 0)
        assert p.cmatrix_init_val == (step == 0) and p.k == 64
        row = self.row + (128 if self.split and offset else 0)
        assert (p.m, p.n) == (min(128 if self.split else self.tm, self.m - row), self.tn)
        assert ("FIX_M", 0 if self.split else offset // 16384) not in self.flags
        assert a[1] // 16384 == b[1] // 16384 == step % 2
        assert ("M_MTE1", 3 + step % 2) not in self.flags
        assert ("M_MTE2", step % 2) not in self.flags
        for (data, start), expected in zip((a, b), self.expected_operands(row, self.col, step, p.m, p.n)):
            assert data[start // 256:start // 256 + len(expected)] == expected
        self.steps[offset] = step + 1

    def fixpipe(self, dst, co, p, packed):
        offset = 0 if isinstance(co, _Buffer) else co[1]
        assert self.steps.pop(offset) == self.k // 64
        row = self.row + (128 if self.split and offset else 0)
        _fields(p.src_stride, p.m_size, p.n_size)
        assert p.src_stride == p.m_size == min(128 if self.split else self.tm, self.m - row)
        assert p.n_size == self.tn and packed == self.packed
        assert p.dst_stride == (self.m if packed else self.n)
        assert dst[1] == (self.col * self.m + row * 16 if packed else row * self.n + self.col)
        if not self.steps:
            self.col += self.tn

    def launch(self, kernel, x, weight, packed, tm, tn, group, *options):
        self.m, self.k = x.shape
        self.n, self.packed = weight.size(0), packed
        self.flags, self.steps = set(), {}
        self.tm, self.tn, self.panel = tm, tn, True
        self.split = kernel is self.opt.l1_reuse_pingpong_kernel
        if kernel is self.opt.l1_nd_pingpong_kernel:
            self.panel, _, chunks, siblings, retained, height, width, slots = options
            assert height == tm and tn == width * siblings
            assert retained % chunks == 0 and tm * width * slots <= 32768
            assert 64 * (tm * retained + 2 * chunks * (tm + width)) <= 262144
            self.tn = width
        m_first = kernel is self.opt.direct_prefill_v2_kernel and options[1]
        rows, cols = (self.m + tm - 1) // tm, self.n // tn
        self.jobs = rows * cols
        tiles = [self.index(j, rows, cols, group, m_first) for j in range(self.jobs)]
        assert sorted(tiles) == list(range(self.jobs))

        def track(job, *args):
            assert not self.steps
            tile = self.index(job, *args)
            assert tile == tiles[job]
            self.row, self.col = tile // cols * tm, tile % cols * tn
            return tile

        self.opt._tile_index = track
        kernel(range(self.m * self.k // 256), range(self.n * self.k // 256), None, self.m, self.n, self.k, self.packed,
               group, *options)
        assert not self.flags and not self.steps


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("projection", bench.PROJECTIONS)
def test_prefill_layout_and_credits(monkeypatch, projection, m):
    opt = _Trace(monkeypatch).opt
    n, k = bench.PROJECTIONS[projection]
    x, w = torch.empty((m, k), device="meta"), torch.empty((n, k), device="meta")
    packed = projection == "gate_up"
    opt.l1_reuse_pingpong(x, w, packed_output=packed)
    for source in ("nd", "nz", "panel"):
        if m in (64, 96, 128, 192):
            opt.verify_bucket(x, w, packed_output=packed, input_layout=source)
        for depth, reuse in ((64, 1), (256, 1), (128, 4)):
            opt.a2_prefill(x, w, packed_output=packed, input_layout=source, k_l1=depth, reuse=reuse)
    for tn, group, first in itertools.product((128, 256), (2, 4, 8), (False, True)):
        opt.direct_prefill_v2(x, w, packed_output=packed, tn=tn, group=group, m_first=first)
    for tm, tn in ((64, 128), (64, 256), (96, 256)):
        opt.direct_prefill_v2(x, w, packed_output=packed, tm=tm, tn=tn)
    for group, unroll in itertools.product((4, 0), (2, 4)):
        opt.direct_prefill_v2(x, w, packed_output=packed, group=group, unroll=unroll)
    for source, depth in itertools.product(("nd", "nz", "panel"), (64, 128, 256)):
        for group, reuse in ((4, 1), (0, 1), (0, 2), (0, 4)):
            opt.l1_nd_pingpong(x, w, packed_output=packed, input_layout=source, group=group, k_l1=depth, reuse=reuse)


def test_fast_gate_plan(monkeypatch, capsys):
    args = bench.parse_args(["--device", "0", "--fast-gate"])
    assert args.rows == (64, 128, 192, 1024, 4096)
    assert (args.warmup, args.iters, args.repeats) == (1, 3, 3)
    # Preserve real M,N for the job count filter, with tiny K and no GEMM.
    monkeypatch.setattr(bench, "PROJECTIONS", {p: (n, 16) for p, (n, _) in bench.PROJECTIONS.items()})

    def kernel(x, w, *, packed_output, input_layout="panel", **kwargs):
        assert x is not None and input_layout in ("nd", "panel", "nz")
        assert packed_output == (len(w) == 24576)
        return x

    modules = {
        "panel_projection":
        SimpleNamespace(pack_weight=lambda w, width: w),
        "pack_activation_panels":
        SimpleNamespace(pack_activation_panels=lambda x: x),
        "direct_prefill":
        SimpleNamespace(direct_prefill_baseline=kernel),
        "prefill_opt":
        SimpleNamespace(direct_prefill_v2=kernel, l1_nd_pingpong=kernel, l1_reuse_pingpong=kernel, a2_prefill=kernel,
                        verify_bucket=kernel),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"kernels.gemm.{name}", module)
    monkeypatch.setattr(bench, "_measure", lambda run, args: (None, 3.0 if run()[1] is not None else 2.0))
    monkeypatch.setattr(bench, "_check", lambda *args: 0.0)
    bench._benchmark(args, "cpu", 0)
    out, err = capsys.readouterr()
    data = list(csv.DictReader(out.splitlines()))
    assert len(data) == 160
    assert list(dict.fromkeys(
        (int(r["M"]), r["projection"]) for r in data)) == list(itertools.product(args.rows, bench.PROJECTIONS))
    for (m, proj), rows in itertools.groupby(data, lambda r: (int(r["M"]), r["projection"])):
        rows = list(rows)
        names = {r["variant"] for r in rows}
        assert len(names) == len(rows)
        assert {"direct", "pack+direct", "A", "C.panel", "C.nz", "A_nd_fast"} <= names
        assert (f"verify_m{m}" if m <= 192 else "A_k256") in names
        assert {r["output"] for r in rows} == ({"nz"} if proj == "gate_up" else {"nd"})
        for row in rows:
            assert row["vs"] == ("pack+direct" if row["input"].startswith("nd") else "direct")
        if proj == "o_proj":
            assert {"C.nd.k256", "A.nz"} <= names
            if m <= 192:
                assert f"verify_m{m}.nd" in names
        if proj in ("gate_up", "down") and m >= 1024:
            assert "C_reuse2" in names
            assert ("A_reuse4" in names) == (m == 4096 or proj == "gate_up")
    summaries = [line for line in err.splitlines() if line.startswith("M=")]
    assert [line.split()[0] for line in summaries] == [f"M={m}" for m in args.rows]
    assert all("324.000 -> 288.000 ms/36L" in line for line in summaries)
    assert bench.parse_args(["--device", "0", "--fast-gate", "--rows", "96", "3136"]).rows == [96, 3136]


@pytest.mark.parametrize("packed", (False, True))
def test_fast_gate_checks_interior_bits_and_tail(packed):
    x = torch.arange(144 * 512).view(144, 512).bfloat16()
    sample = torch.tensor([0, 255, 256, 511])
    reference = x[:, sample].float()
    direct = x.view(144, 32, 16).transpose(0, 1).contiguous().view_as(x) if packed else x
    assert bench._check(direct, None, reference, packed, 512, sample) == 0
    bad = direct.clone()
    bad.view(torch.int16)[-1, -2] ^= 1
    with pytest.raises(AssertionError):
        bench._check(bad, (direct, 0), reference, packed, 512, sample)
    bad[-1, -2] = float("nan")
    with pytest.raises(AssertionError, match="Nonfinite"):
        bench._check(bad, None, reference, packed, 512, sample)


def test_verify_bucket_graphs(monkeypatch, capsys):
    args = bench.parse_args(["--device", "0", "--verify-buckets"])
    assert args.rows == (64, 128, 192)
    assert bench.parse_args(["--device", "0", "--verify-buckets", "--rows", "96", "256"]).rows == [96, 256]
    args.rows = (64, 96, 128, 192, 256)
    monkeypatch.setattr(bench, "PROJECTIONS", {p: (32, 16) for p in bench.PROJECTIONS})
    seen = []

    def direct(x, w, *, packed_output=False, **kwargs):
        seen.append(w.data_ptr())
        y = x.repeat(1, 2)
        return y.view(len(x), 2, 16).transpose(0, 1).contiguous().view_as(y) if packed_output else y

    modules = {
        "direct_prefill": SimpleNamespace(direct_prefill=direct, o_prefill=direct,
                                          O_ND_DEPTH={64: 128, 96: 128, 128: 128}),
        "pack_activation_panels": SimpleNamespace(pack_activation_panels=lambda x: x.clone()),
        "raw_prefill_mm": SimpleNamespace(prefill_projection=lambda x, w, *args: direct(x, w)),
        "tile_plans": SimpleNamespace(PLANS={(32, 16): (0, 0, 0, (128, 128, 128))}),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"kernels.gemm.{name}", module)

    def measure(run, args):
        seen.clear()
        results, scratch = run()
        if len(results) == 36:
            assert not seen and not scratch
            return results, 0.125
        assert len(set(seen)) == len(results) == 144
        return results, 20.0 + len(scratch) / 36

    monkeypatch.setattr(bench, "_measure", measure)
    bench._verify_buckets(args, "cpu", 0)
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert len(rows) == 6 * len(args.rows)
    for r in rows:
        if r["variant"] == "pack":
            assert r["ms/36L"] == "0.1250" and not r["speedup_pct"]
        elif r["variant"] == "opt":
            # o_prefill handles its own pack, so the mock returns no external scratch.
            assert r["o_input"] == ("nd+pack" if r["M"] in ("192", "256") else "nd")
            assert float(r["saved_vs_baseline_ms"]) == (0 if r["M"] in ("64", "96") else 1)
        else:
            assert float(r["ms/36L"]) == (21 if r["o_input"] == "nd+pack" else 20)


@pytest.mark.parametrize("panels,nz", [(False, False), (True, False), (True, True)])
def test_cold_totals_visit_each_weight_once(monkeypatch, panels, nz):
    monkeypatch.setitem(sys.modules, "bench_p0_gemm", bench)
    cold = _module(ROOT / "tests/perf/bench_p0_cold.py")
    weights = {p: [torch.empty(16, 16) for _ in range(36)] for p in cold.PROJECTIONS}
    seen, layouts = [], []

    def record(x, w, *, packed_input=False, packed_output=False):
        seen.append((w.data_ptr(), packed_input, packed_output))
        return x

    def time(run, args):
        seen.clear()
        result = run()
        assert len(result) == 4
        assert [s[0] for s in seen] == [weights[p][i].data_ptr() for i in range(36) for p in cold.PROJECTIONS]
        assert [s[2] for s in seen] == [False, False, panels, False] * 36
        assert [s[1] for s in seen] == [False, len(layouts) == 2, False, False] * 36
        return result, [1.]

    modules = {
        "direct_prefill":
        SimpleNamespace(direct_prefill=record, direct_prefill_baseline=record),
        "pack_activation_panels":
        SimpleNamespace(pack_activation_panels=lambda x: x.clone()),
        "serving_tiles":
        SimpleNamespace(projection=record, uses_direct_prefill=lambda m: panels, uses_nz_attention=lambda m: nz),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"kernels.gemm.{name}", module)
    monkeypatch.setattr(cold, "_time", time)
    monkeypatch.setattr(cold, "_report", lambda args, m, p, layout, *a, **kw: layouts.append(layout))
    cold._totals(None, 64, weights)
    assert layouts == ["nd"] + ["panel"] * panels + ["nz"] * nz


def _load_gemm(monkeypatch, name):
    path = ROOT / "kernels/gemm" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"kernels.gemm.{name}", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", [None, "a", "c_panel", "opt"])
def test_production_dispatch(monkeypatch, mode):
    monkeypatch.syspath_prepend(str(ROOT))
    trace = _Trace(monkeypatch)
    trace.jit = lambda **kw: lambda f: f
    monkeypatch.delenv("PYASC_FFN_L0_SUBTILE_PIPE", raising=False)
    if mode is None:
        monkeypatch.delenv("PYASC_PREFILL_GEMM", raising=False)
    else:
        monkeypatch.setenv("PYASC_PREFILL_GEMM", mode)

    def record(name):
        return lambda *a, **kw: (name, kw)

    modules = {
        "prefill_opt":
        SimpleNamespace(l1_reuse_pingpong=record("A"), l1_nd_pingpong=record("C"), verify_bucket=record("verify"),
                        a2_prefill=record("A2")),
        "pack_activation_panels":
        SimpleNamespace(pack_activation_panels=lambda x: x),
        "raw_prefill_mm":
        SimpleNamespace(prefill_projection=record("raw")),
        "raw_decode":
        SimpleNamespace(direct=record("decode")),
        "decode_gemv":
        SimpleNamespace(decode_matmul=record("decode"), panel_down_partitions=record("decode")),
        "macro":
        SimpleNamespace(macro=record("macro")),
        "pack_cube":
        SimpleNamespace(pack_zz=record("zz")),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"kernels.gemm.{name}", module)
    direct = _load_gemm(monkeypatch, "direct_prefill")
    direct.direct_prefill_baseline = record("baseline")
    serving = _load_gemm(monkeypatch, "serving_tiles")
    monkeypatch.setattr(serving, "PREFILL_ATTN", "baseline")
    assert direct.PREFILL_GEMM == (mode or "baseline")
    # Pin the production layouts, including the shared full-tile plans.
    panel_depths = {
        (6144, 4096): (128, 128, 128, 256, 64, 256, 256, 256),
        (4096, 4096): (0, 0, 0, 0, 0, 256, 256, 256),
        (24576, 4096): (128, 128, 64, 256, 256, 256, 256, 256),
        (4096, 12288): (128, 0, 0, 64, 64, 256, 256, 256),
    }
    for n, k in (*bench.PROJECTIONS.values(), (12288, 4096)):
        assert serving.weight_panel(n, k) == 256
        weight = torch.empty(n, k, device="meta")
        for m in (*range(1, 64), 65, 80, 97, 127, 129, 193, 3135, 3137, 8208):
            x = torch.empty(m, k, device="meta")
            assert not serving.uses_direct_prefill(m)
            if m < 128 or m % 16:
                assert serving.projection(x, weight)[0] == ("decode" if m <= 32 else "raw")
            if not m % 16:
                assert direct.direct_prefill(x, weight)[0] == "baseline"
        full_tiles = (1152, 2048, 3072, 4608, 8192)
        for m in (*ROWS, 144, 512, 1088, *full_tiles):
            x = torch.empty(m, k, device="meta")
            assert serving.uses_direct_prefill(m) == (m >= 128 or mode is not None)
            packed = n == 24576
            which, opts = direct.direct_prefill(x, weight, packed_output=packed)
            expected = {None: "baseline", "a": "A", "c_panel": "C"}.get(mode)
            if mode == "opt":
                depths = dict(zip(ROWS, panel_depths.get((n, k), ())))
                plan = 4096 if m in full_tiles else m
                depth = depths.get(plan, 0)
                expected = "baseline"
                if depth:
                    expected = "A2" if n == 6144 and m <= 128 else "C"
                    assert opts["k_l1"] == depth
                    if expected == "C":
                        assert opts["input_layout"] == "panel"
                        groups = {(6144, 4096, 4096): 8, (4096, 12288, 192): 0, (4096, 12288, 256): 0,
                                  (4096, 12288, 3136): 8, (4096, 12288, 4096): 8}
                        assert opts["group"] == groups.get((n, k, plan), 4)
                assert direct.direct_prefill(x, weight, packed_output=not packed)[0] == "baseline"
            assert (which, opts["packed_output"]) == (expected, packed)
            if n == k == 4096:
                which, opts = serving.projection(x, weight)
                if mode == "opt":
                    if m in (64, 96, 128, 1024, 3136, 4096, *full_tiles):
                        assert (which, opts) == ("C", dict(input_layout="nd", k_l1=128 if m <= 128 else 256))
                    elif m in (192, 256):
                        assert which == {192: "verify", 256: "A2"}[m]
                        assert opts.get("input_layout", "panel") == "panel"
                    else:
                        assert which == "baseline"
                else:
                    assert which == ("raw" if m < 128 and not mode else expected)
                assert serving.uses_nz_attention(m) == (mode == "opt" and m in (1024, 3136))
                if mode in ("a", "c_panel"):
                    which, opts = serving.projection(x, weight, packed_input=True)
                    assert (which, opts["input_layout"]) == ("A2" if mode == "a" else "C", "nz")
                elif serving.uses_nz_attention(m):
                    assert serving.projection(x, weight,
                                              packed_input=True) == ("C",
                                                                     dict(input_layout="nz",
                                                                          k_l1=64 if m == 1024 else 256))
                else:
                    assert serving.projection(x, weight, packed_input=True)[0] == "raw"
    for n, k in ((6144, 1024), (1024, 2048), (1024, 3072), (151936, 4096)):
        assert (n, k) not in direct.PANEL_SHAPES
    serving.FFN_L0_SUBTILE_PIPE = 1
    assert not any(serving.uses_direct_prefill(m) for m in ROWS)
    assert not any(serving.uses_nz_attention(m) for m in ROWS)
    monkeypatch.setenv("PYASC_PREFILL_GEMM", "unknown")
    with pytest.raises(ValueError, match="PYASC_PREFILL_GEMM"):
        _load_gemm(monkeypatch, "direct_prefill")


def test_manual_cube_events_and_mix_pipe():
    for path in (ROOT / "kernels").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and ast.unparse(node.args[0]) == "asc.HardEvent.M_MTE1":
                assert ast.unparse(node.args[1]) in {"3", "4", "5", "3 + slot", "3 + bank", "3 + half",
                                                     "4 - half"}, path
            if isinstance(node, ast.FunctionDef) and "MIX_AIC" in ast.unparse(node.decorator_list):
                aiv = [
                    n for n in ast.walk(node) if isinstance(n, ast.If) and ast.unparse(n.test) == "asc.ascend_is_aiv()"
                ]
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and ast.unparse(call.func) == "asc.TPipe":
                        assert any(call in ast.walk(branch) for branch in aiv), path


def test_attention_store_matches_o_input(monkeypatch):
    """Trace the AIV epilogue with one integer per 16-channel BF16 block."""
    trace = _Trace(monkeypatch)
    trace.jit = lambda fn=None, **kw: fn or (lambda f: f)
    trace.runtime = SimpleNamespace(config=SimpleNamespace(KernelType=SimpleNamespace(MIX_AIC_1_2=1, AIV_ONLY=2)))
    monkeypatch.setitem(sys.modules, "asc.runtime", trace.runtime)
    monkeypatch.setitem(sys.modules, "asc.runtime.config", trace.runtime.config)
    monkeypatch.setitem(sys.modules, "kernels.attention.raw_prefill_tiles", SimpleNamespace(product=None, online=None))
    path = ROOT / "kernels/attention/cube_prefill.py"
    spec = importlib.util.spec_from_file_location("kernels.attention.cube_prefill", path)
    attention = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attention)

    class Blocks(list):

        def reinterpret_cast(self, dtype):
            return self

    def copy(dst, src, mask, repeats, order):
        for i in range(repeats):
            for j in range(mask // 16):
                dst[i * order.dst_repeat_size + j * order.dst_stride] = src[i * order.src_repeat_size +
                                                                            j * order.src_stride]

    def store(dst, src, params):
        _, start = dst
        count, size, skip, gap = params
        assert start % 16 == 0
        for i in range(count):
            for j in range(size):
                idx = start // 16 + i * (size + gap) + j
                assert idx not in written
                written[idx] = src[i * (size + skip) + j]

    trace.PipeID = SimpleNamespace(PIPE_V=0)
    trace.HardEvent = SimpleNamespace(V_MTE3="V_MTE3", MTE3_V="MTE3_V")
    trace.RoundMode = SimpleNamespace(CAST_RINT=0)
    trace.float16 = "fp16"
    trace.CopyRepeatParams = SimpleNamespace
    trace.BinaryRepeatParams = trace.pipe_barrier = trace.div = trace.cast = lambda *a, **kw: None
    trace.copy, trace.data_copy, trace.flags = copy, store, set()
    for m in (64, 128, 192, 3136, 4096):
        for nz in (False, True):
            for live in (32, 64):
                for head in (0, 31):
                    row = m - live
                    tile = Blocks(range(live * 8))
                    written = {}
                    attention._normalize_and_store(SimpleNamespace(get=lambda dtype: tile), None, Blocks([None] * 512),
                                                   _Buffer(), row, head, live, 128, m if nz else 0)
                    assert not trace.flags
                    expected = {}
                    for i, j in itertools.product(range(live), range(8)):
                        lane = head * 8 + j
                        idx = lane * m + row + i if nz else (row + i) * 256 + lane
                        expected[idx] = i * 8 + j
                    assert written == expected


@pytest.mark.parametrize("attention", ["baseline", "paged_v2"])
def test_only_full_dense_attention_can_publish_nz(monkeypatch, attention):
    calls = []

    def chunk(*args, **kwargs):
        calls.append(kwargs["nz_output"])

    # Exercise the real scheduler branch without vLLM or accelerator imports.
    modules = {
        "vllm.forward_context": SimpleNamespace(get_forward_context=None),
        "vllm_ascend": SimpleNamespace(ops=None),
        "vllm_ascend.ops": SimpleNamespace(),
        "vllm_ascend.attention.attention_v1": SimpleNamespace(AscendAttentionBackend=object),
        "kernels.attention.decode_paged_attn": SimpleNamespace(paged_attention=None),
        "kernels.attention.flash_verify": SimpleNamespace(flash_decode=None, flash_verify=None),
        "kernels.attention.split_decode": SimpleNamespace(split_decode=None),
        "kernels.norm_rope.fused_qknorm_rope_kv": SimpleNamespace(prepare_qkv=None),
        "models.qwen3_8b.decode_fwd": SimpleNamespace(cube_splits=None, decode_attention=None),
        "models.qwen3_8b.prefill_fwd": SimpleNamespace(prefill_chunk=chunk),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    module = _module(ROOT / "adapters/vllm_plugin/attention_backend.py")
    module.PREFILL_ATTN = attention
    backend = module.PyAscAttentionBackend
    cache = torch.empty(2, 1, 16, 8, 128, device="meta")
    dense = attention == "baseline"
    for counts, prefix, pad, enabled, expected in [
        ([64], 0, 0, False, [False]),
        ([64, 64], 64, 0, True, [dense]),
        ([3136], 36864, 0, True, [dense]),
        ([64], 0, 64, True, [False]),
        ([64, 128], 0, 0, True, [False, False]),
        ([64], 1, 0, True, [False]),
        ([96, 96], 0, 0, True, [False]),
        ([1024], 0, 0, True, [dense]),
    ]:
        calls.clear()
        rows = sum(counts)
        data = torch.empty(rows + pad, 4096, device="meta")
        slots = torch.empty(rows, device="meta")
        meta = SimpleNamespace(num_actual_tokens=rows, slot_mapping=slots, max_query_len=max(counts),
                               num_prefills=len(counts), actual_seq_lengths_q=list(itertools.accumulate(counts)),
                               seq_lens_list=[c + prefix for c in counts], block_tables=slots)
        nz = backend.forward_packed(data, slots, None, None, None, cache, meta, data, allow_nz=enabled)
        assert calls == expected and bool(nz) == any(expected)
