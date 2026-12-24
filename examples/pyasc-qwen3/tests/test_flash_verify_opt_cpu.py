# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute the verify schedule, DMA layouts and merge on CPU without importing PyAsc or torch_npu."""

import ast
from collections import Counter
import ctypes
from dataclasses import dataclass, replace
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

SAMPLE = Path(__file__).resolve().parents[1]
KERNELS = SAMPLE / "kernels/attention"
OPT = KERNELS / "flash_verify_opt.py"


def load_python(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_python(SAMPLE / "tests/perf/bench_p5_flash_verify.py")
step = load_python(SAMPLE / "models/qwen3_8b/decode_step.py")


class Scalar(int):

    def cast(self, dtype):
        return int(self)


class Global:

    def __init__(self, x=None):
        if x is not None:
            self.set_global_buffer(x)

    def set_global_buffer(self, x):
        # Device pointers preserve holes between non-contiguous table rows.
        span = 1 + sum((n - 1) * step for n, step in zip(x.shape, x.stride()))
        self.x = x.as_strided((span, ), (1, ))

    def get_value(self, i):
        return Scalar(self.x[i])

    def __getitem__(self, index):
        return self.x[index]


def copy(dst, src, params=None, count=None):
    if params is None:
        dst[:count].copy_(src[:count])
    elif len(params) == 8:
        _, rows, width, _, pitch, aligned, _, _ = params
        nz = dst.as_strided((width // 16, rows, 16), (aligned * 16, 16, 1))
        nz.copy_(src.as_strided(nz.shape, (16, pitch, 1)))
    else:
        n, blocks, gap, jump = params
        unit = 32 // src.element_size()
        shape = n, blocks * unit
        dst.as_strided(shape, ((blocks + jump) * unit, 1)).copy_(src.as_strided(shape, ((blocks + gap) * unit, 1)))


def load_data(dst, src, params):
    _, n, step, _, _, transpose, _ = params
    fractals = src.as_strided((n, 16, 16), (step * 256, 16, 1))
    dst[:n * 256].view(n, 16, 16).copy_(fractals.transpose(1, 2) if transpose else fractals)


def matrix(c, a, b, params):
    m, n, k = params["m"], params["n"], params["k"]
    kf = (k + 15) // 16
    x = a[:m * kf * 16].view(m // 16, kf, 16, 16).transpose(1, 2).reshape(m, -1)
    y = b[:n * kf * 16].view(kf, n // 16, 16, 16).permute(1, 2, 0, 3).reshape(n, -1)
    dst = c[:m * n].view(m, n)
    product = x[:, :k].float() @ y[:, :k].float().T
    if params["cmatrix_init_val"]:
        dst.copy_(product)
    else:
        dst.add_(product)


def fixpipe(dst, src, params, config):
    m, n = params["m_size"], params["n_size"]
    dst.as_strided((m, n), (params["dst_stride"], 1)).copy_(src[:m * n].view(m, n))


def duplicate(dst, value, mask=None, rows=None, stride=None, pitch=None, count=None):
    if count is not None:
        dst[:count].fill_(value)
    else:
        assert stride == 1
        for r in range(rows):
            if isinstance(mask, list):
                assert mask[1] == 0
                for lane in range(8):
                    if mask[0] & (1 << lane):
                        dst[r * pitch * 8 + lane] = value
            else:
                dst[r * pitch * 8:r * pitch * 8 + mask].fill_(value)


def binary(fn):

    def apply(dst, x, y, mask=None, rows=None, params=None, count=None):
        if count is not None:
            dst[:count].copy_(fn(x[:count], y[:count]))
        else:
            # 8 repeated FP32 lanes in a broadcast operand.
            def view(buf, operand):
                return buf.as_strided((rows, mask // 8, 8), (params[operand + 3] * 8, params[operand] * 8, 1))

            view(dst, 0).copy_(fn(view(x, 1), view(y, 2)))

    return apply


def adds(dst, src, scalar, mask=None, rows=None, params=None, count=None):
    if count is not None:
        dst[:count].copy_(src[:count] + scalar)
    else:
        dst.as_strided((rows, mask),
                       (params[2] * 8, 1)).copy_(src.as_strided((rows, mask), (params[3] * 8, 1)) + scalar)


def block_reduce(op):

    def reduce(dst, src, repeats, mask, dst_stride, block_stride, src_stride):
        assert (mask, dst_stride, block_stride, src_stride) == (64, 1, 1, 8)
        dst[:repeats * 8].copy_(op(src[:repeats * 64].view(-1, 8), 1))

    return reduce


def whole_reduce(op):

    def reduce(dst, src, mask, repeat_time, dst_rep_stride, src_blk_stride, src_rep_stride, **kwargs):
        assert dst_rep_stride == src_blk_stride == 1
        dst[:repeat_time].copy_(op(src.as_strided((repeat_time, mask), (src_rep_stride * 8, 1)), 1))

    return reduce


class Names:

    def __getattr__(self, name):
        return name


class Cpu:
    """Synchronous CPU primitives. Yield only at a cross-core wait, checking every event credit."""

    int32, float16, float32, bfloat16 = torch.int32, torch.float16, torch.float32, torch.bfloat16
    HardEvent = PipeID = TPosition = RoundMode = ReduceOrder = Names()
    GlobalTensor = Global
    ConstExpr = dict
    GlobalAddress = object
    range = static_range = range
    array = staticmethod(lambda dtype, n: [None] * n)
    LocalTensor = staticmethod(lambda dtype, pos, start, n: torch.full((n, ), torch.nan, dtype=dtype))
    Nd2NzParams = LoadData2DParams = BinaryRepeatParams = DataCopyParams = staticmethod(lambda *args: args)
    UnaryRepeatParams = BrcbRepeatParams = BinaryRepeatParams
    MmadParams = FixpipeParamsV220 = dict
    FixpipeConfig = SimpleNamespace(cfg_row_major=lambda: None)
    data_copy, duplicate, load_data = staticmethod(copy), staticmethod(duplicate), staticmethod(load_data)
    fixpipe, mmad = staticmethod(fixpipe), staticmethod(matrix)
    pipe_barrier = staticmethod(lambda pipe: None)
    TPipe = staticmethod(lambda: SimpleNamespace(init_buffer=lambda buf, size: None))
    TBuf = staticmethod(lambda pos: Cpu.buffer(136))
    add, mul, div = staticmethod(binary(torch.add)), staticmethod(binary(torch.mul)), staticmethod(binary(torch.div))
    max, sub = staticmethod(binary(torch.maximum)), staticmethod(binary(torch.sub))
    maxs = staticmethod(lambda d, x, v, count: d[:count].copy_(x[:count].clamp_min(v)))
    adds = staticmethod(adds)
    muls = staticmethod(lambda d, x, v, count: d[:count].copy_(x[:count] * v))
    block_reduce_max, block_reduce_sum = staticmethod(block_reduce(torch.amax)), staticmethod(block_reduce(torch.sum))
    whole_reduce_max, whole_reduce_sum = staticmethod(whole_reduce(torch.amax)), staticmethod(whole_reduce(torch.sum))
    brcb = staticmethod(lambda d, x, n, params: d[:64 * n].view(8 * n, 8).copy_(x[:8 * n, None]))
    exp = staticmethod(lambda d, x, count: d[:count].copy_(x[:count].exp()))
    cast = staticmethod(lambda d, x, mode, count: d[:count].copy_(x[:count]))

    @staticmethod
    def buffer(kib):
        memory = torch.full((kib * 256, ), torch.nan)
        return SimpleNamespace(get=memory.view)

    def get_block_idx(self):
        return self.lane

    def get_sub_block_idx(self):
        return Scalar(self.lane - 1)

    def set_flag(self, kind, index):
        key = self.lane, kind, index
        assert key not in self.events
        self.events.add(key)

    def wait_flag(self, kind, index):
        self.events.remove((self.lane, kind, index))

    def cross_core_set_flag(self, flag, mode_id, pipe):
        assert mode_id == 2
        for target in ((1, 2) if self.lane == 0 else (0, )):
            self.credits[target, flag] += 1

    def cross_core_wait_flag(self, flag, mode_id, pipe):
        assert mode_id == 0
        return flag

    def drive(self, workers):
        self.credits = Counter()
        waiting = [None] * 3
        while workers:
            progress = False
            for lane, worker in list(workers.items()):
                self.lane = lane
                need = 2 if lane == 0 else 1
                key = lane, waiting[lane]
                if waiting[lane] is not None:
                    if self.credits[key] < need:
                        continue
                    self.credits[key] -= need
                waiting[lane] = next(worker, None)
                if waiting[lane] is None:
                    del workers[lane]
                progress = True
            assert progress, f"cross-core deadlock {waiting}"
        assert not self.events and not +self.credits


def make_cpu_kernel():
    # Load the actual Python bodies, without importing device runtimes or changing global module imports.
    cpu = Cpu()
    cpu.events = set()
    ns = dict(asc=cpu, torch=torch, ctypes=ctypes, dataclass=dataclass, os=os, __name__=__name__,
              __package__="kernels.attention")
    for filename in ("../vector_reduce.py", "cube_decode.py", "flash_verify.py", OPT.name):
        path = KERNELS / filename
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef, ast.ClassDef))]
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef):
                fn.decorator_list = []
                for node in ast.walk(fn):
                    if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                            and ast.unparse(node.value.func) == "asc.cross_core_wait_flag"):
                        node.value = ast.Yield(node.value)
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), ns)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "reinterpret_cast", torch.Tensor.view, raising=False)
        patch.setattr(torch.Tensor, "get_value", lambda x, i: x[i].item(), raising=False)
        yield SimpleNamespace(**ns)
    torch.set_num_threads(threads)


kernel = pytest.fixture(scope="module")(make_cpu_kernel)


def run(kernel, layer, metadata, scratch, *, scheduled=True):
    q, key, value = layer
    table, slots, positions, groups = metadata
    grouped = groups is not None
    desc = Global(groups[1:]) if grouped else Global(slots)
    slots, positions = Global(slots), Global(positions)
    out = torch.full_like(q, torch.nan)
    cpu = kernel.asc
    splits, tail = scratch.splits, scratch.tail_only
    live = kernel._live_heads(Global(groups[0]), len(q)) if grouped else len(q) * 8
    direct = live // 20 * 20 if tail else 0
    jobs = int(groups[0, 0]) * 8 if grouped else live
    chunk_pages = scratch.chunk_pages
    if not chunk_pages:
        jobs += (live - direct) * (splits - 1)
    for core in range(20 if chunk_pages else min(20, jobs)):
        shared = [x[core].view(-1) for x in (scratch.scores, scratch.probs, scratch.partial)]
        workers = {
            0:
            kernel._cube(q, key, value, table, slots, positions, desc, *shared, core, direct, live, jobs,
                         table.stride(0), splits, scheduled, scratch.tile_pages, chunk_pages, grouped)
        }
        for lane in (1, 2):
            workers[lane] = kernel._vector(cpu.buffer(144), slots, positions, desc, *shared, scratch.state.view(-1),
                                           out.view(-1), core, direct, live, jobs, splits, tail, scheduled,
                                           scratch.tile_pages, chunk_pages, grouped)
        cpu.drive(workers)
    if splits > 1:
        for lane in range(40):
            cpu.lane = lane
            if chunk_pages:
                desc, meta = (groups[1:], groups[0]) if grouped else (metadata[1], metadata[1])
                kernel.merge_chunks_kernel(scratch.state, out, desc, meta, metadata[1], metadata[2], len(q), splits,
                                           chunk_pages, scheduled, grouped)
            else:
                kernel.merge_verify_kernel(scratch.state, out, groups[1:], groups[0], len(q), splits, tail)
        assert not cpu.events
    return out.float()


def mixed(counts, ends, bucket, seed=123):
    rng = torch.Generator().manual_seed(seed)
    cols = (max(ends) + 127) // 128
    # Non-contiguous page-table rows, including a poison stride column.
    table = torch.full((len(counts), cols + 1), -1, dtype=torch.int32)
    for i in range(len(counts)):
        table[i, :cols] = torch.randperm(cols, generator=rng)
    positions = torch.full((bucket, ), 99999, dtype=torch.int64)
    slots = torch.full_like(positions, -1)
    groups = torch.zeros((bucket + 1, 4), dtype=torch.int32)
    start = 0
    for owner, (n, end) in enumerate(zip(counts, ends)):
        positions[start:start + n] = torch.arange(end - n, end)
        slots[start:start + n] = 0
        groups[1 + owner] = torch.tensor([owner, start, n, 0])
        start += n
    for i, p in enumerate(range(start, bucket, 16), len(counts) + 1):
        groups[i] = torch.tensor([0, p, min(bucket - p, 16), 0])
    groups[0] = torch.tensor([len(counts) + (bucket - start + 15) // 16, start, 1, 0])

    def data(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.bfloat16)

    layer = data(bucket, 32, 128), data(cols, 8, 8, 128, 16), data(cols, 8, 8, 128, 16)
    return layer, (table[:, :cols], slots, positions, groups)


@pytest.mark.parametrize("counts,ends,bucket,splits,tail", [
    ([8], [1024], 8, 5, True),
    ([1], [40960], 1, 5, False),
    ([7], [40953], 8, 4, False),
    ([16], [4097], 16, 2, False),
    ([1, 3, 5, 7, 8, 9, 13, 15], [1, 129, 254, 513, 1025, 2049, 4093, 4096], 64, 5, True),
    ([16] * 8, [4096] * 8, 128, 5, True),
    ([8] * 8, [4096] * 8, 64, 1, False),
    (list(range(1, 17)), [128 * i + (i % 3) for i in range(1, 17)], 192, 5, False),
    ([5] * 32, [1024] * 32, 192, 1, False),
    ([6] * 32, [1024] * 32, 192, 1, False),
])
def test_pipeline_vs_fp32(kernel, counts, ends, bucket, splits, tail):
    layer, meta = mixed(counts, ends, bucket)
    scratch = kernel.allocate_workspace(bucket, "cpu", splits=splits, tail_only=tail)
    actual = run(kernel, layer, meta, scratch)
    expected = bench.reference(layer, meta)
    assert not actual[sum(counts):].count_nonzero()
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.012)


def test_exact_tile_boundaries(kernel):
    counts = [3, 7, 16, 9, 1, 5]
    layer, metadata = mixed(counts, [961, 975, 1024, 2048, 2049, 4097], 48)
    scratch = kernel.allocate_workspace(48, "cpu", tile_pages=8)
    actual = run(kernel, layer, metadata, scratch)
    torch.testing.assert_close(actual, bench.reference(layer, metadata), rtol=0.015, atol=0.012)


def test_auto_uses_graph_capacity(kernel, monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels.attention.flash_verify_opt", kernel)
    narrow = step.prepare_verify_workspace(8, "cpu", "auto", max_pages=8)
    wide = step.prepare_verify_workspace(8, "cpu", "auto", max_pages=320)
    assert narrow.splits == 1 and wide.splits == 2
    assert narrow.tile_pages == wide.tile_pages == 4


def test_bf16_delta():
    x = torch.tensor([[0, -32768, 1, -32767, 128, 1000]], dtype=torch.int16).view(torch.bfloat16)
    y = torch.tensor([[-32768, -32767, -32767, -32766, 127, 0]], dtype=torch.int16).view(torch.bfloat16)
    result = bench.bf16_delta(x, y, 5)
    assert result["elements"] == result["unequal_bits"] == 5
    assert result["max_ulp"] == 2 and result["beyond_one_ulp"] == 1


@pytest.mark.parametrize("splits,tail", [(1, False), (2, False), (4, False), (5, False), (5, True)])
def test_reuse_buffers_empty_splits_and_padding(kernel, splits, tail):
    scratch = kernel.allocate_workspace(128, "cpu", splits=splits, tail_only=tail)
    for counts in ([11, 5, 13, 16, 8, 12, 3, 9], [1], [3, 9, 1, 2, 11]):
        ends = [129, 515, 127, 17, 508, 513, 1793, 1281][:len(counts)]
        layer, meta = mixed(counts, ends, 128)
        # Invalid slots inside a live descriptor, plus separate padding groups.
        meta[1][0] = -1
        actual = run(kernel, layer, meta, scratch)
        torch.testing.assert_close(actual, bench.reference(layer, meta), rtol=0.015, atol=0.012)
        assert not actual[meta[1] < 0].count_nonzero()


def test_warmup_and_changed_replay(kernel):
    shape = bench.CASES["c8_4096_b64"]
    scratch = kernel.allocate_workspace(64, "cpu", splits=5, tail_only=True)
    layer, _ = mixed([8] * 8, [4096] * 8, 64)
    # Each owner gets disjoint pages, as in the benchmark.
    q, k, v = layer
    layer = q, k.repeat(8, 1, 1, 1, 1), v.repeat(8, 1, 1, 1, 1)
    metadata = bench.layout(*shape)
    table, slots, pos, groups = metadata
    table.fill_(-1)
    slots.fill_(-1)
    pos.zero_()
    groups[0] = torch.tensor([4, 0, 1, 0])
    for i in range(4):
        groups[i + 1] = torch.tensor([0, i * 16, 16, 0])
    assert not run(kernel, layer, metadata, scratch).count_nonzero()
    for changed in (False, True):
        for dst, src in zip(metadata, bench.layout(*shape, changed=changed)):
            dst.copy_(src)
        got = run(kernel, layer, metadata, scratch)
        torch.testing.assert_close(got, bench.reference(layer, metadata), rtol=0.015, atol=0.012)


@pytest.mark.parametrize("splits", [2, 4, 5])
def test_partition_and_merge_fp32(kernel, splits):
    # Unquantized reference checks algebra independently of the BF16 probability round trip.
    rng = torch.Generator().manual_seed(42)
    for n in [1, 127, 128, 129, 509, 1025, 4096, 40960]:
        scores = torch.randn(n, generator=rng) * 5
        values = torch.randn(n, 16, generator=rng)
        parts = []
        visits = []
        for job in range(splits):
            info = [None] * 9
            kernel._job(info, job, 0, 8, Global(torch.tensor([0, 0, 1, 0])), Global(torch.tensor([n - 1])),
                        Global(torch.tensor([0])), splits, True)
            a, b = info[7] * 128, min(info[8] * 128, n)
            visits.extend(range(a, b))
            if a < b:
                m = scores[a:b].max()
                p = (scores[a:b] - m).exp()
                parts.append((m, p.sum(), p @ values[a:b]))
        assert visits == list(range(n))
        m, denom, acc = map(torch.stack, zip(*parts))
        w = (m - m.max()).exp()
        torch.testing.assert_close((w @ acc) / (w @ denom), scores.softmax(0) @ values, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("batch,pages,splits,tail,jobs,peak", [
    (1, 8, 5, True, 40, 4),
    (1, 32, 5, True, 40, 13),
    (8, 32, 5, True, 80, 103),
    (8, 32, 5, False, 320, 103),
    (8, 32, 1, False, 64, 128),
    (32, 8, 1, False, 256, 104),
])
def test_wave_balance_and_single_visit(kernel, batch, pages, splits, tail, jobs, peak):
    _, slots, pos, groups = bench.layout(batch, 1, pages * 128, batch)
    live = batch * 8
    direct = live // 20 * 20 if tail else 0
    assert jobs == direct + (live - direct) * splits
    visits, work = Counter(), Counter()
    for job in range(jobs):
        info = [None] * 9
        kernel._job(info, job, direct, live, Global(groups[1:]), Global(pos), Global(slots), splits, True)
        for page in range(info[7], info[8]):
            visits[info[0], page] += 1
            work[job % 20] += 1
    assert len(visits) == live * pages and set(visits.values()) == {1}
    assert max(work.values()) == peak


@pytest.mark.parametrize("mode,bucket,splits,tail", [
    ("v2", 64, 1, False),
    ("v2_splitk", 8, 5, False),
    ("auto", 128, 5, True),
    ("auto", 192, 1, False),
    ("auto", 8, 2, False),
])
def test_capture_contract(kernel, monkeypatch, mode, bucket, splits, tail):
    monkeypatch.setitem(sys.modules, "kernels.attention.flash_verify_opt", kernel)
    monkeypatch.setenv("PYASC_FLASH_VERIFY", mode)
    scratch = step.prepare_verify_workspace(bucket, "cpu", step.verify_mode())
    assert (scratch.splits, scratch.tail_only) == (splits, tail)
    assert scratch.scores.shape == scratch.probs.shape == (20, 2, 64, 1024 if mode == "v2" else 512)
    assert scratch.partial.shape == (20, 2, 64, 128)
    if splits > 1:
        assert scratch.state.shape == (splits, 1024 if tail else bucket * 32, 144)
    else:
        assert scratch.state is scratch.partial
    layer, metadata = mixed([1], [1], bucket)
    table, slots, positions, groups = metadata
    output = torch.empty_like(layer[0])
    args = (*layer, table, slots, positions, groups[1:], groups[0])
    with pytest.raises(ValueError, match="Workspace"):
        kernel.flash_verify_opt(*args, output=output, scratch=replace(scratch, partial=scratch.partial[:1]))
    launches = []

    class Launch:

        def __getitem__(self, setting):
            return lambda *args: launches.append((setting[0], args))

    npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    for key in ("flash_verify_opt_kernel", "merge_verify_kernel"):
        monkeypatch.setitem(kernel.flash_verify_opt.__globals__, key, Launch())
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("allocation in dispatch"))
    assert step.verify_attention(*args, output=output, scratch=scratch) is output
    assert [x[0] for x in launches] == ([20, 40] if splits > 1 else [20])
    assert all(x is y for x, y in zip(launches[0][1], args))


def test_default_and_bad_modes(monkeypatch):
    monkeypatch.delenv("PYASC_FLASH_VERIFY", raising=False)
    assert step.prepare_verify_workspace(8, "cpu", step.verify_mode()) is None
    monkeypatch.setenv("PYASC_FLASH_VERIFY", "typo")
    with pytest.raises(ValueError, match="PYASC_FLASH_VERIFY"):
        step.verify_mode()


def test_hardware_and_capture_audit():
    for path in (KERNELS / "flash_verify.py", OPT):
        tree = ast.parse(path.read_text(encoding="utf8"))
        ids = Counter()
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            op = ast.unparse(call.func)
            if op in ("asc.set_flag", "asc.wait_flag") and ast.unparse(call.args[0]) == "asc.HardEvent.M_MTE1":
                index = ast.unparse(call.args[1])
                assert index in {"3 + bank", "3 + slot", "3", "4", "5"}
                ids[op] += 1
        assert ids["asc.set_flag"] == ids["asc.wait_flag"] > 0
    source = ast.unparse(tree)
    assert "PIPE_ALL" not in source and "sync_all" not in source
    mixed_kernel = next(fn for fn in tree.body if getattr(fn, "name", None) == "flash_verify_opt_kernel")
    aiv = next(n for n in mixed_kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "asc.ascend_is_aiv()")
    assert ast.unparse(mixed_kernel).count("asc.TPipe()") == ast.unparse(aiv).count("asc.TPipe()") == 1
    dispatch = next(fn for fn in tree.body if getattr(fn, "name", None) == "flash_verify_opt")
    assert all(op not in ast.unparse(dispatch) for op in (".item(", ".cpu(", "empty(", ".tolist(", "synchronize("))
