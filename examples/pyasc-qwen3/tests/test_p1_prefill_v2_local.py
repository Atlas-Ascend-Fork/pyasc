# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU probes for the actual v2 PyAsc bodies. No CANN installation required."""

from bisect import bisect_right
from collections import deque
from itertools import accumulate
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

# The sample's tests directory is not a package under pytest's importlib mode.
v1 = SimpleNamespace(**run_path(str(Path(__file__).with_name("test_p1_prefill_local.py"))))


def ops(asc):
    env = v1.tile_functions(asc, (
        ("raw_prefill_tiles", {"copy_a_l0", "online"}),
        ("raw_prefill_tiles_opt", None),
        ("cube_prefill", {"_accumulate_partial", "_finish_aic"}),
        ("cube_prefill_opt", {"_task"}),
        ("raw_prefill_pair", None),
        ("cube_prefill_v2", {
            "_schedule", "_job", "_init_triangle", "_causal", "_whole", "_reduce", "_online", "_load_score",
            "_write_prob", "_softmax_tile", "_store", "_aiv_path", "_aic_pipeline", "_aic_path", "_pair_vector",
            "_pair_softmax"
        }),
    ))
    env.update(accumulate=accumulate, bisect_right=bisect_right, _task_v1=env["_task"])
    return env


class Tensor(np.ndarray):

    def reinterpret_cast(self, dtype):
        return self.view(dtype)


class Buffer:

    def __init__(self, position, depth=1):
        self.position, self.depth = position, depth
        self.fifo = deque()
        self.peak = 0

    def get(self, dtype):
        return self.free[0].view(dtype)

    def alloc_tensor(self, dtype):
        tensor = self.free.popleft().view(dtype)
        self.peak = max(self.peak, self.depth - len(self.free))
        return tensor

    def enque(self, tensor):
        self.fifo.append(tensor)
        assert len(self.fifo) <= self.depth

    def deque(self, dtype):
        tensor = self.fifo.popleft()
        assert tensor.dtype == dtype
        return tensor

    def free_tensor(self, tensor):
        self.free.append(tensor)
        assert len(self.free) <= self.depth


def binary(op):

    def apply(dst, a, b, mask=None, repeats=None, params=None, count=None):
        if count is not None:
            dst[:count] = op(a[:count], b[:count])
        else:

            def index(i):
                lanes = np.arange(mask) if params[i] else np.arange(mask) % 8
                return np.arange(repeats)[:, None] * params[i + 3] * 8 + lanes

            dst[index(0)] = op(a[index(1)], b[index(2)])

    return staticmethod(apply)


def reduction(op):

    def block(dst, src, repeat, mask, *strides):
        assert (mask, strides) == (64, (1, 1, 8))
        dst[:repeat * 8] = op(src[:repeat * 64].reshape(-1, 8), axis=1)

    def whole(dst, src, mask, repeat_time, dst_rep_stride, src_blk_stride, src_rep_stride, **kwargs):
        assert (mask, dst_rep_stride, src_blk_stride, src_rep_stride) == (64, 1, 1, 8)
        dst[:repeat_time] = op(src[:repeat_time * 64].reshape(-1, 64), axis=1)

    return staticmethod(block), staticmethod(whole)


class Vector:
    """Model repeats in FP32 blocks and store rounded BF16 as uint16 bits."""
    jit = staticmethod(lambda fn: fn)
    ConstExpr = list
    static_range = range
    range = range
    TQue = TBuf = Buffer
    TPosition = SimpleNamespace(VECIN="in", VECOUT="out", VECCALC="calc")
    HardEvent = SimpleNamespace(MTE2_MTE3="dma")
    PipeID = SimpleNamespace(PIPE_V="vector", PIPE_MTE3="write", PIPE_S="scalar", PIPE_FIX="fix")
    ReduceOrder = SimpleNamespace(ORDER_ONLY_VALUE=0)
    RoundMode = SimpleNamespace(CAST_RINT=0)
    BinaryRepeatParams = UnaryRepeatParams = BrcbRepeatParams = DataCopyParams = staticmethod(lambda *args: args)
    int32, float32, bfloat16 = np.int32, np.float32, np.uint16
    pipe_barrier = staticmethod(lambda pipe: None)
    add, sub, mul, div, max = map(binary, (np.add, np.subtract, np.multiply, np.divide, np.maximum))
    block_reduce_max, whole_reduce_max = reduction(np.max)
    block_reduce_sum, whole_reduce_sum = reduction(np.sum)

    def __init__(self, sub=0):
        self.buffers = []
        self.sub_idx = sub
        self.events = set()

    def get_sub_block_idx(self):
        return v1.PageId(self.sub_idx)

    def init_buffer(self, len, buf=None, que=None, num=1):
        target = buf or que
        assert len % 32 == 0 and num == target.depth
        target.free = deque(np.empty(len, np.uint8).view(Tensor) for _ in range(num))
        self.buffers.append(target)

    def set_flag(self, event, slot):
        assert (event, slot) == (self.HardEvent.MTE2_MTE3, 3)
        assert (event, slot) not in self.events
        self.events.add((event, slot))

    def wait_flag(self, event, slot):
        self.events.remove((event, slot))

    @staticmethod
    def data_copy(dst, src, params=None, count=None):
        if count is not None:
            dst[:count] = src[:count]
        else:
            rows, width, gap_in, gap_out = params
            assert (width, gap_in, gap_out) == (8, 0, 248)
            dst[np.arange(rows)[:, None] * 4096 + np.arange(128)] = src[:rows * 128].reshape(rows, 128)

    @staticmethod
    def duplicate(dst, value, mask=None, repeats=None, block=None, stride=None, count=None):
        if count is not None:
            dst[:count] = value
        else:
            assert block == 1 and 0 < mask <= 64
            dst[np.arange(repeats)[:, None] * stride * 8 + np.arange(mask)] = value

    @staticmethod
    def adds(dst, src, value, mask=None, repeat=None, params=None, count=None):
        if count is not None:
            dst[:count] = src[:count] + value
        else:
            dst[:mask * repeat] = src[np.arange(repeat)[:, None] * params[3] * 8 + np.arange(mask)].ravel() + value

    @staticmethod
    def muls(dst, src, value, count):
        dst[:count] = src[:count] * np.float32(value)

    @staticmethod
    def exp(dst, src, count):
        dst[:count] = np.exp(src[:count])

    @staticmethod
    def brcb(dst, src, times, params):
        assert params == (1, 8)
        dst[:times * 64] = np.repeat(src[:times * 8], 8)

    @staticmethod
    def cast(dst, src, mode, count):
        bits = src[:count].view(np.uint32)
        dst[:count] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


@pytest.mark.parametrize("rows,prefix,batch", [
    (64, 0, 1),
    (192, 448, 2),
    (576, 64, 3),
    (4096, 0, 1),
    (4096, 36864, 1),
])
def test_gqa_schedule(rows, prefix, batch):
    env = ops(Vector())
    chunks = (rows + 127) // 128
    expected = [(head, chunk * 128) for head in range(batch * 32) for chunk in range(chunks)]
    for grouped in (False, True):
        data = env["_schedule"](rows, prefix, batch, grouped)
        plan = SimpleNamespace(get_value=data.__getitem__)
        work, seen = [], []
        for core in range(20):
            g = core // 4 if grouped else core
            jobs = [env["_job"](plan, core, i, rows, chunks, prefix, grouped) for i in range(data[g], data[g + 1])]
            seen.extend((h, s) for h, s, *_ in jobs)
            work.append(sum(live * tiles for _, _, live, _, tiles in jobs))
            if grouped:
                ids = [(h // 4, s) for h, s, *_ in jobs]
                if core % 4 == 0:
                    siblings = ids
                assert ids == siblings
        assert sorted(seen) == expected
        if grouped:
            assert max(work) - min(work) <= 128 * ((rows + prefix + 511) // 512)
            if rows == 4096:
                assert max(work) - min(work) <= 128
        else:
            assert seen == expected


def trace_flags(asc):
    trace = []
    asc.PipeID = Vector.PipeID
    asc.cross_core_set_flag = lambda flag, mode_id, pipe: trace.append((flag, mode_id, pipe))
    asc.cross_core_wait_flag = lambda flag, mode_id, pipe: trace.append((flag, mode_id, pipe))
    return trace


def replay(traces, priority, paired=False):
    """Broadcast Cube flags to both subcores, join both posts on every Cube wait."""
    queues = [deque(t) for t in traces]
    pending = set()
    while any(queues):
        for core in priority:
            if not queues[core]:
                continue
            flag, mode, pipe = queues[core][0]
            assert 0 <= flag < 8
            from_vector = flag % 2 == 1 and not (paired and flag == 7)
            tokens = {(flag, sub) for sub in ((1, 2) if core == 0 else (core, ))}
            if mode == 0:
                assert pipe == "scalar" and from_vector == (core == 0)
                if not tokens <= pending:
                    continue
                pending -= tokens
            else:
                assert mode == 2 and from_vector == (core != 0)
                assert pipe == ("fix" if core == 0 else "write")
                assert tokens.isdisjoint(pending), "binary flag overwritten"
                pending |= tokens
            queues[core].popleft()
            break
        else:
            pytest.fail("all remaining cores blocked")
    assert not pending


@pytest.mark.parametrize("rows,prefix,grouped,overlap", [
    (64, 0, True, True),
    (192, 448, True, True),
    (2048, 0, False, False),
    (2048, 0, False, True),
    (4096, 0, True, True),
    (4096, 36864, True, True),
])
def test_job_ring(rows, prefix, grouped, overlap):
    cube = v1.Cube()
    cube.array = lambda dtype, count, fill_value: [fill_value] * count
    cube.int32 = int
    env = ops(cube)
    data = env["_schedule"](rows, prefix, 1, grouped)
    plan = SimpleNamespace(get_value=data.__getitem__)
    chunks = (rows + 127) // 128
    gm = v1.Address()
    args = (plan, 0, data[0], data[1], rows, chunks, prefix)
    jobs = [env["_job"](plan, 0, i, rows, chunks, prefix, grouped) for i in range(data[0], data[1])]
    # Short cases run the actual L1/L0 rings across changing Q jobs. The
    # Cube model checks happens-before on all local reads and overwrites.
    if rows <= 192:
        gm = np.zeros(32 * (rows + prefix) * 128, np.float32)
    else:
        cube.data_copy = lambda *a: None
        env["product"] = lambda *a: None
    traces = [trace_flags(cube)]
    env["_aic_path"](*([gm] * 8), *args, 0, rows + prefix, True, False, overlap, grouped)
    assert not cube.flags
    assert cube.event_ids[cube.HardEvent.MTE1_MTE2] == ({3, 4, 5} if overlap else {3, 4})
    qk = [flag // 2 for flag, mode, _ in traces[0] if mode == 2 and flag < 4]
    expected = [i % 2 for *_, tiles in jobs for i in range(tiles)]
    if overlap:
        expected = [i % 2 for i in range(len(expected))]
        if len(jobs) > 1:
            # The next QK must appear before the preceding final DONE wait.
            qks = [i for i, (flag, mode, _) in enumerate(traces[0]) if mode == 2 and flag < 4]
            done = [i for i, (flag, mode, _) in enumerate(traces[0]) if mode == 0 and flag >= 4]
            for boundary in list(accumulate(j[-1] for j in jobs))[:-1]:
                assert qks[boundary] < done[boundary - 1]
    assert qk == expected
    for sub in (0, 1):
        vector = Vector(sub)
        traces.append(trace_flags(vector))
        aiv = ops(vector)
        slots = []
        aiv.update(_softmax_tile=lambda *a: slots.append(a[-2]), _accumulate_partial=lambda *a: None,
                   _store=lambda *a: None)
        aiv["_aiv_path"](vector, *([v1.Address()] * 4), *args, overlap, grouped)
        assert not vector.events
        assert slots == expected
    for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        replay(traces, order)


@pytest.mark.parametrize("end", [64, 128, 192, 256, 320, 384, 448, 512, 576, 1024, 1088, 1536, 2112])
@pytest.mark.parametrize("sub", [0, 1])
def test_aiv_against_v1(end, sub):
    """Run v2's actual queues and online recurrence against v1's raw online()."""
    vector = Vector(sub)
    trace_flags(vector)
    env = ops(vector)
    rows = min(128, end)
    n = rows // 2
    prefix = end - rows
    rng = np.random.default_rng(311 + end)
    scores = np.empty(2 * 128 * 512, np.float32)
    probs = np.empty(scores.size, np.uint16)
    partial = np.empty(2 * 128 * 128, np.float32)
    output = np.full(rows * 4096, 0xffff, np.uint16)
    sums, maxima, factors = np.zeros((3, n * 8), np.float32)
    work = np.empty(4096, np.uint8).view(Tensor)
    acc = np.zeros((n, 128), np.float32)
    run_tile = env["_softmax_tile"]

    def compare(sq, pq, src, dst, sum_state, max_state, alpha, reduced, triangle, nr, diagonal, cols, slot, inner):
        assert nr == n and diagonal == prefix + n * sub - inner * 512
        score = rng.standard_normal((n, cols), dtype=np.float32) * 10
        src[:score.size] = score.ravel()
        run_tile(sq, pq, src, dst, sum_state, max_state, alpha, reduced, triangle, nr, diagonal, cols, slot, inner)
        score *= np.float32(128**-0.5)
        score[np.arange(cols) > diagonal + np.arange(n)[:, None]] = -np.inf
        p = np.empty(score.size, np.uint16)
        env["online"](p, score.ravel(), sums, maxima, factors, work, n, cols, inner)
        np.testing.assert_array_equal(dst[:p.size], p)
        np.testing.assert_array_equal(sum_state[:n * 8], sums)
        start = slot * 512
        np.testing.assert_array_equal(max_state[start:start + n * 8], maxima)
        if inner:
            np.testing.assert_array_equal(alpha[start:start + n * 8], factors)
            acc[:] *= factors[::8, None]
        # Stand in for PV with independent partials to check slot lifetime,
        # normalization and strided stores without any Cube rounding model.
        pv = rng.standard_normal(acc.shape, dtype=np.float32)
        off = slot * 16384 + sub * n * 128
        partial[off:off + pv.size] = pv.ravel()
        acc[:] += pv

    env["_softmax_tile"] = compare
    plan = SimpleNamespace(get_value=lambda i: 0)
    env["_aiv_path"](vector, scores, probs, partial, output, plan, 0, 0, 1, rows, 1, prefix, True, True)
    ref = np.empty(acc.size, np.uint16)
    vector.cast(ref, (acc / sums[::8, None]).ravel(), 0, acc.size)
    np.testing.assert_array_equal(output.reshape(rows, 4096)[sub * n:(sub + 1) * n, :128], ref.reshape(n, 128))
    assert [q.peak for q in vector.buffers[:3]] == [2, 2, 1]
    assert all(len(b.free) == b.depth and not b.fifo for b in vector.buffers)
    sizes = [sum(t.nbytes for t in b.free) for b in vector.buffers]
    assert sizes == [65536, 32768, 32768, 32768, 2048, 4096, 4096, 4160, 1024]
    assert sum(sizes) == 179264 < 192 * 1024


@pytest.mark.parametrize("rows,prefix", [(64, 0), (192, 448), (3136, 36864), (4096, 0)])
def test_paired_schedule(rows, prefix):
    env = ops(Vector())
    chunks = (rows + 127) // 128
    data = env["_schedule"](rows, prefix, 2, True, True)
    plan = SimpleNamespace(get_value=data.__getitem__)
    seen = []
    for core in range(20):
        begin, stop = data[core // 2:core // 2 + 2]
        for job in range(begin, stop):
            head, start, live, end, tiles = env["pair_job"](plan, core, job, rows, chunks, prefix)
            assert head % 2 == 0 and head // 4 == (head + 1) // 4
            assert end == prefix + min(rows, start + 128) and live == end - prefix - start
            assert tiles == (end + 511) // 512
            seen.extend(((head, start), (head + 1, start)))
    assert sorted(seen) == [(head, start) for head in range(64) for start in range(0, rows, 128)]


@pytest.mark.parametrize("rows,prefix", [(64, 0), (128, 448), (192, 1024)])
def test_paired_pipeline(rows, prefix):
    # Exercise the real Cube events and both AIV queues across jobs. Unit V
    # partials and zero scores expose every causal position in the BF16 P ring.
    chunks = (rows + 127) // 128
    plan = SimpleNamespace(get_value=lambda i: i)
    args = (plan, 0, 0, chunks, rows, chunks, prefix)
    cube = v1.Cube()
    env = ops(cube)
    traces = [trace_flags(cube)]
    page_reads = []

    def page(idx):
        page_reads.append(idx)
        return v1.PageId(0)

    q = np.zeros(2 * rows * 128, np.float32)
    kv = np.zeros(8 * 16384, np.float32)
    scores = np.zeros(3 * 128 * 512, np.float32)
    partial = np.zeros(2 * 16384, np.float32)
    env["pair_cube"](q, kv, kv, SimpleNamespace(get_value=page), kv, scores, scores.copy(), partial, *args, 0,
                     prefix + rows)
    assert not cube.flags
    assert cube.event_ids[cube.HardEvent.M_MTE1] == {3, 4, 5}
    assert len(page_reads) == 2 * sum((prefix + min(rows, i + 128) + 127) // 128 for i in range(0, rows, 128))
    for sub in (0, 1):
        vector = Vector(sub)
        traces.append(trace_flags(vector))
        aiv = ops(vector)
        softmax = aiv["_pair_softmax"]

        def check(*params):
            softmax(*params)
            nr, diagonal, cols = params[-5:-2]
            bits = params[3][:nr * cols].reshape(nr, cols)
            valid = np.arange(cols) <= diagonal + np.arange(nr)[:, None]
            np.testing.assert_array_equal(bits, np.where(valid, 0x3f80, 0))

        aiv["_pair_softmax"] = check
        out = np.zeros(rows * 4096, np.uint16)
        aiv["_pair_vector"](vector, scores, np.zeros(scores.size, np.uint16), partial, out, *args)
        assert not vector.events
        assert all(len(buf.free) == buf.depth and not buf.fifo for buf in vector.buffers)
        assert sum(t.nbytes for buf in vector.buffers for t in buf.free) == 189504 < 192 * 1024
    for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        replay(traces, order, paired=True)
