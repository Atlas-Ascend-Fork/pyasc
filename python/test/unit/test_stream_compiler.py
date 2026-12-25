# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU tests for the streaming compiler. Run with unittest, no NPU runtime needed."""

import importlib.util
import itertools
import sys
import unittest
from dataclasses import replace
from pathlib import Path

# Load the experimental package without importing the native runtime on CPU hosts.
path = Path(__file__).resolve().parents[2] / "asc" / "experimental" / "stream"
spec = importlib.util.spec_from_file_location("_test_stream", path / "__init__.py")
stream = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stream
spec.loader.exec_module(stream)


def gqa(q, k, v):
    return ((q @ k.T) * (128**-0.5)).causal().softmax() @ v


def attention(q, k, v):
    return ((q @ k.T).causal().silu() @ v).divide_by_length()


def ffn(x, up, down):
    return (x @ up.broadcast().T).silu() @ down.broadcast()


class StreamTest(unittest.TestCase):
    def test_dataflow_not_function_name(self):
        expr = stream.trace(gqa)
        self.assertEqual(expr, stream.trace(lambda a, b, c: gqa(a, b, c)))
        sched = stream.lower(expr)
        other = stream.lower(stream.trace(lambda a, b, c: ((a @ b.T) * .25).causal().softmax() @ c))
        self.assertNotEqual(stream.emit(other), stream.emit(sched))
        for fn in (lambda q, k, v: q @ k, lambda q, k, v: (q @ k.T).silu() @ v,
                   lambda q, k, v: (q @ v.T).causal().softmax() @ k,
                   lambda q, k, v: (q @ k.T).causal().softmax() @ v.broadcast()):
            with self.assertRaises(ValueError):
                stream.lower(stream.trace(fn))

    def test_first_conflict(self):
        expr = stream.trace(gqa)
        a = stream.lower(expr)
        b = stream.lower(expr, stream.Options(sink_wait=True))
        self.assertEqual(replace(b, wait_at=a.wait_at), a)
        self.assertEqual(b.wait_at, (0, 1))
        # Exactly the paired return predicates move. All loads, math and addresses are invariant.
        both = [stream.emit(plan).splitlines() for plan in (a, b)]
        self.assertEqual(len(both[0]), len(both[1]))
        diff = [(x, y) for x, y in zip(*both) if x != y]
        self.assertEqual(len(diff), 2)
        for x, y in diff:
            self.assertIn("asc_sync_intra_wait(PIPE_FIX", x)
            self.assertEqual(x.replace("i==0", "i==count-1"), y)
        for size in (3, 4):
            sched = stream.lower(expr, stream.Options(score_pages=size, sink_wait=True))
            ring = sched.scores
            for widths in itertools.product((1, 2), repeat=8):
                owner, released = {}, -1
                for t, count in enumerate(widths):
                    for i in range(count):
                        if i == sched.wait_at[count-1]:
                            released = max(released, t - ring.distance)
                        page = (t * 2 + i) % size
                        self.assertLessEqual(owner.get(page, -1), released)
                        owner[page] = t

    def test_row_lifetimes(self):
        for op, n, share_k, share_v in itertools.product((attention, ffn), (2, 6, 22), (False, True), (False, True)):
            opts = stream.Options(4, pair_rows=True, reuse_query=True, share_key=share_k, share_value=share_v)
            sched = stream.lower(stream.trace(op), opts)
            rows = n if op is attention else 4
            for read, shared in [(sched.key, share_k), (sched.value, share_v), (sched.query, False)]:
                banks = {}
                t = 0
                for pair in range(0, rows, 2):
                    end = pair+2 if op is attention else n
                    for start in range(0, end, 2):
                        for row in [pair, pair+1]:
                            stop = row+1 if op is attention else n
                            gen, first, last = read.access(t, row, start, stop)
                            bank = gen % 2
                            required = {row} if read is sched.query else set(range(start, min(stop, start+2)))
                            if first:
                                self.assertNotIn(bank, banks)
                                banks[bank] = set(range(start, start+2)) if shared else required
                            self.assertTrue(required <= banks[bank])
                            if last:
                                del banks[bank]
                            t += 1
                self.assertEqual(banks, {})

    def test_rejections(self):
        with self.assertRaises(ValueError):
            stream.lower(stream.trace(gqa), stream.Options(pair_rows=True))
        with self.assertRaises(ValueError):
            stream.lower(stream.trace(ffn), stream.Options(share_key=True))
        with self.assertRaises(ValueError):
            stream.lower(stream.trace(gqa), stream.Options(score_pages=5))
        for op, n in ((gqa, 7), (attention, 10), (ffn, 4)):
            plan = stream.lower(stream.trace(op), stream.Options(3 if op is gqa else 4, pair_rows=op is not gqa))
            self.assertEqual(sum(plan.legal(*lags) for lags in itertools.product(range(4), repeat=2)), n)
            with self.assertRaises(ValueError):
                plan.check(22, 4, 3, 0)
            if op is not gqa:
                with self.assertRaises(ValueError):
                    plan.check(23, 4, 2, 0)


if __name__ == "__main__":
    unittest.main()
