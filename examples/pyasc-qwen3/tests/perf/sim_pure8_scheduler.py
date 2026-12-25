# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only closed-loop replay of the frozen Pure 8B streaming benchmark.

    python tests/perf/sim_pure8_scheduler.py --sweep
    python tests/perf/sim_pure8_scheduler.py --profile baseline_3e4f7b5_profile.json \
        --joined cand-3e4f7b5-20261210-joined.json --check

Model the 11 equal-length, warm, no-APC cases only. Each stream gets exactly
one token per step, including its prefill. There is room for all KV pages.
The joined metrics are validation targets, never inputs to the event loop.
"""
import argparse
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path
from statistics import mean

# Same workloads for both corpora where shapes overlap. No corpus-specific fit.
SHAPES = [(c, 1024, 256) for c in (1, 4, 8, 16, 32)] + [(1, 4096, 128), (8, 4096, 128)]
CASES = {
    f"{corpus}/c{c}_in{n}_out{out}": (c, n, out)
    for corpus in ("code", "seed17")
    for c, n, out in SHAPES
    if corpus == "seed17" or c == 8 or (n == 1024 and c in (1, 32))
}


@dataclass(frozen=True)
class Timings:
    # Device graph and 36-layer KV attention delta from the NPU 5 profile.
    graph_4k_ms: float = 406.033
    kv_delta_ms: float = 1.30607 - 0.62739
    # Assumed cost of losing host overlap at a drain. Vary with --drain-ms.
    drain_ms: float = 3.0

    @classmethod
    def from_profile(cls, path, drain_ms):
        data = json.loads(path.read_text(encoding="utf8"))["summary"]
        kv = {r["context"]: r["ms_36"] for r in data["decode"]}
        return cls(data["prefill"]["4096"]["chunk_graph_sum_ms"], kv[4096] - kv[1024], drain_ms)

    def step_ms(self, prompt, p, d):
        # Serving calibration also uses inter-token intervals from the earlier
        # 910b4-20261209 runs.tar.gz, pyasc-pure/seed17 requests.json.gz.
        # Those include mixed batches, missing from the synthetic graph profile.
        if not p:
            bucket = bisect_left((1, 2, 4, 8, 16, 24, 32), d)
            decode = (21.45, 21.8, 22.3, 24.15, 26.35, 28.9, 31.45)[bucket]
            return decode + (self.kv_delta_ms + 0.75 * (d - 1) if prompt == 4096 else 0)
        if prompt == 4096:
            # A single long sequence includes dense causal attention.
            return self.graph_4k_ms + (9 + d if d else 19)
        # Dense M anchors ~104/205/306/406 ms. Independent 1K attention
        # spans save work vs one long span. Mixed 4x1K costs ~364 ms.
        dense = (104, 205, 306, self.graph_4k_ms)[p - 1]
        return dense - (0, 16, 29, 42)[p - 1] + (7 if d > 16 else 0)


@dataclass(frozen=True)
class Policy:
    cap: int = 4608
    drain: bool = False
    interleave_to: int = 0


DEFAULT = Policy()
BALANCED = Policy(1024, True, 8)


@dataclass
class Batch:
    end_ms: float
    starts: list[float]
    finishing: int
    drain: bool


@dataclass
class Result:
    latencies: list[float]
    out_tok_s: float
    shapes: set[tuple[int, int, int]]

    @property
    def ttft_ms(self):
        return mean(self.latencies)


def simulate(c, prompt, output, policy=DEFAULT, timings=Timings(), waves=4):
    if (c, prompt, output) not in SHAPES or waves < 1:
        raise ValueError("expected a frozen workload and a positive number of waves")
    # Streaming client dispatch spacing and request/response overhead in ms.
    # The semaphore releases one lane per *delivered* final token. No barrier.
    spacing = 0.45 if prompt == 1024 else 1.0
    transit = 3.5
    arrivals = [i * spacing for i in range(c)]
    sent = c
    now = 0.0
    completed = step = 0
    # Equal output lengths make final step numbers monotone in admission order.
    last_steps = deque()
    queue = deque()
    admitted = drain_next = restarting = False
    latencies = []
    shapes = set()
    while completed < waves * c:
        if not queue and not last_steps:
            now = max(now, arrivals[0] + transit)
        # EngineCore can submit one step ahead. The second submission sees
        # only requests already at the engine, even if the device is busy.
        while len(queue) < 2 and not (queue and queue[-1].drain):
            waiting = sum(start + transit <= now for start in arrivals)
            d = len(last_steps)
            # A queued final token still occupies a sequence slot until delivery.
            occupied = d + (queue[0].finishing if queue else 0)
            p = min(waiting, 32 - occupied, (4608 - d) // prompt, max(1, policy.cap // prompt))
            if d and admitted and occupied + waiting <= policy.interleave_to:
                p = 0
            if not (p or d):
                break
            starts = [heappop(arrivals) for _ in range(p)]
            if p:
                shapes.add((0 if not d else 16 if d <= 16 else 32, p, prompt))
            step += 1
            last_steps.extend([step + output - 1] * p)
            finishing = 0
            while last_steps and last_steps[0] == step:
                finishing += 1
                last_steps.popleft()
            start_ms = queue[-1].end_ms if queue else now
            cost = timings.step_ms(prompt, p, d) + (timings.drain_ms if restarting else 0)
            queue.append(Batch(start_ms + cost, starts, finishing, drain_next))
            drain_next = policy.drain and d + p > 1 and finishing > 0
            admitted = p > 0
            restarting = False

        batch = queue.popleft()
        now = batch.end_ms
        restarting = batch.drain
        latencies.extend(now - start for start in batch.starts)
        completed += batch.finishing
        for i in range(min(batch.finishing, waves * c - sent)):
            heappush(arrivals, now + i * spacing)
            sent += 1
    return Result(latencies, completed * output * 1000 / now, shapes)


def replay(policy, timings):
    by_shape = {shape: simulate(*shape, policy, timings) for shape in SHAPES}
    return {name: by_shape[shape] for name, shape in CASES.items()}


def sweep(baseline, timings):
    print(" cap  drain  interleave<=   mean TTFT change   worst tok/s change")
    for cap, drain, limit in product((1024, 2048, 3072, 4096), (False, True), (0, 8, 16, 32)):
        policy = Policy(cap, drain, limit)
        results = replay(policy, timings)
        ttft = mean(r.ttft_ms / baseline[k].ttft_ms - 1 for k, r in results.items())
        throughput = min(r.out_tok_s / baseline[k].out_tok_s - 1 for k, r in results.items())
        mark = " *" if policy == BALANCED else ""
        print(f"{cap:5}  {str(drain):5}  {limit:12}  {ttft:17.2%}  {throughput:19.2%}{mark}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--joined", type=Path)
    parser.add_argument("--drain-ms", type=float, default=3.0)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--check", action="store_true", help="fail on >2% baseline error in any case")
    args = parser.parse_args()
    if args.check and not args.joined:
        parser.error("--check requires --joined")
    if args.drain_ms < 0:
        parser.error("--drain-ms must be nonnegative")
    timings = (Timings.from_profile(args.profile, args.drain_ms) if args.profile else Timings(drain_ms=args.drain_ms))
    baseline, candidate = replay(DEFAULT, timings), replay(BALANCED, timings)
    if args.sweep:
        sweep(baseline, timings)
    joined = json.loads(args.joined.read_text(encoding="utf8"))["cases"] if args.joined else None
    print("TTFT ms / output tok/s          measured B      sim default     sim balanced")
    errors = []
    for name, base in baseline.items():
        after = candidate[name]
        actual = "-"
        if joined is not None:
            b = joined[name]["metrics"]["B"]
            if b["requests"] != 4 * CASES[name][0]:
                parser.error(f"{name} does not have four waves")
            actual = f"{b['ttft_ms']:.1f}/{b['out_tok_s']:.1f}"
            errors.append((abs(base.ttft_ms / b["ttft_ms"] - 1), abs(base.out_tok_s / b["out_tok_s"] - 1)))
        print(f"{name:27} {actual:>14}  {base.ttft_ms:7.1f}/{base.out_tok_s:5.1f}"
              f"   {after.ttft_ms:7.1f}/{after.out_tok_s:5.1f}")
    if errors:
        ttft, tps = zip(*errors)
        print(f"Baseline max absolute relative error  TTFT {max(ttft):.2%}  tok/s {max(tps):.2%}")
        if args.check and max(*ttft, *tps) > 0.02:
            raise SystemExit("baseline calibration outside tolerance")


if __name__ == "__main__":
    main()
