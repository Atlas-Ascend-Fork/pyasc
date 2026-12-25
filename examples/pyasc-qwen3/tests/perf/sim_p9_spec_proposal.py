# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU decode replay. Run without options for seeded controls or pass --reports REPORTS.

The 20261209 archive supplies frozen input/output IDs and isolated proposal traces.
The newer 3e4f7b5 joined report supplies aggregate observations only. Never infer
its step shapes from those aggregates. Rates exclude prefill and scheduling.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adapters.vllm_plugin.spec_policy import (
    CausalGate,
    VERIFY_BUCKETS,
    VERIFY_MS,
    baseline_drafts,
    packed_drafts,
)


def measured_cases(path):
    """Keep raw counter scope separate from proposal-source taps."""
    cases = json.loads(path.read_bytes())["cases"]
    result = {}
    for name, data in cases.items():
        m = data["metrics"]["C"]
        result[name] = {
            key: m[key]
            for key in ("requests", "out_tok_s", "counter_delta", "mean_accepted_per_draft", "accept_rate",
                        "propose_host_calls", "propose_host_total_ms", "propose_host_ms_per_call", "proposal_sources")
        }
        result[name]["exact"] = {pair: data["compat"][pair]["exact"] for pair in ("BC", "ZC")}
    return result


def archive_cases(root):
    with gzip.open(root / "inputs.json.gz") as stream:
        cases = json.load(stream)["cases"]
    with tarfile.open(root / "evidence" / "runs.tar.gz") as archive:
        # Prompt hashes can recur at different concurrencies. Never merge
        # requests, and use only isolated traces with the same committed IDs.
        traces = defaultdict(lambda: defaultdict(list))
        for line in archive.extractfile("verifier-trace-hybrid/verification-rows.jsonl"):
            row = json.loads(line)
            traces[row["input_sha256"]][row["request"]].append(row)
        for name, case in sorted(cases.items()):
            with gzip.GzipFile(fileobj=archive.extractfile(f"pyasc-hybrid/{name}/requests.json.gz")) as stream:
                records = sorted(json.load(stream), key=lambda r: r["index"])
            prompts, targets, proposals = [], [], []
            for i, (source, rec) in enumerate(zip(case["measured"], records, strict=True)):
                prompt, output = source["ids"], rec["output_ids"]
                key = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                if (rec["index"] != i or key != rec["input_sha256"] or len(prompt) != case["length"]
                        or len(output) != case["output"]):
                    raise ValueError(f"Unpaired trace {name} #{i}")
                prompts.append(prompt)
                targets.append(output)
                trace = {}
                if case["bs"] == 1 and len(prompt) == 1024:
                    for steps in traces[key].values():
                        if (all(r["batch"] == 1 for r in steps) and [t for r in steps for t in r["emitted"]] == output):
                            trace = {r["offset"]: r["proposals"] for r in steps}
                            break
                    if not trace:
                        raise ValueError(f"Missing isolated trace {name} #{i}")
                proposals.append(trace)
            yield name, (case["bs"], prompts, targets, proposals)


def controls():
    rng = np.random.default_rng(17)
    for batch, prompt in ((1, 1024), (8, 4096), (16, 1024), (32, 1024)):
        for kind, vocab in (("random", 151643), ("low_hit", 1024), ("copy", 151643)):
            inputs = rng.integers(vocab, size=(batch, prompt)).tolist()
            outputs = rng.integers(vocab, size=(batch, 128)).tolist()
            if kind == "copy":
                for i, ids in enumerate(inputs):
                    if i % 3 == 0:
                        outputs[i] = ids[-128:]
            yield f"{kind}/c{batch}_in{prompt}", (batch, inputs, outputs, None)
    yield "repeat/c32", (32, [[1, 2] * 512] * 32, [[1, 2] * 128] * 32, None)
    # A private request with consistently wrong small-model guesses.
    yield "reject/c1", (1, [list(range(1024))], [list(range(1024, 1152))], [{i: [42] * 6 for i in range(128)}])


def causal_cost(size, previous):
    # Approximate the common prefix by the last committed history at proposal
    # time. The second pass's unrecorded refined KV can save some catch-up.
    prefix = size - 3
    cost = 7.073
    if not previous and prefix >= 1024:
        cost += 25.261
        previous = 1024
    while prefix - previous > 8:
        cost += 4.077
        previous += 32
    return cost + (3.093 if prefix > previous else 0)


def replay(batch, prompts, targets, proposals, policy, extra_host_ms=0.):
    """Closed batch with immediate replacement, one prefilled token per request."""
    cfg = SimpleNamespace(k=63, min_n=1, max_n=4, max_model_len=40960, wide_draft_max_reqs=16, max_rows=4608)
    gate = CausalGate()
    count = len(prompts)
    owners = [object() for _ in prompts]
    active = list(range(min(count, batch)))
    waiting = len(active)
    progress = [1] * count
    emitted = [1] * count
    previous = [0] * count
    history = np.zeros((count, max(len(p) + len(t) for p, t in zip(prompts, targets))), dtype=np.int32)
    for i, prompt in enumerate(prompts):
        history[i, :len(prompt) + 1] = [*prompt, targets[i][0]]
    buckets = Counter()
    query_lengths = Counter()
    accepted_lengths = Counter()
    steps = offered = accepted = padding = small = missing = small_hits = 0
    verify_ms = draft_ms = 0.
    while active:
        n = len(active)
        sizes = [len(prompts[i]) + progress[i] for i in active]
        rooms = [len(targets[i]) - progress[i] - 1 for i in active]
        args = (cfg, n, range(n), sizes, history[active])
        if policy == "baseline":
            drafts = baseline_drafts(*args)
        else:
            drafts = packed_drafts(*args, rooms=rooms if n != 1 else None)
        used_small = False
        if batch == 1 and proposals is not None:
            i, size = active[0], sizes[0]
            offset = progress[i]
            gate.observe(owners[i], size, emitted[i])
            if (proposals[i] and offset >= 8 and size + 6 <= 2048 and len(drafts[0]) <= 4 and rooms[0] > 0
                    and (policy != "adaptive" or gate.allow(size))):
                recorded = proposals[i].get(offset)
                if recorded is None or len(recorded) < min(rooms[0], 6):
                    missing += 1  # No counterfactual 0.6B run. Keep n-gram.
                    gate.pending = None
                else:
                    drafts[0] = recorded[:6]
                    small += 1
                    used_small = True
                    draft_ms += causal_cost(size, previous[i])
                    previous[i] = size
        # The benchmark uses the scheduler's bonus reservation for the baseline.
        drafts = [d[:room] for d, room in zip(drafts, rooms)]
        query_lengths.update(len(d) + 1 for d in drafts)
        rows = n + sum(map(len, drafts))
        bucket = next(b for b in VERIFY_BUCKETS if b >= rows)
        buckets[bucket] += 1
        steps += 1
        padding += bucket - rows
        offered += rows - n
        verify_ms += VERIFY_MS[bucket]
        running = []
        for i, size, draft in zip(active, sizes, drafts):
            start = progress[i]
            hits = 0
            while hits < len(draft) and draft[hits] == targets[i][start + hits]:
                hits += 1
            accepted_lengths[hits] += 1
            accepted += hits
            if used_small:
                small_hits += hits
            emitted[i] = hits + 1
            progress[i] += emitted[i]
            history[i, size:size + emitted[i]] = targets[i][start:progress[i]]
            if progress[i] < len(targets[i]):
                running.append(i)
            elif waiting < count:
                running.append(waiting)
                waiting += 1
        active = running
    tokens = sum(map(len, targets)) - count
    ms = verify_ms + draft_ms + (0 if policy == "baseline" else steps * extra_host_ms)
    return dict(steps=steps, decode_tokens=tokens, offered=offered, accepted=accepted, padding=padding,
                buckets=dict(sorted(buckets.items())), query_lengths=dict(sorted(query_lengths.items())),
                accepted_lengths=dict(sorted(accepted_lengths.items())), small_calls=small, small_hits=small_hits,
                missing_small=missing, verify_ms=round(verify_ms,
                                                       3), draft_ms=round(draft_ms,
                                                                          3), decode_tok_s=round(tokens * 1000 / ms, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="read-only parent of p1-p2-3e4f7b5 and 910b4-20261209")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extra-host-ms", type=float, default=0., help="extra host ms/step for both opt-in arms")
    args = parser.parse_args()
    results = {"extra_host_ms": args.extra_host_ms, "verify_ms": VERIFY_MS, "simulated": {}}
    workloads = dict(controls())
    if args.reports:
        results["measured_3e4f7b5"] = measured_cases(args.reports / "p1-p2-3e4f7b5" /
                                                     "cand-3e4f7b5-20261210-joined.json")
        archived = dict(archive_cases(args.reports / "910b4-20261209"))
        measured = results["measured_3e4f7b5"]
        if archived.keys() != measured.keys() or any(
                len(case[1]) != measured[key]["requests"] for key, case in archived.items()):
            raise ValueError("Case set or request counts differ from the joined report")
        workloads.update(archived)
    print("Simulated decode only                     baseline    pack    adaptive   pack %   adaptive %")
    for name, case in workloads.items():
        arms = {key: replay(*case, key, args.extra_host_ms) for key in ("baseline", "bucket_pack", "adaptive")}
        results["simulated"][name] = arms
        b, p, a = (r["decode_tok_s"] for r in arms.values())
        for key, stats in arms.items():
            if stats["missing_small"]:
                print(f"{name} {key} used n-gram for {stats['missing_small']} unrecorded proposals", file=sys.stderr)
        print(f"{name:40} {b:9.2f} {p:9.2f} {a:9.2f} {100*(p/b-1):+8.2f} {100*(a/b-1):+9.2f}")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
