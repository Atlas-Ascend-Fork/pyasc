# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Measure end-to-end greedy generation with two warmups and three timed waves."""
import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median, quantiles
from threading import Barrier

CASES = [(b, 1024, 256) for b in (1, 4, 8, 16, 32)] + [(1, 4096, 128), (8, 4096, 128)]


def stream(request, count, barrier, start):
    ids, arrivals = [], []
    reason = None
    done = False
    barrier.wait()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            elapsed = time.perf_counter() - start[0]
            event = line[5:].strip()
            if event == b"[DONE]":
                done = True
                break
            choice = json.loads(event)["choices"][0]
            tokens = choice.get("token_ids") or []
            if len(tokens) != 1:
                raise ValueError("Expected one token per SSE choice")
            ids.extend(tokens)
            arrivals.append(elapsed)
            reason = choice.get("finish_reason")
    completed = time.perf_counter() - start[0]
    if not done or reason != "length" or len(ids) != count:
        raise ValueError("Incomplete HTTP response")
    return dict(ids=ids, arrivals_s=arrivals, completed_s=completed)


def http_wave(args, prompts, count):
    requests = []
    for prompt in prompts:
        payload = dict(model=args.model, prompt=prompt, max_tokens=count, temperature=0, ignore_eos=True, stream=True,
                       return_token_ids=True)
        requests.append(
            urllib.request.Request(
                args.base_url.rstrip("/") + "/v1/completions",
                json.dumps(payload).encode(), {"Content-Type": "application/json"}))
    start = []
    gate = Barrier(len(prompts) + 1, action=lambda: start.append(time.perf_counter()))
    with ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(stream, request, count, gate, start) for request in requests]
        gate.wait()
        return [job.result() for job in jobs]


def offline_wave(model, prompts, count):
    import torch
    from qwen3_14b.model.generation import Batch

    batch = Batch(model, [len(prompt) + count - 1 for prompt in prompts])
    rows = [dict(ids=[], arrivals_s=[]) for _ in prompts]
    torch.npu.synchronize()
    start = time.perf_counter()
    for ready in batch.generate_ready(prompts, count):
        elapsed = time.perf_counter() - start
        for owner, token in ready:
            rows[owner]["ids"].append(token)
            rows[owner]["arrivals_s"].append(elapsed)
    for row in rows:
        if len(row["ids"]) != count:
            raise ValueError("Incomplete standalone generation")
        row["completed_s"] = row["arrivals_s"][-1]
    return rows


def metrics(waves, count):
    rows = [row for wave in waves for row in wave]
    elapsed = sum(max(row["completed_s"] for row in wave) for wave in waves)
    data = dict(requests=len(rows), output_tok_s=len(rows) * count / elapsed)
    stamps = [row["arrivals_s"] for row in rows]
    for key, values in (("ttft_ms", [a[0] * 1000 for a in stamps]), ("tpot_ms", [
        (a[-1] - a[0]) * 1000 / (count - 1) for a in stamps
    ]), ("e2el_s", [row["completed_s"] for row in rows])):
        data[key + "_p50"] = median(values)
        data[key + "_p95"] = quantiles(values, n=100, method="inclusive")[94]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "http"))
    parser.add_argument("--checkpoint", help="local checkpoint for offline inference")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-14b")
    parser.add_argument("--case", nargs=3, type=int, metavar=("BATCH", "INPUT", "OUTPUT"))
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.case and (min(args.case) < 1 or args.case[2] < 2 or sum(args.case[1:]) > 4224):
        parser.error("expected a positive batch and prompt, at least two outputs and total length <= 4224")
    if args.mode == "offline" and not args.checkpoint:
        parser.error("offline inference requires --checkpoint")
    args.result_dir.mkdir(parents=True, exist_ok=False)
    if args.mode == "offline":
        from qwen3_14b.model.forward import Model
        model = Model(args.checkpoint, 4224)
    for batch, length, count in ([args.case] if args.case else CASES):
        folder = args.result_dir / f"c{batch}_in{length}_out{count}"
        folder.mkdir()
        rng = random.Random(20261130)
        prompts = [[rng.randrange(100, 151936) for _ in range(length)] for _ in range(batch)]
        (folder / "prompts.json").write_text(json.dumps(prompts))
        waves = []
        for i in range(5):
            if args.mode == "http":
                rows = http_wave(args, prompts, count)
            else:
                rows = offline_wave(model, prompts, count)
            (folder / f"wave-{i}.json").write_text(json.dumps(rows))
            if i >= 2:
                waves.append(rows)
        result = metrics(waves, count)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        print(folder.name, result, flush=True)


if __name__ == "__main__":
    main()
