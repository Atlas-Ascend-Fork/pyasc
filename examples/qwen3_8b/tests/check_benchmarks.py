# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare two vLLM benchmark runs and check every Qwen3-8B workload threshold."""

import argparse
import json
import math
from pathlib import Path

from bench_serve import CASES

LIMITS = [
    (31, 155, 185, 32, 8400),
    (27, 890, 630, 33, 4850),
    (115, 575, 250, 34, 8950),
    (215, 1075, 320, 37, 9800),
    (375, 1875, 460, 42, 11200),
    (580, 2900, 850, 54, 14700),
    (125, 4125, 1450, 56, 8600),
]
METRICS = ("output_throughput", "total_token_throughput", "median_ttft_ms", "median_tpot_ms", "median_e2el_ms")


def read_case(path, case):
    concurrency, prompt, output = case
    data = json.loads(path.read_text())
    count = data["completed"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count % concurrency:
        raise ValueError(f"Expected complete waves of {concurrency} requests in {path}, got {count!r}")
    if (data["failed"] or count != data["num_prompts"] or data["total_input_tokens"] != count * prompt
            or data["total_output_tokens"] != count * output or data["max_concurrency"] != concurrency):
        raise ValueError(f"Invalid request or token counts in {path}")
    numbers = tuple(data[k] for k in METRICS)
    if any(not math.isfinite(v) or v <= 0 for v in numbers):
        raise ValueError(f"Invalid measurements in {path}")
    return count, numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("plugin", type=Path)
    args = parser.parse_args()
    misses = []
    print("| Case | Run | Out tok/s | Total tok/s | P50 TTFT ms | P50 TPOT ms | P50 E2EL ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for case, limits in zip(CASES, LIMITS):
        name = "c{}_in{}_out{}".format(*case)
        count, baseline = read_case(args.baseline / (name + ".json"), case)
        other_count, plugin = read_case(args.plugin / (name + ".json"), case)
        if other_count != count:
            raise ValueError(f"Request count differs in {name}")
        for label, values in (("vLLM-Ascend", baseline), ("PyAsc", plugin)):
            print(f"| {name} | {label} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
        for i, (value, bound) in enumerate(zip(plugin, limits)):
            if (i < 2 and value < bound) or (i >= 2 and value > bound):
                sign = ">=" if i < 2 else "<="
                misses.append(f"{name} {METRICS[i]} {value:.4f} (required {sign} {bound})")
    total = len(CASES) * len(METRICS)
    print(f"Passed {total - len(misses)}/{total} performance thresholds")
    if misses:
        raise SystemExit("\n".join(misses))


if __name__ == "__main__":
    main()
