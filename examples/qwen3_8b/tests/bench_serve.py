# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Benchmark one running vLLM endpoint on the seven Qwen3-8B workloads."""

import argparse
import json
import subprocess
from pathlib import Path

CASES = (
    (1, 1024, 256),
    (1, 4096, 128),
    (4, 1024, 256),
    (8, 1024, 256),
    (16, 1024, 256),
    (32, 1024, 256),
    (8, 4096, 128),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--tokenizer", required=True, help="Local tokenizer path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--waves", type=int, default=4, help="Requests per concurrency slot")
    parser.add_argument("--case", choices=["c{}_in{}_out{}".format(*case) for case in CASES],
                        help="Run one workload when diagnosing a missed threshold")
    parser.add_argument("--save-detailed", action="store_true", help="Include per-request vLLM measurements")
    args = parser.parse_args()
    if args.waves < 1:
        parser.error("--waves must be positive")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    for concurrency, prompt, output in CASES:
        name = f"c{concurrency}_in{prompt}_out{output}"
        if args.case and name != args.case:
            continue
        filename = name + ".json"
        if (args.result_dir / filename).exists():
            parser.error(f"{filename} already exists. Use a fresh result directory.")
        subprocess.run([
            "vllm",
            "bench",
            "serve",
            "--backend",
            "openai",
            "--endpoint",
            "/v1/completions",
            "--base-url",
            args.base_url,
            "--model",
            args.model,
            "--tokenizer",
            args.tokenizer,
            "--dataset-name",
            "random",
            "--random-range-ratio",
            "0",
            "--ignore-eos",
            "--random-input-len",
            str(prompt),
            "--random-output-len",
            str(output),
            "--max-concurrency",
            str(concurrency),
            "--num-prompts",
            str(args.waves * concurrency),
            "--num-warmups",
            "2",
            "--temperature",
            "0",
            "--seed",
            "17",
            "--percentile-metrics",
            "ttft,tpot,e2el",
            "--metric-percentiles",
            "50,99",
            "--save-result",
            "--result-dir",
            str(args.result_dir),
            "--result-filename",
            filename,
            *(["--save-detailed"] if args.save_detailed else []),
        ], check=True)
        result = json.loads((args.result_dir / filename).read_text())
        if (result["failed"] or result["completed"] != concurrency * args.waves
                or result["total_output_tokens"] != output * concurrency * args.waves):
            raise RuntimeError(f"Incomplete requests or outputs in {filename}")


if __name__ == "__main__":
    main()
