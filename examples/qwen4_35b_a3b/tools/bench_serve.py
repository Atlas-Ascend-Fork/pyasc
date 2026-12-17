# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Measure a Qwen4 endpoint at fixed concurrency, prompt length and output length."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from bench_offline import parse_shape

CASES = (
    (1, 1024, 256),
    (1, 4096, 128),
    (4, 1024, 256),
    (8, 1024, 128),
    (8, 1024, 256),
    (8, 4096, 128),
    (16, 1024, 256),
    (32, 1024, 256),
    (1, 1024, 1024),
    (1, 8192, 256),
    (4, 1024, 1024),
    (8, 1024, 1024),
)


def run_case(args, concurrency, input_length, output_length, media=None):
    filename = f"{media}-c{concurrency}.json" if media else f"c{concurrency}_in{input_length}_out{output_length}.json"
    path = args.result_dir / filename
    if path.exists():
        raise FileExistsError(f"{path} already exists. Use a fresh result directory.")
    requests = concurrency * args.waves
    if media:
        bucket = "(384,384,1)" if media == "image" else "(224,224,8)"
        dataset = [
            "--backend",
            "openai-chat",
            "--endpoint",
            "/v1/chat/completions",
            "--dataset-name",
            "random-mm",
            "--enable-multimodal-chat",
            "--random-mm-base-items-per-request",
            "1",
            "--random-mm-bucket-config",
            "{" + bucket + ": 1.0}",
            "--extra-body",
            json.dumps({"chat_template_kwargs": {"reasoning_effort": "off"}}),
        ]
    else:
        dataset = [
            "--backend", "openai", "--endpoint", "/v1/completions", "--dataset-name", "random", "--prompt-token-ids"
        ]
    subprocess.run([
        args.vllm_cli,
        "bench",
        "serve",
        *dataset,
        "--base-url",
        args.base_url,
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer,
        "--trust-remote-code",
        "--random-range-ratio",
        "0",
        "--ignore-eos",
        "--random-input-len",
        str(input_length),
        "--random-output-len",
        str(output_length),
        "--max-concurrency",
        str(concurrency),
        "--num-prompts",
        str(requests),
        "--request-rate",
        str(args.request_rate),
        "--num-warmups",
        str(args.warmups),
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
    ], check=True, env={**os.environ, "VLLM_USE_RUST_BENCH": "0" if media else "1"})
    result = json.loads(path.read_text())
    if result["failed"] or result["completed"] != requests or result["total_output_tokens"] != output_length * requests:
        raise RuntimeError(f"Unexpected request or output token count in {filename}")
    if not media and result["total_input_tokens"] != input_length * requests:
        raise RuntimeError(f"Unexpected input token count in {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--tokenizer", required=True, help="Local tokenizer path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--waves", type=int, default=4, help="Requests per concurrency slot")
    parser.add_argument("--request-rate", type=float, default=math.inf,
                        help="Offered requests per second (default: submit as fast as possible)")
    parser.add_argument("--vllm-cli", default="vllm", help="Path to the vLLM benchmark CLI")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--shape", action="append", type=parse_shape, metavar="CONCURRENCYxINPUTxOUTPUT",
                          help="Override the default text workloads. Repeat to run several.")
    workload.add_argument("--case", choices=["c{}_in{}_out{}".format(*case) for case in CASES],
                          help="Run a single preset text workload")
    workload.add_argument("--media", choices=["image", "video"],
                          help="Benchmark one media item per request at concurrency 1 and 4")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--save-detailed", action="store_true", help="Include per-request vLLM measurements")
    args = parser.parse_args()
    if args.waves < 1 or args.warmups < 0:
        parser.error("Use positive waves and nonnegative warmups")
    if not args.request_rate > 0:
        parser.error("Use a positive request rate")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    if args.media:
        for concurrency in (1, 4):
            run_case(args, concurrency, 48, 32, args.media)
    else:
        for concurrency, prompt, output in args.shape or CASES:
            if args.case is None or args.case == f"c{concurrency}_in{prompt}_out{output}":
                run_case(args, concurrency, prompt, output)


if __name__ == "__main__":
    main()
