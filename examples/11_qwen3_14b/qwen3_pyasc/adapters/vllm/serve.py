# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Start the single-card Qwen3-14B PyAsc service on vLLM-Ascend 0.18."""
import os
import sys
import json


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m qwen3_pyasc.adapters.vllm.serve MODEL [vllm serve options]")
    args = sys.argv[2:]
    graph = ["--enforce-eager"]
    scheduler = "qwen3_pyasc.adapters.vllm.http_scheduler.QwenScheduler"
    overrides = {"architectures": ["PyAscQwen3ForCausalLM"]}
    if "--worker-batch-lookahead" in args:
        args.remove("--worker-batch-lookahead")
        overrides["pyasc_batch_lookahead"] = True
    verified_suffix = "--verified-suffix" in args
    if verified_suffix or "--ngram-verify" in args:
        args.remove("--verified-suffix" if verified_suffix else "--ngram-verify")
        if verified_suffix:
            overrides["pyasc_verified_suffix"] = True
        args += [
            "--no-async-scheduling", "--speculative-config",
            json.dumps(
                dict(method="ngram", num_speculative_tokens=31 if verified_suffix else 6, prompt_lookup_min=2,
                     prompt_lookup_max=4))
        ]
        scheduler = "qwen3_pyasc.adapters.vllm.http_scheduler.QwenSyncScheduler"
    if "--engine-decode-graph" in args:
        args.remove("--engine-decode-graph")
        graph = [
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}'
        ]
    os.execvp("vllm", [
        "vllm",
        "serve",
        sys.argv[1],
        "--worker-cls",
        "qwen3_pyasc.adapters.vllm.worker.PyAscWorker",
        "--scheduler-cls",
        scheduler,
        *graph,
        "--hf-overrides",
        json.dumps(overrides),
        *args,
    ])


if __name__ == "__main__":
    main()
