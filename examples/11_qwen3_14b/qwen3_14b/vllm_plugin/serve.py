# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Start the single-card Qwen3-14B BF16 plugin on vLLM-Ascend 0.18."""
import argparse
import json
import os


def command(model, options):
    synchronous = "--no-async-scheduling" in options
    scheduler = "CommittedPromptScheduler" if synchronous else "AsyncCommittedPromptScheduler"
    args = [
        "vllm",
        "serve",
        model,
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--worker-cls",
        "qwen3_14b.vllm_plugin.worker.PromptLengthWorker",
        "--middleware",
        "qwen3_14b.vllm_plugin.streaming.TokenStreamMiddleware",
        "--scheduler-cls",
        f"qwen3_14b.vllm_plugin.scheduler.{scheduler}",
        "--hf-overrides",
        json.dumps({"architectures": ["PyAscQwen3ForCausalLM"]}),
    ]
    keys = {arg.partition("=")[0] for arg in options}
    if not synchronous and "--async-scheduling" not in keys:
        args.append("--async-scheduling")
    defaults = {
        "--dtype": "bfloat16",
        "--block-size": "128",
        "--max-model-len": "4224",
        "--max-num-seqs": "32",
        "--max-num-batched-tokens": "4096",
    }
    for flag, value in defaults.items():
        if flag not in keys:
            args.extend([flag, value])
    return [*args, *options]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local Qwen3-14B checkpoint")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="vLLM serve options")
    args = parser.parse_args()
    os.environ.setdefault("VLLM_PLUGINS", "ascend,ascend_model_loader,qwen3_14b_pyasc")
    os.execvp("vllm", command(args.model, args.options))


if __name__ == "__main__":
    main()
