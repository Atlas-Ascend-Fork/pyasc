# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run all 60 AIME 2024/2025 problems against the served Qwen3-8B checkpoint."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18193/v1")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path,
                        help="Reuse predictions from an interrupted EvalScope run directory")
    parser.add_argument("--data", type=Path, help="Optional parent directory of local aime24 and aime25 datasets")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of simultaneous reasoning requests")
    parser.add_argument("--max-tokens", type=int, default=32768)
    args = parser.parse_args()
    datasets = ["aime24", "aime25"]
    generation = {
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": 17,
        "max_tokens": args.max_tokens,
        "timeout": 9000,
        "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
    }
    command = [
        "evalscope",
        "eval",
        "--eval-type",
        "openai_api",
        "--model",
        args.model,
        "--api-url",
        args.base_url,
        "--api-key",
        "local",
        "--eval-batch-size",
        str(args.concurrency),
        "--work-dir",
        str(args.result_dir),
        "--seed",
        "17",
        "--datasets",
        *datasets,
        "--generation-config",
        json.dumps(generation),
    ]
    if args.data:
        command.extend(["--dataset-args", json.dumps({d: {"local_path": str(args.data / d)} for d in datasets})])
    if args.resume_from:
        if not args.resume_from.is_dir():
            parser.error("--resume-from must point to an existing EvalScope run directory")
        command.extend(["--use-cache", str(args.resume_from)])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
