# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Start the Qwen3-8B plugin with stream-safe attention graph boundaries."""

import json
import os
import sys

from vllm.config import CompilationConfig


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m adapters.vllm_plugin.serve MODEL [vllm serve options]")
    graph = {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "splitting_ops": [*CompilationConfig._attention_ops, "pyasc_qwen3::attention"],
        # Mixed steps often contain a full 1024-token prompt and active
        # one-token decodes. Leave room for those rows in each prefill bucket.
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 128, 512, 1024, 1056, 2048, 2080, 3072, 3104, 4096],
    }
    os.environ["PYASC_OPS"] = "1"
    os.execvp("vllm", [
        "vllm", "serve", sys.argv[1], "--worker-cls", "adapters.vllm_plugin.worker.PyAscWorker", "--compilation-config",
        json.dumps(graph), *sys.argv[2:]
    ])


if __name__ == "__main__":
    main()
