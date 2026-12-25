# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Start the Qwen3-8B plugin with stream-safe attention graph boundaries."""

import argparse
import json
import os
import sys


def configure_vllm_version():
    """Use the 0.23 runner ABI for its editable +empty build before importing Ascend."""
    from importlib.metadata import version

    if version("vllm") == "0.23.0+empty":
        os.environ.setdefault("VLLM_VERSION", "0.23.0")


def apply_wave1_preset(environ, additional, *, speculative):
    """Fill missing launch options before the worker imports any kernels."""
    environ.setdefault("PYASC_PREFILL_ATTN", "paged_auto")
    environ.setdefault("PYASC_PREFILL_GEMM", "opt")
    environ.setdefault("PYASC_FLASH_VERIFY", "det_splitk")
    environ.setdefault("PYASC_FLASH_VERIFY_CHUNK_PAGES", "32")
    for op in ("QKV", "SWIGLU", "NORM", "HEAD"):
        environ.setdefault("PYASC_P6_" + op, "1")
    environ.setdefault("PYASC_P8_VERIFY_CLEAN", "1")
    if environ["PYASC_PREFILL_GEMM"] == "opt":
        environ.setdefault("PYASC_P8_VERIFY_GEMM", "160")
    environ.setdefault("PYASC_FLASH_DECODE_SPLITS", "1")
    if not speculative:
        additional.setdefault("pyasc_pure_ttft_policy", "balanced")
        return

    # A standalone 4:1 override selects the duplicated-head draft. Rocket
    # requires native heads, so only enable it by default for that layout.
    if environ.setdefault("PYASC_DRAFT_GQA_RATIO", "2") == "2":
        environ.setdefault("PYASC_DRAFT_ROCKET", "1")
    environ.setdefault("PYASC_SPEC_FAST_LOOP", "1")
    additional.setdefault("pyasc_fast_verify_inputs", True)
    additional.setdefault("pyasc_incremental_ngram", True)
    additional.setdefault("pyasc_in_graph_head_max_bucket", 256)
    additional.setdefault("pyasc_in_graph_commit", True)
    if (environ.get("PYASC_SPEC_ADAPTIVE") != "1" and environ.get("PYASC_SPEC_BUCKET_PACK") != "1"
            and "pyasc_spec_policy" not in additional):
        environ.setdefault("PYASC_SPEC_POLICY", "bucket_pack")


def serve_command(argv, attention_ops, *, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("model")
    parser.add_argument("--pyasc-preset", choices=("baseline", "wave1"), help="override PYASC_PRESET (default: wave1)")
    parser.add_argument("--speculative-config", type=json.loads)
    parser.add_argument("--additional-config", type=json.loads, default={})
    parser.add_argument("--pyasc-causal-draft", metavar="CHECKPOINT",
                        help="load Qwen3-0.6B for isolated greedy n-gram misses")
    known, rest = parser.parse_known_args(argv)
    preset = known.pyasc_preset or environ.get("PYASC_PRESET", "wave1")
    if preset not in ("baseline", "wave1"):
        parser.error("PYASC_PRESET must be baseline or wave1")
    spec = known.speculative_config
    graph = {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "splitting_ops": [*attention_ops, "pyasc_qwen3::attention"],
        # Mixed steps often contain a full 1024-token prompt and active
        # one-token decodes. Leave room for those rows in each prefill bucket.
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 128, 512, 1024, 1056, 2048, 2080, 3072, 3104, 4096],
    }
    additional = {"ascend_compilation_config": {"fuse_qknorm_rope": False}}
    flags = [
        "--dtype", "bfloat16", "--max-model-len", "40960", "--max-num-seqs", "32", "--max-num-batched-tokens", "4608",
        "--gpu-memory-utilization", ".80", "--no-enable-prefix-caching"
    ]
    if spec is None:
        if known.pyasc_causal_draft is not None:
            parser.error("--pyasc-causal-draft requires --speculative-config")
        flags += [
            "--async-scheduling", "--scheduler-cls", "adapters.vllm_plugin.whole_prompt_scheduler.WholePromptScheduler"
        ]
    else:
        if spec.get("method") != "ngram":
            parser.error('PyAsc hybrid serving requires method="ngram"')
        spec = {"num_speculative_tokens": 63, "prompt_lookup_min": 1, "prompt_lookup_max": 4, **spec}
        additional.update(pyasc_adaptive_drafts=True, pyasc_single_row_reductions=True, pyasc_wide_draft_max_reqs=16)
        flags += [
            "--no-async-scheduling", "--enforce-eager", "--scheduler-cls",
            "adapters.vllm_plugin.spec_scheduler.QwenSpecScheduler", "--speculative-config",
            json.dumps(spec)
        ]
    additional.update(known.additional_config)
    if preset == "wave1":
        apply_wave1_preset(environ, additional, speculative=spec is not None)
    if environ.get("PYASC_PREFILL_GEMM") == "opt" and environ.get("PYASC_PREFILL_ATTN", "baseline") == "baseline":
        # The dense NZ variant also consumes live attention metadata.
        graph["splitting_ops"].append("pyasc_qwen3::attention_o")
    flags += ["--compilation-config", json.dumps(graph)]
    return [
        "vllm", "serve", known.model, "--worker-cls", "adapters.vllm_plugin.worker.PyAscWorker", *flags,
        "--additional-config",
        json.dumps(additional), *rest
    ], known.pyasc_causal_draft


def main():
    configure_vllm_version()
    from vllm.config import CompilationConfig

    args, checkpoint = serve_command(sys.argv[1:], CompilationConfig._attention_ops)
    if checkpoint is not None:
        os.environ["PYASC_CAUSAL_DRAFT"] = checkpoint
    os.environ["PYASC_OPS"] = "1"
    os.execvp("vllm", args)


if __name__ == "__main__":
    main()
