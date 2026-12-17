# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Measure warmed fixed-length generation across single-NPU batch and sequence shapes."""

import argparse
import hashlib
import json
import statistics
import time
from importlib import metadata

from qwen4_35b_a3b.model.prompt import chat_inputs


def parse_shape(value):
    try:
        batch, length, steps = map(int, value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected BATCHxINPUTxOUTPUT") from exc
    if min(batch, length, steps) < 1:
        raise argparse.ArgumentTypeError("all shape dimensions must be positive")
    return batch, length, steps


def workloads(args, tokenizer):
    import torch

    if not args.shape:
        yield chat_inputs(tokenizer, args.prompt), args.tokens
        return
    special = set(tokenizer.all_special_ids)
    vocab = torch.tensor([i for i in range(tokenizer.vocab_size) if i not in special])
    for batch, length, steps in args.shape:
        rng = torch.Generator().manual_seed(17)
        ids = vocab[torch.randint(len(vocab), (batch, length), generator=rng)]
        yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, steps


def transformers_runner(args):
    import torch
    from qwen4_35b_a3b.model.inference import generate_tokens
    from qwen4_35b_a3b.model.loader import install_pyasc, load_model

    model = load_model(args.model, eager=args.backend != "transformers")
    if args.backend == "pyasc":
        install_pyasc(model)

    def prepare(inputs, steps):
        device_inputs = {name: tensor.to("npu:0") for name, tensor in inputs.items()}
        width = device_inputs["input_ids"].size(1)

        @torch.inference_mode()
        def generate():
            if args.backend == "pyasc":
                ids, _ = generate_tokens(model, device_inputs, steps, stop_at_eos=False)
                return ids.tolist()
            ids = model.generate(**device_inputs, min_new_tokens=steps, max_new_tokens=steps, eos_token_id=None,
                                 do_sample=False, use_cache=True)
            return ids[:, width:].tolist()

        return generate

    return prepare


def vllm_runner(args, cases):
    from vllm import LLM, SamplingParams

    engine = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1, enforce_eager=True, trust_remote_code=True,
                 enable_prefix_caching=False, max_model_len=max(x["input_ids"].size(1) + steps for x, steps in cases),
                 max_num_seqs=max(x["input_ids"].size(0) for x, _ in cases), gpu_memory_utilization=0.885)

    def prepare(inputs, steps):
        prompts = [{"prompt_token_ids": row} for row in inputs["input_ids"].tolist()]
        sampling = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True, detokenize=False)

        def generate():
            result = engine.generate(prompts, sampling, use_tqdm=False)
            return [list(request.outputs[0].token_ids) for request in result]

        return generate

    return prepare


def measure(args, prepare, inputs, steps, versions):
    batch, length = inputs["input_ids"].shape
    generate = prepare(inputs, steps)
    expected = None
    times = []
    for run in range(args.warmup + args.runs):
        start = time.perf_counter()
        ids = generate()
        elapsed = time.perf_counter() - start
        if len(ids) != batch or any(len(row) != steps for row in ids):
            raise RuntimeError("Unexpected batch size or generation length")
        if expected is not None and ids != expected:
            raise RuntimeError("Inconsistent greedy outputs across runs")
        expected = ids
        if run >= args.warmup:
            times.append(elapsed)
    elapsed = statistics.median(times)
    print(
        json.dumps({
            "backend": args.backend,
            "versions": versions,
            "batch": batch,
            "input_tokens": length,
            "output_tokens_per_request": steps,
            "prompt_sha256": hashlib.sha256(inputs["input_ids"].numpy().tobytes()).hexdigest(),
            "output_ids": expected,
            "seconds": times,
            "median_seconds": elapsed,
            "output_tokens_per_second": batch * steps / elapsed,
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--backend", required=True, choices=("transformers", "transformers-eager", "pyasc", "vllm"))
    parser.add_argument("--prompt", default="请按从小到大的顺序列出前十个素数，用顿号分隔。")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--shape", type=parse_shape, action="append", metavar="BATCHxINPUTxOUTPUT",
                        help="Use seeded token IDs with this shape. Repeat to reuse the loaded model.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if min(args.tokens, args.runs, args.warmup) < 1:
        parser.error("tokens, runs and warmup must be positive")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cases = list(workloads(args, tokenizer))
    prepare = vllm_runner(args, cases) if args.backend == "vllm" else transformers_runner(args)
    versions = {}
    for name in ("torch", "torch-npu", "transformers", "vllm", "vllm-ascend"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    for inputs, steps in cases:
        measure(args, prepare, inputs, steps, versions)


if __name__ == "__main__":
    main()
