# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Greedy single-NPU text generation and stepwise parity for Qwen4-35B-A3B."""

import argparse
from collections import Counter
from contextlib import nullcontext
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from asc.runtime.launcher import Launcher
from checkpoint import load_checkpoint
from experts import install_pyasc
from parity import IndexParity, LayerParity, compare_indexer_inputs, compare_request_states, state_reference
from standalone import greedy_text


def greedy(model, inputs, steps):
    output = model.generate(**inputs, max_new_tokens=steps, do_sample=False, use_cache=True,
                            return_dict_in_generate=True, output_logits=True)
    return output.sequences[:, inputs.input_ids.size(1):], [x.float().cpu() for x in output.logits]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local official BF16 checkpoint, including the Qwen4 tokenizer")
    parser.add_argument("--prompt", default="法国的首都是哪里？请只回答城市名。")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--verify", action="store_true", help="Compare each greedy step with Transformers")
    parser.add_argument("--standalone", action="store_true", help="Use the independent single-request text loop")
    parser.add_argument("--verify-layers", action="store_true", help="Check every decoder output against Transformers")
    parser.add_argument("--verify-state", action="store_true",
                        help="Compare interleaved request caches with Transformers")
    parser.add_argument("--verify-indexer", action="store_true", help="Replay real QSA inputs and compression caches")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    if args.verify_layers or args.verify_state:
        args.verify = args.standalone = True
    model = load_checkpoint(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=True,
        return_tensors="pt",
    ).to("npu:0")
    layers = model.model.language_model.layers
    if args.verify_layers:
        print(f"Prefill tokens={inputs.input_ids.size(1)}", flush=True)
    trace = LayerParity(len(layers)) if args.verify_layers else None
    indices = IndexParity(layers) if args.verify_layers else None
    if args.verify or args.verify_indexer:
        with (compare_indexer_inputs(model) if args.verify_indexer else nullcontext(),
              trace.record(layers) if trace else nullcontext(),
              indices.observe(reference=True) if indices else nullcontext()):
            ref_ids, ref_logits = greedy(model, inputs, args.max_new_tokens)
        if not args.verify:
            print(tokenizer.decode(ref_ids[0].tolist(), skip_special_tokens=True))
            return
    if args.verify_state:
        eos = tokenizer.eos_token_id
        device = inputs.input_ids.device
        prompts = [(torch.tensor([p], device=device), torch.tensor([c], device=device))
                   for p, c in (([42, 43, eos, 44, 45, 46], [47, 48]), ([51], [eos, 52]))]
        references = state_reference(model, prompts)
    install_pyasc(model)
    if args.verify_state:
        compare_request_states(model, prompts, references)
    if args.verify:
        launches = Counter()
        launch = Launcher.run

        def counted(launcher, kernel, name, *arguments, **kwargs):
            result = launch(launcher, kernel, name, *arguments, **kwargs)
            launches[name] += 1
            return result

        with (patch.object(Launcher, "run", counted), indices.observe(reference=False) if indices else nullcontext()):
            if args.standalone:
                ids, logits = greedy_text(model, inputs, args.max_new_tokens, trace.compare if trace else None)
            else:
                ids, logits = greedy(model, inputs, args.max_new_tokens)
        if trace:
            trace.finish(len(ref_logits))
            indices.finish(len(ref_logits))
        print(f"PyAsc launches: {dict(launches)}", flush=True)
        for step, (actual, expected) in enumerate(zip(logits, ref_logits)):
            same = ids[0, step].item() == ref_ids[0, step].item()
            cos = torch.nn.functional.cosine_similarity(actual, expected).item()
            print(f"step={step} top1_match={same} logits_cosine={cos:.6f}", flush=True)
            if not same or not cos >= 0.99:
                raise AssertionError(f"Greedy parity failed at step {step}")
        if ids.shape != ref_ids.shape:
            raise AssertionError("Different greedy generation lengths")
    elif args.standalone:
        ids, _ = greedy_text(model, inputs, args.max_new_tokens)
    else:
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        ids = output[:, inputs.input_ids.size(1):]
    print(tokenizer.decode(ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
