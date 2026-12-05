# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate text from text, an image or a video on a single NPU with Qwen4-35B-A3B."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoProcessor, AutoTokenizer

from asc.runtime.launcher import Launcher
from checkpoint import load_checkpoint
from experts import install_pyasc
from forward_trace import ForwardTrace
from parity import IndexParity, LayerParity, compare_indexer_inputs, compare_request_states, state_reference
from standalone import greedy_text


def greedy(model, inputs, steps):
    output = model.generate(**inputs, max_new_tokens=steps, do_sample=False, use_cache=True,
                            return_dict_in_generate=True, output_logits=True)
    return output.sequences[:, inputs.input_ids.size(1):], [x.float().cpu() for x in output.logits]


def prepare_inputs(checkpoint, prompt, image=None, video=None):
    content = prompt
    if image or video:
        processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        tokenizer = processor.tokenizer
        kind, path = ("image", image) if image else ("video", video)
        content = [{"type": kind, kind: str(path)}, {"type": "text", "text": prompt}]
    else:
        processor = tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=True,
        return_tensors="pt",
    )
    # The processor uses frame timestamps when expanding the video tokens.
    inputs.pop("video_metadata", None)
    return tokenizer, inputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local official BF16 checkpoint, including the Qwen4 tokenizer")
    parser.add_argument("--prompt")
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image", type=Path, help="Local image to include in the prompt")
    media.add_argument("--video", type=Path, help="Local video to include in the prompt")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--trace-ops", type=Path,
                        help="Write PyTorch dispatches and PyAsc launches by generation phase")
    parser.add_argument("--verify", action="store_true", help="Compare each greedy step with Transformers")
    parser.add_argument("--standalone", action="store_true", help="Use the independent single-request text loop")
    parser.add_argument("--verify-layers", action="store_true", help="Check every decoder output against Transformers")
    parser.add_argument("--verify-forward-layers", action="store_true",
                        help="Compare all decoder rows during ordinary text, image or video generation")
    parser.add_argument("--verify-state", action="store_true",
                        help="Compare interleaved request caches with Transformers")
    parser.add_argument("--verify-indexer", action="store_true", help="Replay real QSA inputs and compression caches")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    if args.verify_layers or args.verify_state:
        args.verify = args.standalone = True
    if args.verify_forward_layers:
        if args.standalone:
            parser.error("--verify-forward-layers requires the model.generate path")
        args.verify = True
    if args.trace_ops is not None and (args.standalone or (args.verify_indexer and not args.verify)):
        parser.error("--trace-ops requires the installed model.generate path")
    visual = args.image or args.video
    if visual and args.standalone:
        parser.error("--standalone, --verify-layers and --verify-state require a text-only input")
    if visual and not visual.is_file():
        parser.error(f"Media file does not exist: {visual}")
    prompt = args.prompt
    if prompt is None:
        prompt = "请描述画面。" if visual else "法国的首都是哪里？请只回答城市名。"
    tokenizer, inputs = prepare_inputs(args.model, prompt, args.image, args.video)
    model = load_checkpoint(args.model)
    inputs = inputs.to("npu:0")
    layers = model.model.language_model.layers
    if args.verify_layers:
        print(f"Prefill tokens={inputs.input_ids.size(1)}", flush=True)
    trace = LayerParity(len(layers)) if args.verify_layers or args.verify_forward_layers else None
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
    audit = ForwardTrace() if args.trace_ops is not None else None
    # Run the audit independently so parity hooks and logits comparisons do not enter its inventory.
    if audit is not None:
        with audit.observe(model):
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        audit.write(args.trace_ops)
    if args.verify:
        launches = Counter()
        launch = Launcher.run

        def counted(launcher, kernel, name, *arguments, **kwargs):
            result = launch(launcher, kernel, name, *arguments, **kwargs)
            launches[name] += 1
            return result

        with (patch.object(Launcher, "run", counted), indices.observe(reference=False) if indices else nullcontext(),
              trace.compare_forwards(layers) if args.verify_forward_layers else nullcontext()):
            if args.standalone:
                ids, logits = greedy_text(model, inputs, args.max_new_tokens, trace.compare if trace else None)
            else:
                ids, logits = greedy(model, inputs, args.max_new_tokens)
        if trace:
            trace.finish(len(ref_logits))
        if indices:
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
        if audit is None:
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        ids = output[:, inputs.input_ids.size(1):]
    print(tokenizer.decode(ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
