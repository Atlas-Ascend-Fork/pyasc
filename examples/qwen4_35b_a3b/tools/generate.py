# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Greedy single-NPU text, image and video generation with stepwise parity."""

import argparse

import torch

from transformers import AutoProcessor, AutoTokenizer

from qwen4_35b_a3b.model.inference import generate_tokens
from qwen4_35b_a3b.model.loader import install_pyasc, load_model
from qwen4_35b_a3b.model.prompt import chat_inputs, media_inputs


def greedy(model, inputs, steps):
    output = model.generate(**inputs, max_new_tokens=steps, do_sample=False, use_cache=True,
                            return_dict_in_generate=True, output_logits=True)
    return output.sequences[:, inputs.input_ids.size(1):], [x.float().cpu() for x in output.logits]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local official BF16 checkpoint, including the Qwen4 tokenizer")
    parser.add_argument("--prompt", default="法国的首都是哪里？请只回答城市名。")
    parser.add_argument("--image", action="append", default=[], help="Local image path, repeat for multiple images")
    parser.add_argument("--video", action="append", default=[], help="Local video path, repeat for multiple clips")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--verify", action="store_true", help="Compare each greedy step with Transformers")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    model = load_model(args.model)
    if args.image or args.video:
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        tokenizer = processor.tokenizer
        inputs = media_inputs(processor, args.prompt, args.image, args.video).to("npu:0")
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        inputs = chat_inputs(tokenizer, args.prompt).to("npu:0")
    if args.verify:
        ref_ids, ref_logits = greedy(model, inputs, args.max_new_tokens)
    install_pyasc(model)
    if args.verify:
        ids, logits = generate_tokens(model, inputs, args.max_new_tokens, output_logits=True)
        if ids.shape != ref_ids.shape or len(logits) != ids.size(1) or len(ref_logits) != ref_ids.size(1):
            raise AssertionError("Different greedy generation lengths or missing step logits")
        for step, (actual, expected) in enumerate(zip(logits, ref_logits, strict=True)):
            same = ids[0, step].item() == ref_ids[0, step].item()
            cos = torch.nn.functional.cosine_similarity(actual, expected).item()
            print(f"step={step} top1_match={same} logits_cosine={cos:.6f}", flush=True)
            if not same or not cos >= 0.99:
                raise AssertionError(f"Greedy parity failed at step {step}")
    else:
        ids, _ = generate_tokens(model, inputs, args.max_new_tokens)
    print(tokenizer.decode(ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
