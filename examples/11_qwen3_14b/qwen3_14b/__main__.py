# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Generate with Qwen3-14B BF16 on an Ascend NPU")
    parser.add_argument("model_dir", nargs="?", help="local Hugging Face checkpoint directory")
    parser.add_argument("--checkpoint", help="local Hugging Face checkpoint directory")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt-ids", nargs="+", help="token IDs separated by spaces or commas")
    prompt.add_argument("--prompt", help="text to encode with the checkpoint tokenizer")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--backend", choices=("NPU", ), default="NPU")
    parser.add_argument("--max-context", type=int, help="maximum input and output length together")
    args = parser.parse_args()
    if bool(args.model_dir) == bool(args.checkpoint):
        parser.error("provide the checkpoint once, either as a positional argument or with --checkpoint")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    checkpoint = args.model_dir or args.checkpoint
    tokenizer = None
    if args.prompt is not None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    else:
        try:
            ids = [int(token) for part in args.prompt_ids for token in part.split(",")]
        except ValueError:
            parser.error("--prompt-ids expects integer token IDs")
    if not ids:
        parser.error("the prompt must contain at least one token")
    from qwen3_14b.config import HF_MAX_CONTEXT, Qwen3Config
    if any(token < 0 or token >= Qwen3Config.vocab_size for token in ids):
        parser.error("token ID outside the model vocabulary")
    if args.max_context is not None and not len(ids) + args.max_new_tokens <= args.max_context <= HF_MAX_CONTEXT:
        parser.error(f"input and output must fit --max-context (at most {HF_MAX_CONTEXT})")
    capacity = len(ids) + args.max_new_tokens - 1
    device = f"npu:{args.device}" if args.device.isdecimal() else args.device
    if capacity > HF_MAX_CONTEXT:
        parser.error(f"prompt and generation exceed the {HF_MAX_CONTEXT}-position KV limit")
    from qwen3_14b.model.forward import Model
    from qwen3_14b.model.generation import Session

    model = Model(checkpoint, capacity, device)
    generated = Session(model, capacity).generate(ids, args.max_new_tokens)
    result = generated if tokenizer is None else {
        "ids": generated, "text": tokenizer.decode(generated, skip_special_tokens=True)
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
