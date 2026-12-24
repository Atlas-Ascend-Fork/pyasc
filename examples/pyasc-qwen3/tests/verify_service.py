# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify that both cold and replayed vLLM requests match standalone/HF greedy token IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import Request, urlopen


def verify_long_prompts(tokenizer_path, complete):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    text = ("The engineer recorded the following values: three, five, eleven, and seventeen. " * 100 +
            "How many distinct values were recorded?")
    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_dict=False)
    # Four greedy steps from the BF16 Transformers CPU SDPA reference.
    expected = [1654, 525, 2661, 264]
    for size in (129, 511, 1024):
        real = ids[:size - 35] + ids[-35:]
        assert complete(real) == expected
    periodic = [100, 200, 300, 400]
    for prompt, golden in ((periodic * 256, periodic), (real, expected), (periodic * 256, periodic)):
        actual = complete(prompt)
        if actual != golden:
            raise AssertionError(f"1024-token replay: got {actual}, expected {golden}")
    print("Long prompts and alternating 1024-token replays matched", flush=True)


def verify_wide_windows(complete):
    # The HF BF16 eager model matched all 64 next-token argmax decisions
    # at each offset, including histories crossing 128-token KV pages.
    def check(size):
        sequence = ([100, 200, 300, 400] * ((size + 67) // 4))[:size + 64]
        actual = complete(sequence[:size], 64)
        if actual != sequence[size:]:
            raise AssertionError(f"64-token window disagrees with HF at prompt length {size}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, (124, 127, 130, 255, 1023, 1024, 1025, 4095)))
    print("Eight 64-token windows matched HF across page boundaries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18193")
    parser.add_argument("--model", required=True)
    parser.add_argument("--long-tokenizer", help="Validate long prompts using this local Qwen3 tokenizer")
    parser.add_argument("--wide-windows", action="store_true",
                        help="Check 64 greedy outputs on eight HF-confirmed periodic prompts (up to 4095 tokens)")
    args = parser.parse_args()
    # Generated with the BF16 Transformers eager reference used by verify_forward.
    prompt = [9707, 11, 1879, 525, 499, 30]
    expected = [358, 2776, 14589, 11, 714, 358, 646, 944, 3535, 1128, 498, 2299, 10161]

    def complete(ids, max_tokens=4):
        body = json.dumps(
            dict(model=args.model, prompt=ids, temperature=0, max_tokens=max_tokens, return_token_ids=True)).encode()
        request = Request(args.base_url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as response:
            return json.load(response)["choices"][0]["token_ids"]

    def verify(prefix):
        tokens = complete(prompt + expected[:prefix])
        if tokens != expected[prefix:prefix + 4]:
            raise AssertionError(f"Prefix {prefix}: got {tokens}, expected {expected[prefix:prefix+4]}")
        return tokens

    print("single", verify(0), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        print("concurrent", list(pool.map(verify, (0, 3, 6, 9))), flush=True)
    if args.long_tokenizer:
        verify_long_prompts(args.long_tokenizer, complete)
    if args.wide_windows:
        verify_wide_windows(complete)


if __name__ == "__main__":
    main()
