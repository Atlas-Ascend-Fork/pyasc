# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the OpenAI streaming endpoint, concurrent sampling and early disconnects."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def generate(args, prompt, *, cancel=False, **params):
    payload = dict(model=args.model, prompt=prompt, stream=True, ignore_eos=True, return_token_ids=True,
                   max_tokens=32 if cancel else 8, **params)
    request = Request(
        args.base_url.rstrip("/") + "/v1/completions",
        json.dumps(payload).encode(), {"Content-Type": "application/json"})
    ids = []
    reason = None
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                if not cancel and len(ids) == payload["max_tokens"] and reason == "length":
                    return ids
                raise AssertionError("Unexpected end of generation")
            choice, = json.loads(raw)["choices"]
            token, = choice["token_ids"]
            if not 0 <= token < 151936:
                raise AssertionError("Invalid token ID")
            ids.append(token)
            reason = choice.get("finish_reason")
            if cancel and len(ids) == 2 and reason is None:
                return ids
    raise AssertionError("Missing stream terminator")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-14b")
    args = parser.parse_args()
    prompt = [1, 2, 3]
    expected = generate(args, prompt, temperature=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        greedy = pool.submit(generate, args, prompt, temperature=0)
        top_one = pool.submit(generate, args, prompt, temperature=0.7, top_k=1, seed=19)
        sampled = pool.submit(generate, args, [4, 5, 6], temperature=0.7, top_k=32, top_p=0.9, seed=19)
        cancelled = pool.submit(generate, args, [7, 8, 9], temperature=0, cancel=True)
        if len(cancelled.result()) != 2 or len(sampled.result()) != 8:
            raise AssertionError("Unexpected stream length")
        if greedy.result() != expected or top_one.result() != expected:
            raise AssertionError("Concurrent greedy or Top-1 generation changed")
    if generate(args, prompt, temperature=0) != expected:
        raise AssertionError("Greedy generation changed after disconnect")
    print("Streaming, concurrent sampling and early disconnect checks passed")


if __name__ == "__main__":
    main()
