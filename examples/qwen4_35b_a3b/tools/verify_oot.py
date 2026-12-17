# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Record independent PyAsc generations and check the same requests against vllm serve."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import mimetypes
from pathlib import Path
from urllib.request import Request, urlopen


def check_device_operators():
    """Fail on native NPU computation during the independent forward, including graph capture."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    storage_ops = {
        "alias", "as_strided", "chunk", "clone", "contiguous", "detach", "detach_", "empty", "empty_like",
        "empty_strided", "expand", "flatten", "lift_fresh", "narrow", "new_empty", "permute", "record_stream",
        "reshape", "reshape_as", "resolve_conj", "resolve_neg", "select", "slice", "split", "split_with_sizes",
        "squeeze", "transpose", "unflatten", "unsqueeze", "view", "view_as"
    }

    class CheckOperators(TorchDispatchMode):

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name
            if name.startswith("aten::") and name[6:] in storage_ops:
                return func(*args, **kwargs)
            result = func(*args, **kwargs)
            if name in ("aten::to", "aten::_to_copy", "aten::copy_"):
                src = args[1] if name == "aten::copy_" else args[0]
                if src.device.type != "npu" or result.device.type != "npu" or src.dtype == result.dtype:
                    return result
            if any(isinstance(t, torch.Tensor) and t.device.type == "npu" for t in tree_leaves((args, kwargs, result))):
                raise RuntimeError(f"Unexpected native NPU operator in the PyAsc forward: {func}")
            return result

    return CheckOperators()


def record(args):
    import torch
    from transformers import AutoProcessor
    from qwen4_35b_a3b.model.inference import generate_tokens
    from qwen4_35b_a3b.model.loader import install_pyasc, load_model
    from qwen4_35b_a3b.model.prompt import chat_inputs, media_inputs

    model = load_model(args.model)
    install_pyasc(model)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    runs = []
    media = [([], [])]
    if args.image:
        media.append(([args.image], []))
    if args.video:
        media.append(([], [args.video]))
    if args.image and args.video:
        media.append(([args.image], [args.video]))
    with torch.inference_mode():
        for text in args.prompt or ["The capital of France is", "请写出水的化学式。"]:
            for images, videos in media:
                files = {"image": [str(x.resolve()) for x in images], "video": [str(x.resolve()) for x in videos]}
                inputs = (media_inputs(processor, text, files["image"], files["video"])
                          if images or videos else chat_inputs(processor.tokenizer, text))
                prompt = inputs["input_ids"][0].tolist()
                inputs = inputs.to("npu:0")
                with check_device_operators() if args.check_operators else nullcontext():
                    output, _ = generate_tokens(model, inputs, args.tokens, stop_at_eos=False)
                runs.append(dict(text=text, files=files, prompt=prompt, ids=output[0].tolist()))
    args.reference.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_request(base_url, model, entry):
    content = []
    for kind, paths in entry["files"].items():
        for path in map(Path, paths):
            mime = mimetypes.guess_type(path.name)[0]
            if not mime:
                raise ValueError(f"Unknown media type for {path}")
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            tag = f"{kind}_url"
            content.append({"type": tag, tag: {"url": f"data:{mime};base64,{data}"}})
    body = dict(model=model, max_tokens=len(entry["ids"]), temperature=0, ignore_eos=True, return_token_ids=True)
    if content:
        content.append({"type": "text", "text": entry["text"]})
        body.update(messages=[{"role": "user", "content": content}], chat_template_kwargs={"reasoning_effort": "off"})
        endpoint = "/v1/chat/completions"
    else:
        body["prompt"] = entry["prompt"]
        endpoint = "/v1/completions"
    request = Request(base_url.rstrip("/") + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    choice = result["choices"][0]
    prompt = result.get("prompt_token_ids", choice.get("prompt_token_ids"))
    actual = choice.get("token_ids")
    media = [kind for kind, paths in entry["files"].items() if paths]
    return dict(media=media, prompt_tokens=len(entry["prompt"]), equal_output=actual == entry["ids"],
                equal_prompt=prompt == entry["prompt"], expected=entry["ids"], actual=actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("record", help="Run independent inference in the standalone Transformers environment")
    create.add_argument("--model", required=True)
    create.add_argument("--reference", type=Path, required=True)
    create.add_argument("--prompt", action="append")
    create.add_argument("--image", type=Path)
    create.add_argument("--video", type=Path)
    create.add_argument("--tokens", type=int, default=8)
    create.add_argument("--check-operators", action="store_true", help="Reject native NPU arithmetic during generation")
    check = sub.add_parser("check", help="Replay locally saved references against the real engine")
    check.add_argument("--model", required=True)
    check.add_argument("--base-url", default="http://127.0.0.1:8000")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--concurrency", type=int, default=1, help="Concurrent HTTP requests. References use batch 1.")
    args = parser.parse_args()
    if args.action == "record":
        if args.tokens <= 0:
            parser.error("--tokens must be positive")
        record(args)
    else:
        if args.concurrency < 1:
            parser.error("--concurrency must be positive")
        entries = json.loads(args.reference.read_text(encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(lambda e: check_request(args.base_url, args.model, e), entries))
        print(json.dumps(results, ensure_ascii=False, indent=2))
        if not entries or not all(r["equal_output"] and r["equal_prompt"] for r in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
