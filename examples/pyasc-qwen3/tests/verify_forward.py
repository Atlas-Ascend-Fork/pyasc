# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare standalone prefill and cached decode against an eager HF checkpoint."""

import argparse
import gc

import asc.runtime.config as config
import torch
import torch_npu  # noqa: F401
from transformers import AutoModelForCausalLM

from models.qwen3_8b.prefill_fwd import Qwen3Forward
from models.qwen3_8b.weights import load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    prompt = [9707, 11, 1879, 525, 499, 30]
    ids = torch.tensor([prompt], device="npu")
    hf = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16,
                                              attn_implementation="eager").eval().to("npu")
    cache = None
    refs, forced = [], []
    for _ in range(args.steps + 1):
        out = hf(ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0, -1].float().cpu()
        refs.append(logits)
        forced.append(int(logits.argmax()))
        ids = torch.tensor([[forced[-1]]], device="npu")
    del hf, cache, out
    gc.collect()
    torch.npu.empty_cache()
    pages = (len(prompt) + args.steps + 15) // 16
    fwd = Qwen3Forward(load(args.checkpoint), pages, 16, pages * 16)
    table = torch.arange(pages, device="npu").view(1, -1)
    for step, ref in enumerate(refs):
        tokens = torch.tensor(prompt if step == 0 else [forced[step - 1]], device="npu")
        pos = torch.arange(len(prompt), device="npu") if step == 0 else torch.tensor([len(prompt) + step -
                                                                                      1], device="npu")
        forward = fwd.prefill if step == 0 else fwd.decode
        actual = forward(tokens, pos, pos, table, torch.zeros_like(pos))[-1].float().cpu()
        cos = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
        print(f"step={step} cosine={cos:.6f} top1={actual.argmax().item()} reference={forced[step]}", flush=True)
        if not cos >= 0.999 or actual.argmax().item() != forced[step]:
            raise AssertionError("Standalone logits diverged from reference")


if __name__ == "__main__":
    main()
