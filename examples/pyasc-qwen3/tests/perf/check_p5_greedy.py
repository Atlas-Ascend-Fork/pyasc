# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare grouped attention modes in a real 36-layer Qwen3 forward with fixed histories."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import asc.runtime.config as config
import torch
import torch_npu  # noqa: F401
from transformers import AutoTokenizer

from bench_p5_flash_verify import CASES, SAMPLE, layout

sys.path.insert(0, str(SAMPLE))
from models.qwen3_8b import prefill_fwd
from models.qwen3_8b.decode_step import prepare_verify_workspace, verify_attention
from models.qwen3_8b.weights import load


def compare(fwd, name, token_ids, device, history):
    batch, count, ctx, bucket = CASES[name]
    pages = ctx // 128
    table, slots, positions, groups = layout(*CASES[name])
    # Reuse the same read-only prefix. Give each request a private copy of the
    # final page so that all modes overwrite just their own causal suffix.
    table[:] = torch.arange(pages)
    table[:, -1] = 320 + torch.arange(batch)
    active = batch * count
    owners = torch.arange(batch).repeat_interleave(count)
    slots[:active] = table[owners, -1].long() * 128 + positions[:active] % 128
    tokens = torch.zeros(bucket, dtype=torch.long)
    tokens[:active] = token_ids[:active]
    tokens, table, slots, positions, groups = (x.to(device) for x in (tokens, table, slots, positions, groups))
    for cache in fwd.caches:
        cache[:, 320:320 + batch].copy_(cache[:, pages - 1:pages].expand(-1, batch, -1, -1, -1, -1))

    results = []
    for mode in ("baseline", "v2", "auto"):
        scratch = prepare_verify_workspace(bucket, device, mode, max_pages=table.size(1))

        def grouped(q, key, value, blocks, owners, ends):
            return verify_attention(q, key, value, blocks, slots, positions, groups[1:], groups[0],
                                    output=torch.empty_like(q), scratch=scratch)

        # Keep the standalone weights, projections, RoPE, KV writes and LM head identical.
        with patch.object(prefill_fwd, "decode_attention", grouped):
            logits = fwd.decode(tokens, positions, slots, table, torch.zeros_like(positions))[:active].cpu().float()
        assert logits.isfinite().all()
        if mode == "baseline":
            baseline = logits
        choices = logits.argmax(-1)
        mismatched = (choices != baseline.argmax(-1)).nonzero().flatten().tolist()
        cosine = torch.nn.functional.cosine_similarity(logits.double(), baseline.double(), dim=-1)
        record = dict(case=name, mode=mode, history=history, active=active, choices=choices.tolist(),
                      mismatched=mismatched, unequal_bits=(logits.view(torch.int32)
                                                           != baseline.view(torch.int32)).sum().item(),
                      max_abs=(logits - baseline).abs().max().item(), min_cosine=cosine.min().item())
        print(history, name, mode, "mismatched", mismatched, "min cosine", record["min_cosine"], flush=True)
        results.append(record)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    text = "\n".join(
        f"Example {i}. There are {i % 71} books on a shelf. How many pairs can you make?" for i in range(3000))
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False))
    questions = ("Consider a different problem. What makes a language easy to learn? "
                 "A good explanation should include examples, assumptions and a way to test them. "
                 "请换一个角度解释，哪些条件会让结论发生变化？\n"
                 "def find_first(values, predicate):\n    for index, value in enumerate(values):\n")
    varied = torch.tensor(tokenizer.encode(questions * 4, add_special_tokens=False))
    fwd = prefill_fwd.Qwen3Forward(load(args.checkpoint, args.device), 352, 128, 40960)
    table = torch.arange(320, device=args.device, dtype=torch.int32).view(1, -1)
    results = []
    # Prefill a single continuous history once, including the last partial query page.
    for start in range(0, 40960, 4096):
        pos = torch.arange(start, start + 4096, device=args.device)
        fwd.prefill(ids[start:start + 4096].to(args.device), pos, pos, table, torch.zeros_like(pos),
                    logit_rows=torch.zeros(1, dtype=torch.long, device=args.device))
        torch.npu.synchronize()
        for name, (_, _, ctx, _) in CASES.items():
            if start < ctx <= start + 4096:
                for history, suffix in (("continuation", ids[ctx:]), ("varied", varied)):
                    results.extend(compare(fwd, name, suffix, args.device, history))
                args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
