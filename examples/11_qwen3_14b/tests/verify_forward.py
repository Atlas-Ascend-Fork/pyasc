# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare real BF16 prefill and decode logits with a separate Transformers process."""
import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu  # noqa: F401  # Register the NPU device.


@torch.inference_mode()
def reference(checkpoint, prompt, steps, output):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="eager").eval().to("npu:0")
    ids = torch.tensor([prompt], device="npu:0")
    cache = None
    rows = []
    for _ in range(steps):
        result = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        logits = result.logits[0, -1].float().cpu()
        rows.append(logits)
        ids = torch.tensor([[int(logits.argmax())]], device="npu:0")
    torch.save(torch.stack(rows), output)


@torch.inference_mode()
def verify(checkpoint, prompt, expected):
    from qwen3_14b.kernels.sampling import TopKSampler, greedy
    from qwen3_14b.model.forward import Model
    from qwen3_14b.model.generation import Session

    capacity = len(prompt) + len(expected) - 1
    model = Model(checkpoint, capacity)
    session = Session(model, capacity)
    inputs = prompt
    for step, target in enumerate(expected):
        logits = session.append(inputs)
        actual = logits[0].float().cpu().double()
        target = target.double()
        cosine = torch.nn.functional.cosine_similarity(actual, target, dim=0).item()
        relative = ((actual - target).norm() / target.norm()).item()
        inputs = greedy(logits).tolist()
        if not (inputs == [int(target.argmax())] and cosine >= 0.999 and relative <= 0.04):
            raise AssertionError(f"step {step}: greedy={inputs}, cosine={cosine}, relative L2={relative}")
        print(f"step {step}: token={inputs[0]}, cosine={cosine:.8f}, relative L2={relative:.8g}")
    scores = logits.float().contiguous()
    if TopKSampler(k=1).select(scores)[:, 0].tolist() != inputs:
        raise AssertionError("Top-1 disagrees with greedy decoding")
    sampler = TopKSampler(k=32, seed=19)
    picked = sampler.select(scores)
    candidates = sampler.records[-1]["candidates"][0].long()
    if (len(set(candidates.tolist())) != 32 or int(picked[0, 0]) not in candidates.tolist()
            or not torch.equal(actual[candidates],
                               actual.topk(32).values)):
        raise AssertionError("Invalid Top-32 candidates")
    print("Top-1 and Top-32 passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt-ids", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--reference-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1 or len(args.prompt_ids) + args.steps - 1 > 4224 or any(not 0 <= token < 151936
                                                                             for token in args.prompt_ids):
        parser.error("provide valid IDs and a positive generation length within the model context")
    if args.reference_output:
        reference(args.checkpoint, args.prompt_ids, args.steps, args.reference_output)
        return
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference.pt"
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--reference-output", str(path)], check=True)
        verify(args.checkpoint, args.prompt_ids, torch.load(path, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    main()
