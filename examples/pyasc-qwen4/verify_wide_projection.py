# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Isolate wide BF16 projections on a single loaded Qwen4 text checkpoint."""

import argparse
import json
import os
from collections import deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F


def error_stats(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"Incompatible tensors: {actual.shape}/{actual.dtype}, "
                         f"{expected.shape}/{expected.dtype}")
    actual, expected = (v.detach().cpu() for v in (actual, expected))
    a, b = (v.float().reshape(-1, v.shape[-1]) for v in (actual, expected))
    if not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Nonfinite activation")
    delta = a - b
    cosine = torch.where((a == b).all(-1), 1., F.cosine_similarity(a, b, dim=-1))
    stats = dict(elements=a.numel(), changed=int(delta.count_nonzero()), max_abs=delta.abs().max().item(),
                 rms=delta.square().mean().sqrt().item(), min_cosine=cosine.min().item())
    if actual.dtype == torch.bfloat16:
        # Map finite BF16 encodings to increasing integers with both zeros at 0.
        def ordered(v):
            bits = v.contiguous().view(torch.int16).int()
            return torch.where(bits < 0, -32768 - bits, bits)

        ulps = (ordered(actual) - ordered(expected)).abs()
        stats.update(max_ulp=int(ulps.max()), over_one_ulp=int((ulps > 1).sum()))
    return stats


def reduction_probe(x, weight, expected, actual):
    """Sample real rows/columns at full K. CPU FP32 block orders are diagnostic controls."""
    rows = x.reshape(-1, x.size(-1))
    ri = sorted({0, len(rows) // 2, len(rows) - 1})
    ci = sorted({0, weight.size(0) // 2, weight.size(0) - 1})
    a, b = rows[ri].cpu().float(), weight[ci].cpu().float()
    products = a[:, None, :] * b
    parts = [part.sum(-1) for part in products.split(256, dim=-1)]
    exact = products.double().sum(-1).bfloat16()
    samples = {"fp64_sum_once_bf16": exact}
    for name, blocks in (("forward_fp32", parts), ("reverse_fp32", reversed(parts))):
        total = torch.zeros_like(parts[0])
        for block in blocks:
            total += block
        samples[name] = total.bfloat16()
    partial = torch.zeros_like(exact)
    for block in parts:
        partial = (partial.float() + block).bfloat16()
    samples["round_each_256"] = partial

    def sample(y):
        return y.reshape(len(rows), -1)[ri][:, ci].cpu()

    samples["cube"] = sample(actual)
    ref = sample(expected)
    return dict(rows=ri, columns=ci, native=ref.tolist(),
                values={name: value.tolist()
                        for name, value in samples.items()})


def replay(model, prompt, tokens, steps, enter_step, observe_logits):
    cache = None
    ids = prompt
    for step in range(steps + 1):
        enter_step(step)
        result = model(input_ids=ids, use_cache=True, cache=cache, logits_to_keep=1)
        scores = result.logits[:, -1]
        observe_logits(step, scores)
        cache = result.cache
        if cache is None:
            raise ValueError("Model did not produce a decode cache")
        if step < steps:
            if step == len(tokens):
                tokens.append(scores.argmax(-1, keepdim=True))
            ids = tokens[step]


def wide_linears(text):
    return {
        name: module
        for name, module in text.named_modules()
        if isinstance(module, torch.nn.Linear) and module.in_features > 2048 and module.bias is None
        and module.weight.dtype == torch.bfloat16
    }


@torch.inference_mode()
def verify(model, prompt, steps, candidate, emit, *, shape=None, phase=None, other_candidate=None, exact=False):
    text = model.model.language_model
    wide = wide_linears(text)
    if not wide or prompt.shape[1] < 2 or steps < 1:
        raise ValueError("Expected wide BF16 text projections, a multi-token prefill and cached decode")
    emit(dict(kind="inventory", modules={n: list(m.weight.shape) for n, m in wide.items()}))
    trace, tokens = deque(), []
    compared = False
    failed = False
    step = 0
    called = set()
    sampled = set()
    boundaries = set()

    def enter(i):
        nonlocal step
        step = i

    def record(kind, name, y):
        nonlocal failed
        key = (step, kind, name)
        y = y.detach().cpu()
        if not compared:
            trace.append((key, y.clone()))
            return
        if not trace or trace[0][0] != key:
            raise ValueError(f"Incomplete or reordered trace at {key}")
        _, ref = trace.popleft()
        if key in boundaries:
            raise ValueError(f"Duplicate decoder boundary at {key}")
        boundaries.add(key)
        if kind == "route":
            if y.shape != ref.shape or y.shape[-1] != 8:
                raise ValueError(f"Unexpected Top-8 shape at {key}")
            order = (y != ref).any(-1)
            sets = (y.sort(-1).values != ref.sort(-1).values).any(-1)
            stats = dict(rows=sets.numel(), changed_sets=int(sets.sum()), changed_order=int(order.sum()),
                         order_only=int((order & ~sets).sum()))
            if order.any():
                row = int(order.reshape(-1).nonzero()[0].item())
                stats.update(first_changed_row=row, native_ids=ref.reshape(-1, 8)[row].tolist(),
                             candidate_ids=y.reshape(-1, 8)[row].tolist())
            if sets.any():
                row = int(sets.reshape(-1).nonzero()[0].item())
                stats.update(first_changed_set_row=row, native_set_row_ids=ref.reshape(-1, 8)[row].tolist(),
                             candidate_set_row_ids=y.reshape(-1, 8)[row].tolist())
            failed |= bool((order if exact else sets).any())
        else:
            stats = error_stats(y, ref)
            failed |= stats["changed"] != 0 if exact else stats["min_cosine"] < 0.99
            if kind == "logits":
                stats["same_top1"] = bool(y.argmax(-1).equal(ref.argmax(-1)))
                stats.update(native_top1=ref.argmax(-1).tolist(), candidate_top1=y.argmax(-1).tolist())
                failed |= not stats["same_top1"]
        emit(dict(step=step, kind=kind, name=name, **stats))

    def wrap(name, module):

        def forward(x):
            nonlocal failed
            native = F.linear(x, module.weight)
            current_phase = "decode" if step else "prefill"
            called.add((step, name))
            weight_shape = tuple(module.weight.shape)
            if (shape is not None and shape != weight_shape) or (phase is not None and phase != current_phase):
                return native
            y = candidate(x, module.weight)
            stats = error_stats(y, native)
            if exact and stats["changed"]:
                failed = True
            emit(
                dict(step=step, kind="projection", name=name, weight=weight_shape, rows=x.numel() // x.size(-1),
                     **stats))
            key = (current_phase, *weight_shape)
            if key not in sampled:
                sampled.add(key)
                emit(
                    dict(step=step, kind="reduction_probe", name=name, weight=weight_shape,
                         **reduction_probe(x, module.weight, native, y)))
            if other_candidate is not None:
                other = other_candidate(x, module.weight)
                emit(
                    dict(step=step, kind="same_input", name=name, weight=weight_shape,
                         other_vs_native=error_stats(other, native), other_vs_first=error_stats(other, y)))
                return native
            return y

        return forward

    with ExitStack() as hooks:
        for i, layer in enumerate(text.layers):
            hooks.callback(
                layer.mlp.gate.register_forward_hook(lambda m, args, y, i=i: record("route", i, y[2])).remove)
            hooks.callback(layer.register_forward_hook(lambda m, args, y, i=i: record("layer", i, y)).remove)

        def logits(i, y):
            record("logits", "lm_head", y)

        replay(model, prompt, tokens, steps, enter, logits)
        emit(dict(kind="replay_inputs", decode_token_ids=[t.cpu().tolist() for t in tokens]))
        compared = True
        for name, module in wide.items():
            hooks.enter_context(patch.object(module, "forward", wrap(name, module)))
        replay(model, prompt, tokens, steps, enter, logits)

    if trace:
        raise ValueError("Unconsumed reference outputs")
    for s in range(steps + 1):
        for i in range(len(text.layers)):
            if (s, "route", i) not in boundaries or (s, "layer", i) not in boundaries:
                raise ValueError(f"Missing decoder boundary at step={s}, layer={i}")
    missing = [(s, n) for s in range(steps + 1) for n in wide if (s, n) not in called]
    emit(
        dict(kind="summary", decode_steps=steps, prefill_tokens=prompt.size(1), missing=missing,
             passed=not (failed or missing)))
    return not (failed or missing)


def main():
    from asc.runtime import config
    from checkpoint import Qwen4OnNPU
    from projection import projection, wide_projection
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--prompt", default="请按从小到大的顺序列出前十个素数。")
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--writeback", choices=("fp32", "bf16", "default"), default="fp32")
    parser.add_argument("--report", required=True)
    parser.add_argument("--isolate", action="store_true",
                        help="Test each real weight shape separately in prefill and cached decode")
    parser.add_argument("--compare-writebacks", action="store_true",
                        help="Measure both Cube outputs on identical native activations and propagate native results")
    args = parser.parse_args()
    if args.decode_steps < 1:
        parser.error("--decode-steps must be positive")
    if args.compare_writebacks and args.writeback == "default":
        parser.error("--compare-writebacks requires a Cube writeback mode")
    torch.npu.set_device(0)
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    config.set_platform(config.Backend.NPU, device_id=0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=True,
        return_tensors="pt",
    ).input_ids.to("npu:0")
    model, info = Qwen4OnNPU.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "npu:0"},
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "conversion_errors", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"Incomplete checkpoint load ({key}): {info[key]}")
    path = Path(args.report)
    cases = [(None, None)]
    if args.isolate:
        shapes = sorted({tuple(m.weight.shape) for m in wide_linears(model.model.language_model).values()})
        cases = [(shape, stage) for shape in shapes for stage in ("prefill", "decode")]
    exact = args.writeback == "default"
    candidate = wide_projection if exact else partial(projection, cube_bf16_output=args.writeback == "bf16")
    other = partial(projection, cube_bf16_output=args.writeback != "bf16") if args.compare_writebacks else None
    failed_reports = []
    for shape, phase in cases:
        dest = path if shape is None else path.with_name(f"{path.stem}-{shape[0]}x{shape[1]}-{phase}{path.suffix}")
        with dest.open("w", encoding="utf-8") as report:

            def emit(row):
                print(json.dumps(row, allow_nan=False), file=report, flush=True)

            emit(
                dict(kind="run", writeback=args.writeback, model=args.model, input_ids=ids.tolist(),
                     torch_version=torch.__version__, shape=shape, phase=phase, shadow=args.compare_writebacks))
            ok = verify(model.eval(), ids, args.decode_steps, candidate, emit, shape=shape, phase=phase,
                        other_candidate=other, exact=exact)
            if not ok:
                failed_reports.append(str(dest))
    if failed_reports:
        raise SystemExit("Wide projection parity failed: " + ", ".join(failed_reports))


if __name__ == "__main__":
    main()
