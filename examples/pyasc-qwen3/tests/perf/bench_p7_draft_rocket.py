# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare native 2:1 Qwen3-0.6B graphs with and without Draft Rocket.

Run on a free device with --device 0 --draft-model /path/to/draft.
All times are NPUGraph device-event ms. Correctness checks are outside timing.
"""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical device after visibility filtering")
    parser.add_argument("--draft-model", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--no-split-rows", action="store_true", help="Keep one Flash-Verify group on Rocket")
    args = parser.parse_args(argv)
    if args.warmup < 0 or min(args.iters, args.groups) < 1:
        parser.error("Expected nonnegative warmup and positive iters and groups")
    return args


def record(case, **values):
    print(json.dumps(dict(case=case, **values)), flush=True)


def exact(label, a, b):
    if isinstance(a, tuple):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            exact(f"{label}[{i}]", x, y)
        return
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{label} shape or dtype mismatch")
    if a.dtype == torch.bfloat16:
        a, b = a.view(torch.int16), b.view(torch.int16)
    a, b = a.cpu(), b.cpu()
    if not torch.equal(a, b):
        raise AssertionError(f"{label} differs at {int((a != b).sum())} elements")


def check_cache(label, base, rocket):
    # Include stale and unwritten slots. A stray write is a failure too.
    exact(label + "/K", base.keys, rocket.keys)
    exact(label + "/V", base.values, rocket.values)


def capture(fn):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

    with torch_npu_launch_batch(synchronize=False):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        output = fn()
    return graph, output


def event_ms(graph, iters):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def compare(case, pair, args, *, layers=28):
    for graph, _ in pair:
        for _ in range(args.warmup + 1):
            graph.replay()
    torch.npu.synchronize()
    exact(case, pair[0][1], pair[1][1])
    samples = [[], []]
    for i in range(args.groups):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            samples[j].append(event_ms(pair[j][0], args.iters))
    exact(case + "/repeat", pair[0][1], pair[1][1])
    old, new = map(median, samples)
    record(case, layers=layers, baseline_ms=old, rocket_ms=new, saved_ms=old - new, baseline_samples_ms=samples[0],
           rocket_samples_ms=samples[1], bit_exact=True)


def check_proposals(models, ids):
    for m in models:
        m.keys.zero_()
        m.values.zero_()
    for length in (133, 1029, 1031):
        if length != 1031:
            request = object()
        a, b = (m.propose(ids[:length], request, []) for m in models)
        if len(a) != 6 or a != b:
            raise AssertionError(f"{length} proposal mismatch {a} vs {b}")
        exact("refined inputs + outputs", models[0].packed_result, models[1].packed_result)
        check_cache(f"propose/{length}", *models)
        record("proposal", length=length, ids=b, kv_bit_exact=True)
    record("native_vs_rocket", matched=18, total=18)


def full_graphs(models, ids, args):
    for m in models:
        m.prefill_tokens.copy_(ids[:1024])
        m.chunk_tokens[0].copy_(ids[1024:1056])
        m.chunk_start.fill_(1024)
        m.tokens[0].copy_(ids[1024:1032])
        m.start.fill_(1024)
    for name, graph, output in (("1024/prefill_graph", "prefill_graph",
                                 "prefill_output"), ("32/chunk_graph", "chunk_graph", "chunk_output"),
                                ("8/no_logits", "update_graph", "update_output"), ("8/two_pass_block", "graph",
                                                                                   "packed_result")):
        compare(name, [(getattr(m, graph), getattr(m, output)) for m in models], args,
                layers=56 if graph == "graph" else 28)
        check_cache(name, *models)
    pair = [capture(lambda: m._forward(m.tokens, m.start + m.offsets)) for m in models]
    compare("8/single_forward", pair, args)
    check_cache("8/single_forward", *models)

    # Cross a partial page and the boundary between two 1024-token tiles.
    for start in (123, 1017, 1020, 1024):
        for m in models:
            m.start.fill_(start)
            m.graph.replay()
        exact("boundary block", models[0].packed_result, models[1].packed_result)
        check_cache(f"block/{start}", *models)
    record("boundary_blocks", starts=[123, 1017, 1020, 1024], bit_exact=True)


def operations(models, rows, args):
    """28 distinct layer weights/caches per graph, one head per logits graph."""
    from adapters.vllm_plugin.causal_draft import draft_projection
    from kernels.activation.fused_swiglu import fused_swiglu
    from kernels.attention.cube_prefill import attend_packed_heads
    from kernels.attention.flash_verify import flash_verify
    from kernels.embedding import embedding
    from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm
    from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
    from kernels.sampling import greedy
    from models.qwen3_8b.prefill_fwd import prefill_chunk

    def data(*shape):
        return torch.randn(28, *shape, dtype=torch.bfloat16, device="npu")

    prefix = 0 if rows == 1024 else 1024
    positions = torch.arange(prefix, prefix + rows, device="npu")
    tokens = torch.arange(rows, device="npu")
    x, residual, heads = data(rows, 1024), data(rows, 1024), data(rows, 2048)
    packed, gates, activated = data(rows, 4096), data(rows, 6144), data(rows, 3072)

    def measure(label, op, layers=28):

        def run(m):
            for i in range(layers):
                result = op(m, i, m.weights[i])
            return result

        compare(f"{rows}/{label}", [capture(lambda: run(m)) for m in models], args, layers=layers)

    measure("embedding", lambda m, i, w: embedding(m.embeddings, tokens), 1)
    measure("pre_norm", lambda m, i, w: fused_add_rmsnorm(x[i], residual[i] if i else None, w[0]))
    measure("post_norm", lambda m, i, w: fused_add_rmsnorm(x[i], residual[i], w[5]))
    for label, a, idx in (("qkv", x, 1), ("o", heads, 4), ("gate_up", x, 6), ("down", activated, 7)):
        measure(label, lambda m, i, w: draft_projection(a[i], w[idx], rocket=m.rocket))
    measure("swiglu", lambda m, i, w: fused_swiglu(gates[i]))
    measure(
        "mlp", lambda m, i, w: draft_projection(fused_swiglu(draft_projection(x[i], w[6], rocket=m.rocket)), w[7],
                                                rocket=m.rocket))
    measure(
        "prepare_qkv", lambda m, i, w: prepare_qkv(packed[i], w[2], w[3], m.rope, positions, positions, m.keys[i], m.
                                                   values[i], dense_rows=rows if rows == 1024 else 0, gqa_ratio=2))
    if rows == 1024:
        q, k, v = data(16, rows, 128), data(8, rows, 128), data(8, rows, 128)
        measure("attend_packed_heads", lambda m, i, w: attend_packed_heads(q[i], k[i], v[i], rows, gqa_ratio=2))
        measure(
            "prefill_chunk", lambda m, i, w: prefill_chunk(packed[i], w[2], w[3], m.rope, positions, positions, m.keys[
                i], m.values[i], m.table, rows, 0, gqa_ratio=2))
    else:

        def verify(m, i, w):
            groups = ((m._group_desc, m._group_meta) if rows == 8 else (m._chunk_group_desc, m._chunk_group_meta))
            return flash_verify(heads[i].view(rows, 16, 128), m.keys[i], m.values[i], m.table, positions, positions,
                                *groups, gqa_ratio=2, draft_window=8 if m.rocket and rows == 8 else 0)

        measure("flash_verify", verify)
    if rows == 8:
        measure("final_norm", lambda m, i, w: fused_add_rmsnorm(x[i], residual[i], m.norm), 1)
        for live in (8, 5):
            logits = torch.randn(live, 151936, dtype=torch.bfloat16, device="npu")
            measure(f"lm_head_{live}", lambda m, i, w: draft_projection(x[i, :live], m.head, 128), 1)
            measure(f"greedy_{live}", lambda m, i, w: greedy(logits, output_dtype=torch.int64), 1)
            measure(f"lm_greedy_{live}",
                    lambda m, i, w: greedy(draft_projection(x[i, :live], m.head, 128), output_dtype=torch.int64), 1)


def main():
    args = parse_args()
    import torch_npu  # noqa: F401 - register the device
    import asc.runtime.config as config
    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    from adapters.vllm_plugin.causal_draft import QwenCausalDraft

    torch.manual_seed(17)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    record("configuration", device=args.device, checkpoint=str(args.draft_model), gqa_ratio=2,
           split_rows=not args.no_split_rows, warmup=args.warmup, groups=args.groups, iters=args.iters)
    with torch.inference_mode():
        models = (QwenCausalDraft(args.draft_model, gqa_ratio=2, rocket=False),
                  QwenCausalDraft(args.draft_model, gqa_ratio=2, rocket=True, split_rows=not args.no_split_rows))
        ids = torch.randint(0, 151936, (1100, ), generator=torch.Generator().manual_seed(17))
        check_proposals(models, ids)
        full_graphs(models, ids, args)
        for m in models:
            m.prefill_graph.replay()
        for rows in (8, 32, 1024):
            operations(models, rows, args)


if __name__ == "__main__":
    main()
