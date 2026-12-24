# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-NPU A/B checks on the container's logical --device 0."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

START = perf_counter()

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEFAULT_DRAFT = Path("/home/ma-user/work/chase/follow-c132/draft")


def exact(label, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{label}: {a.shape}, {a.dtype} vs {b.shape}, {b.dtype}")
    a, b = a.cpu(), b.cpu()
    if a.dtype == torch.bfloat16:
        a, b = a.view(torch.int16), b.view(torch.int16)
    if not torch.equal(a, b):
        raise AssertionError(f"{label}: {int((a != b).sum())} mismatched elements")


def measure(fn, args):
    for _ in range(args.warmup):
        fn()
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(args.iters):
        fn()
    torch.npu.synchronize()
    return (perf_counter() - start) * 1e6 / args.iters


def record(name, **values):
    print(json.dumps(dict(case=name, **values)), flush=True)


def capture(fn):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

    with torch_npu_launch_batch(synchronize=False):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        output = fn()
    graph.replay()
    torch.npu.synchronize()
    return graph, output


def ints(values):
    return torch.tensor(values, device="npu", dtype=torch.int32)


def rand(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="npu")


def gqa(args):
    from kernels.attention.flash_verify import flash_verify
    from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv

    table = torch.arange(16, device="npu", dtype=torch.int32)[None]
    rope = rand(2048, 128)
    qw, kw = rand(2, 128)
    for rows, start in [(1, 127), (3, 126), (8, 1021), (15, 1024), (16, 1013)]:
        q, kv = rand(rows, 16, 128), rand(rows, 2048)
        packed = torch.cat([q.flatten(1), kv], dim=1)
        doubled = torch.cat([q.repeat_interleave(2, dim=1).flatten(1), kv], dim=1)
        pos = torch.arange(start, start + rows, device="npu")
        desc, meta = ints([[0, 0, rows, 0]]), ints([1, rows, 1, 0])
        key, value = rand(2, 16, 8, 8, 128, 16)
        k_ref, v_ref = key.clone(), value.clone()
        native = prepare_qkv(packed, qw, kw, rope, pos, pos, key, value, gqa_ratio=2)
        legacy = prepare_qkv(doubled, qw, kw, rope, pos, pos, k_ref, v_ref)
        exact("rotated Q", native, legacy[:, ::2])
        exact("NZ K", key, k_ref)
        exact("NZ V", value, v_ref)
        baseline, old = capture(lambda: flash_verify(legacy, k_ref, v_ref, table, pos, pos, desc, meta))
        optimized, new = capture(lambda: flash_verify(native, key, value, table, pos, pos, desc, meta, gqa_ratio=2))
        exact("Flash-Verify", new, old[:, ::2])
        record("flash_verify", rows=rows, start=start, duplicated_us=measure(baseline.replay, args),
               native_us=measure(optimized.replay, args), bit_exact=True)


def synthetic_drafts():
    """Build a matched 28-layer pair in memory. Only Q and its packed layout differ."""
    from adapters.vllm_plugin.causal_draft import QwenCausalDraft
    from asc.runtime.launcher import torch_npu_launch_batch
    from kernels.gemm.pack_weight_dsl import pack_weight

    def weight(*shape):
        return rand(*shape).mul_(0.02)

    class SyntheticDraft(QwenCausalDraft):

        def __init__(self, ratio, layers):
            self.gqa_ratio = ratio
            self.embeddings, self.head, self.norm = embeddings, head_weight, norm
            self.weights = layers
            self._init_runtime(40960, 1000000.0)

    duplicated, native = [], []
    with torch_npu_launch_batch():
        embeddings = weight(151936, 1024)
        head_weight = pack_weight(embeddings, 128)
        norm = torch.ones(1024, dtype=torch.bfloat16, device="npu")
        for _ in range(28):
            q, kv = weight(16, 128, 1024), weight(2048, 1024)
            # Shared projections can be generated directly in their packed layout.
            shared = (norm[:128], norm[:128], weight(1024, 2048), norm, weight(6144, 1024), weight(1024, 3072))
            for layers, query in ((native, q), (duplicated, q.repeat_interleave(2, dim=0))):
                qkv = torch.cat((query.flatten(0, 1), kv))
                layers.append((norm, pack_weight(qkv, 256), *shared))
    return SyntheticDraft(4, duplicated), SyntheticDraft(2, native)


def draft(args):
    if args.draft_model:
        from adapters.vllm_plugin.causal_draft import QwenCausalDraft

        record("draft_weights", source=str(args.draft_model))
        old = QwenCausalDraft(args.draft_model, gqa_ratio=4)
        new = QwenCausalDraft(args.draft_model, gqa_ratio=2)
    else:
        record("draft_weights", source="synthetic", layers=28)
        old, new = synthetic_drafts()

    ids = torch.randint(0, 151936, (1100, ), generator=torch.Generator().manual_seed(17))
    for model in (old, new):
        model.prefill_tokens.copy_(ids[:1024])
        model.prefill_graph.replay()
    exact("prefill output", old.prefill_output, new.prefill_output)
    exact("prefill K", old.keys[:, :8], new.keys[:, :8])
    exact("prefill V", old.values[:, :8], new.values[:, :8])
    record("draft_prefill_1024", duplicated_us=measure(old.prefill_graph.replay, args),
           native_us=measure(new.prefill_graph.replay, args), bit_exact=True)
    request = object()
    for length in (133, 1029, 1031):
        if length == 1029:
            request = object()
        history = ids[:length]
        a = old.propose(history, request, [])
        b = new.propose(history, request, [])
        if len(a) != 6 or a != b:
            raise AssertionError(f"draft length {length}: {a} != {b}")
        exact("two-pass draft inputs and IDs", old.packed_result, new.packed_result)
        record("draft_propose", length=length, ids=b, bit_exact=True)
    record("draft_steady", matched_vs_duplicated=18, duplicated_us=measure(lambda: old.propose(history, request, []),
                                                                           args),
           native_us=measure(lambda: new.propose(history, request, []), args))


def spec_inputs(ids, step):
    """Mirror the FastSyncInputPrep layout, mixing rejection, acceptance and zero drafts."""
    stops, bonuses, targets, candidates = [], [], [], []
    first = 0
    while first < len(ids):
        count = step if first else 1
        end = min(len(ids), first + count)
        bonuses.append(end - 1)
        targets.extend(range(first, end - 1))
        row = ids[first:end - 1]
        if row and len(bonuses) % 2 == 0:
            row[len(row) // 2] ^= 1
        candidates.extend(row)
        stops.append(len(candidates))
        first = end
    widths = [a - b for a, b in zip(stops, [0, *stops])]
    payload = stops + [b + 1 for b in bonuses] + bonuses + list(range(len(ids))) + targets + candidates
    return payload, widths, targets, bonuses, candidates, stops


def head(args):
    from asc.runtime.launcher import torch_npu_launch_batch
    from kernels.gemm.raw_prefill_mm import lm_head_active
    from kernels.gemm.serving_tiles import projection
    from kernels.sampling import greedy, greedy_active
    from kernels.verified_sampling import commit_greedy, commit_greedy_active

    # Random physical panels are already valid packed weights. Row zero tests ties.
    weight = rand(151936, 4096)
    for bucket in args.buckets:
        hidden = rand(bucket, 4096)
        hidden[0].zero_()
        header = ints([0, bucket, 1, 0])
        packed = torch.zeros(bucket * 4, dtype=torch.int32, device="npu")

        def active():
            logits = lm_head_active(hidden, weight, header)
            return logits, greedy_active(logits, header)

        def active_commit():
            _, chosen = active()
            return chosen, commit_greedy_active(chosen, packed, header)

        dense, padded_ids = capture(lambda: greedy(projection(hidden, weight)))
        graph, (logits, ids) = capture(active)
        full, (all_ids, committed) = capture(active_commit)
        lower = max(b for b in (48, 64, 96, 128, 192, 256, 320, 384, 448) if b < bucket)
        for actual, step in [(bucket, 32), (lower + 1, 8), (bucket - 7, 13)]:

            def eager():
                with torch_npu_launch_batch(synchronize=False):
                    ref = projection(hidden[:actual], weight)
                    return ref, greedy(ref)

            ref, wanted = eager()
            payload, widths, targets, bonuses, candidates, stops = spec_inputs(wanted.tolist(), step)
            stride = (max(widths) + 8) // 8 * 8
            meta = SimpleNamespace(num_draft_tokens=widths, max_spec_len=max(widths), cu_num_draft_tokens=ints(stops),
                                   draft_token_ids=ints(candidates), target_logits_indices=ints(targets),
                                   bonus_logits_indices=ints(bonuses))
            expected_commit = commit_greedy(wanted, meta, trim=False)
            header.copy_(ints([0, actual, stride, len(widths)]))
            packed[:len(payload)].copy_(ints(payload))
            graph.replay()
            full.replay()
            exact("padded greedy", wanted, padded_ids[:actual])
            exact("active logits", ref, logits[:actual])
            exact("active greedy", wanted, ids[:actual])
            exact("combined greedy", wanted, all_ids[:actual])
            exact("commit", expected_commit, committed[:len(widths) * stride].view(len(widths), stride))
            record("head", bucket=bucket, actual=actual, eager_us=measure(eager, args),
                   padded_graph_us=measure(dense.replay, args), graph_us=measure(graph.replay, args),
                   graph_commit_us=measure(full.replay, args), bit_exact=True)


def fp32_reference(q, key, value, table):
    """Unpack NZ pages once on CPU and reuse FP32 QK for every prefix."""
    order = table[0].cpu().long()

    def unpack(cache):
        pages = cache.cpu().index_select(0, order)
        return pages.permute(1, 0, 3, 2, 4).reshape(8, -1, 128).float()

    k = unpack(key)
    dots = torch.bmm(q.cpu().float().view(8, 4, 128), k.transpose(1, 2)) / 128**0.5
    v = unpack(value)

    def reference(length):
        if not length:
            return torch.zeros(1, 32, 128)
        p = dots[:, :, :length].softmax(dim=-1)
        return torch.bmm(p, v[:, :length]).view(1, 32, 128)

    return reference


def kv_metrics(length, splits, ordered, tile_pages, us, layers=1):
    """Decimal GB/s. Count KV payload separately from modeled DMA reads, excluding scratch."""
    per_token = 8 * 128 * 2  # one BF16 K or V
    payload = length * 2 * per_token * layers
    full, tail = divmod(length, 128)
    loaded = full * 128 + ((tail + 15) // 16 * 16 if tail <= 64 else 128)
    width = tile_pages * 128
    tiles = (length + width - 1) // width
    prefix = tiles * (splits - 1) // splits * width if ordered else 0
    reads = (loaded * 2 + prefix) * per_token * layers
    return dict(us=round(us, 3), kv_bytes=payload, kv_gb_s=round(payload / (us * 1000), 3), kv_read_bytes=reads,
                kv_read_gb_s=round(reads / (us * 1000), 3))


def cold_decode(args):
    """Time one replay across 36 independent layers. Check every head outside the event interval."""
    lengths = (1024, 4096, 16384, 32768, 40000)
    if args.cold_layout == "sequential":
        for length in lengths:
            # Match the frozen profile's compact, contiguous KV allocation.
            # Keep 32 table columns even at 1K so split dispatch stays enabled.
            pages = (length + 127) // 128
            table = torch.arange(max(32, pages), dtype=torch.int32).npu()[None]
            _cold_graphs(args, [length], table, pages, torch.int64)
    else:
        table = torch.randperm(320, dtype=torch.int32).npu()[None]
        _cold_graphs(args, lengths, table, 320, torch.int32)


def _cold_graphs(args, lengths, table, pages, dtype):
    from kernels.attention.flash_verify import DEFAULT_TILE_PAGES, flash_decode

    refs = {n: [] for n in lengths}
    slots = torch.zeros(1, dtype=dtype, device="npu")
    pos = torch.full_like(slots, lengths[0] - 1)
    query = rand(36, 1, 32, 128)
    layers = []
    for q in query:
        key, value = (rand(pages, 8, 8, 128, 16) for _ in range(2))
        layers.append((q, key, value))
        reference = fp32_reference(q, key, value, table[:, :pages])
        for n in lengths:
            refs[n].append(reference(n))
    graphs = {}
    for mode in ("ordered", "fast"):
        for splits in args.splits:

            def forward():
                return [
                    flash_decode(q, k, v, table, slots, pos, splits=splits, ordered=mode == "ordered")
                    for q, k, v in layers
                ]

            graphs[mode, splits] = capture(forward)

    for length in lengths:
        pos.fill_(length - 1)
        slots.fill_(length - 1)
        expected = torch.cat(refs[length])
        samples = {key: [] for key in graphs}
        for graph, _ in graphs.values():
            for _ in range(args.warmup + 1):
                graph.replay()
        torch.npu.synchronize()
        serial = torch.cat([t.cpu() for t in graphs["ordered", 1][1]])
        for group in range(args.groups):
            for key in (reversed(graphs) if group % 2 else graphs):
                graph, _ = graphs[key]
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(args.iters):
                    graph.replay()
                end.record()
                end.synchronize()
                samples[key].append(start.elapsed_time(end) / args.iters)
        for (mode, splits), (graph, output) in graphs.items():
            actual = torch.cat([t.cpu() for t in output])
            if mode == "ordered" or splits == 1:
                exact(f"{mode}/{splits}/{length}", serial, actual)
            torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.012)
            graph.replay()
            exact("cold repeat", actual, torch.cat([t.cpu() for t in output]))
            values = samples[mode, splits]
            us = median(values) * 1000
            record("cold_decode", context=length, layers=len(layers), mode=mode, splits=splits, layout=args.cold_layout,
                   pages=pages, index_dtype=str(dtype), samples_ms=values, mismatches=int(
                       (actual.view(torch.int16) != serial.view(torch.int16)).sum()),
                   max_abs_vs_decode=(actual.float() - serial.float()).abs().max().item(),
                   max_abs_vs_fp32=(actual.float() - expected).abs().max().item(),
                   **kv_metrics(length, splits, mode == "ordered", DEFAULT_TILE_PAGES, us, len(layers)))


def splitk(args):
    from kernels.attention.flash_verify import DEFAULT_TILE_PAGES, flash_decode, flash_decode_splitk, flash_verify

    table = torch.randperm(320, dtype=torch.int32).npu()[None]
    key, value = rand(2, 320, 8, 8, 128, 16)
    q = rand(1, 32, 128)
    slots, pos = ints([0]), ints([4095])
    desc, meta = ints([[0, 0, 1, 0]]), ints([1, 1, 1, 0])
    reference = fp32_reference(q, key, value, table)
    baseline, ref = capture(lambda: flash_decode(q, key, value, table, slots, pos))
    graphs = {("serial", 1): (baseline, ref)}
    for mode in ("ordered", "fast"):
        for splits in args.splits:
            if splits == 1:
                continue
            graphs[mode, splits] = capture(
                lambda: flash_decode_splitk(q, key, value, table, slots, pos, splits=splits, ordered=mode == "ordered"))
    for length in (0, 1, 128, 129, 1024, 1025, 1152, 2049, 4096, 16384, 32768, 40000, 40960):
        slots.fill_(0 if length else -1)
        pos.fill_(max(0, length - 1))
        baseline.replay()
        verify = flash_verify(q, key, value, table, slots, pos, desc, meta)
        serial = ref.cpu()
        exact("decode vs verify", serial, verify)
        expected = reference(length)
        for (mode, splits), (graph, result) in graphs.items():
            ordered = mode == "ordered"
            label = f"{mode} split {splits}, length {length}"
            if splits > 1:
                graph.replay()
            actual = result.cpu()
            if mode != "fast":
                exact(label, serial, actual)
            if splits > 1 and length >= 4096:
                other = flash_decode_splitk(q, key, value, table, ints([0]), ints([length]), scheduled=False,
                                            splits=splits, ordered=ordered)
                exact(f"unscheduled {label}", actual, other)
            torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.012)
            timing = {}
            if length >= 4096:
                us = measure(graph.replay, args)
                timing = kv_metrics(length, splits, ordered, DEFAULT_TILE_PAGES, us)
            else:
                graph.replay()
            exact(f"repeat {label}", actual, result)
            record("splitk", context=length, mode=mode, splits=splits,
                   max_abs_vs_decode=(actual.float() - serial.float()).abs().max().item(),
                   max_abs_vs_fp32=(actual.float() - expected).abs().max().item(),
                   bit_exact_vs_decode=torch.equal(actual.view(torch.int16), serial.view(torch.int16)), **timing)
    cold_decode(args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "gqa", "draft", "head", "splitk"), default="all")
    parser.add_argument("--device", type=int, default=0, help="Logical device after visibility filtering")
    parser.add_argument("--draft-model", default=os.getenv("DRAFT_MODEL"),
                        help="Qwen3-0.6B directory. Defaults to DRAFT_MODEL, the local draft or synthetic weights")
    parser.add_argument("--warmup", type=int, help="Warmup iterations (all: 1, individual cases: 3)")
    parser.add_argument("--iters", type=int, help="Timed iterations (all: 5, individual cases: 20)")
    parser.add_argument("--groups", type=int, default=5, help="Alternating cold decode timing groups")
    parser.add_argument("--cold-layout", choices=("permuted", "sequential"), default="permuted",
                        help="Random 320-page table or compact contiguous KV pages as in the frozen profile")
    parser.add_argument("--splits", type=int, nargs="+", choices=[1, 2, 4, 5], default=[1, 2, 4, 5])
    parser.add_argument("--buckets", type=int, nargs="+", default=[64, 96, 128, 192, 256],
                        choices=[64, 96, 128, 192, 256, 320, 384, 448, 512])
    args = parser.parse_args(argv)
    if args.warmup is None:
        args.warmup = 1 if args.case == "all" else 3
    if args.iters is None:
        args.iters = 5 if args.case == "all" else 20
    if args.iters < 1 or args.groups < 1 or args.warmup < 0:
        parser.error("expected positive groups/iterations and nonnegative warmup")
    args.splits = list(dict.fromkeys([1, *args.splits]))
    if args.case in ("draft", "all") and not args.draft_model:
        if (DEFAULT_DRAFT / "config.json").is_file() and any(DEFAULT_DRAFT.glob("*.safetensors")):
            args.draft_model = DEFAULT_DRAFT
    return args


def main():
    args = parse_args()
    import torch_npu  # noqa: F401 - register the NPU backend.
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    # Small CPU reductions and prefix references otherwise fan out over all host cores.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with torch.inference_mode():
        for fn in (gqa, draft, head, splitk):
            if args.case in ("all", fn.__name__):
                start = perf_counter()
                torch.manual_seed(17)
                fn(args)
                torch.npu.synchronize()
                torch.npu.empty_cache()
                record("elapsed", section=fn.__name__, seconds=round(perf_counter() - start, 3))
    record("total", selection=args.case, seconds=round(perf_counter() - START, 3), warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
