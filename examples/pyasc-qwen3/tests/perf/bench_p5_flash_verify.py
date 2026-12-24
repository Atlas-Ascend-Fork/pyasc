# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""36 distinct attention layers per NPUGraph. No service, model weights or vLLM required."""

import argparse
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import torch

SAMPLE = Path(__file__).resolve().parents[2]
LAYERS = 36
# (batch, q_len, final visible length, graph bucket)
CASES = {
    "c1_1024": (1, 8, 1024, 8),
    "c1_4096": (1, 8, 4096, 8),
    "c8_4096_b64": (8, 8, 4096, 64),
    "c8_4096_b128": (8, 16, 4096, 128),
    "c32_1024_b192": (32, 6, 1024, 192),
    "c32_1024_padded": (32, 5, 1024, 192),
    **{f"c1_40960_q{q}": (1, q, 40960, 1 << (q - 1).bit_length())
       for q in range(1, 9)},
}
MODES = ("baseline", "v2", "v2_splitk", "det_splitk", "auto")


def layout(batch, q_len, ctx, bucket, *, changed=False):
    pages = (ctx + 127) // 128
    table = torch.arange(batch * pages, dtype=torch.int32).view(batch, pages)
    if changed:
        table = table.flip(1)
    slots = torch.full((bucket, ), -1, dtype=torch.int64)
    positions = torch.zeros_like(slots)
    groups = torch.zeros((bucket + 1, 4), dtype=torch.int32)
    start = 0
    for owner in range(batch):
        n = 1 + owner % q_len if changed else q_len
        end = ctx - 127 - owner % 5 if changed else ctx
        pos = torch.arange(end - n, end, dtype=torch.int64)
        positions[start:start + n] = pos
        slots[start:start + n] = table[owner, pos // 128].long() * 128 + pos % 128
        groups[owner + 1] = torch.tensor([owner, start, n, 0])
        start += n
    groups[0] = torch.tensor([batch + (bucket - start + 15) // 16, start, 1, 0])
    for i, p in enumerate(range(start, bucket, 16), batch + 1):
        groups[i] = torch.tensor([0, p, min(16, bucket - p), 0])
    return table, slots, positions, groups


def reference(layer, metadata):
    """FP32 on CPU, with an independent token-level causal mask and NZ-page gather."""
    table, slots, positions, groups = metadata
    q, key, value = (x.cpu() for x in layer)
    result = torch.zeros_like(q, dtype=torch.float32)
    for owner, start, count, _ in groups[1:1 + len(table)].tolist():
        rows = slice(start, start + count)
        indices = table[owner].long()

        def gather(cache):
            return cache[indices].permute(1, 0, 3, 2, 4).reshape(8, -1, 128).float()

        k, v = gather(key), gather(value)
        scores = torch.einsum("rhgd,htd->rhgt", q[rows].float().view(count, 8, 4, 128), k) / 128**0.5
        mask = torch.arange(k.size(1)) > positions[rows, None]
        scores.masked_fill_(mask[:, None, None], -torch.inf)
        result[rows] = torch.einsum("rhgt,htd->rhgd", scores.softmax(-1), v).reshape(count, 32, 128)
    result[slots < 0] = 0
    return result


def check(snapshot, references, metadata):
    got = snapshot[:len(references)].float()
    ref = torch.stack(references)
    assert got[:, metadata[1] < 0].count_nonzero() == 0, "nonzero padding"
    torch.testing.assert_close(got, ref, rtol=0.015, atol=0.012)
    return (got - ref).abs().max().item()


def bf16_delta(actual, baseline, active):
    """Compare active BF16 elements, mapping both zeros to the same ULP rank."""

    def rank(x):
        bits = x.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    if baseline is None:
        return None
    x, y = actual[:, :active], baseline[:, :active]
    distance = (rank(x) - rank(y)).abs()
    return dict(elements=x.numel(), max_abs=(x.float() - y.float()).abs().max().item(),
                unequal_bits=(x.view(torch.int16) != y.view(torch.int16)).sum().item(), max_ulp=distance.max().item(),
                beyond_one_ulp=(distance > 1).sum().item())


def measure(body, samples, replays):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

    npu = torch.npu
    with torch_npu_launch_batch(synchronize=False):
        body()
    npu.synchronize()
    graph = npu.NPUGraph()
    with npu.graph(graph), torch_npu_graph_capture():
        body()
    for _ in range(2):
        graph.replay()
    npu.synchronize()
    begin, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)

    def interval(k):
        begin.record()
        for _ in range(k):
            graph.replay()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) / k

    probe = interval(2)
    loops = replays or max(2, min(160, round(18 / max(probe, 0.001))))
    return graph, loops, [interval(loops) for _ in range(samples)]


def bench_case(name, args):
    from asc.runtime.launcher import torch_npu_launch_batch
    from kernels.attention.flash_verify import flash_verify
    from kernels.attention.flash_verify_opt import allocate_workspace, flash_verify_opt
    from models.qwen3_8b.decode_step import prepare_verify_workspace

    batch, q_len, ctx, bucket = CASES[name]
    host = layout(*CASES[name])
    changed = layout(*CASES[name], changed=True)
    device = args.device
    inputs = tuple(x.to(device) for x in host)
    table, slots, positions, groups = inputs
    metadata = table, slots, positions, groups[1:], groups[0]
    pages = table.numel()

    def bf16(*shape):
        x = torch.empty(shape, device=device, dtype=torch.bfloat16)
        return x.uniform_(-0.025, 0.025) if args.profile_inputs else x.normal_()

    def cache():
        return bf16(pages, 8, 8, 128, 16)

    layers = [(bf16(bucket, 32, 128), cache(), cache()) for _ in range(LAYERS)]
    outputs = [torch.empty_like(q) for q, _, _ in layers]
    refs = [reference(layer, host) for layer in layers[:args.check_layers]]
    changed_ref = [reference(layer, changed) for layer in layers[:args.check_layers]]
    kv_bytes = batch * ctx * 4096 * LAYERS
    baseline = baseline_changed = None
    variants = {"v2_splitk": args.splits, "det_splitk": args.chunk_pages}
    for mode in sorted(args.modes, key=lambda mode: mode != "baseline"):
        for variant in variants.get(mode, (None, )):
            fn = flash_verify_opt
            if mode == "baseline":
                fn = flash_verify
                specs = ((1024, torch.float32), (1024, torch.bfloat16), (128, torch.float32))
                scratch = tuple(torch.empty((20, 2, 64, cols), device=device, dtype=dtype) for cols, dtype in specs)
            elif mode == "v2_splitk":
                scratch = allocate_workspace(bucket, device, splits=variant)
            else:
                scratch = prepare_verify_workspace(bucket, device, mode, max_pages=table.size(1), chunk_pages=variant)
            for target, src in zip(inputs, host):
                target.copy_(src)

            def body():
                for layer, out in zip(layers, outputs):
                    fn(*layer, *metadata, output=out, scratch=scratch)

            graph, loops, times = measure(body, args.samples, args.replays)
            ms = statistics.median(times)

            def snapshot(layout_inputs, *, eager=False):
                for target, src in zip(inputs, layout_inputs):
                    target.copy_(src)
                for x in outputs:
                    x.fill_(float("nan"))
                if eager:
                    with torch_npu_launch_batch(synchronize=False):
                        body()
                else:
                    graph.replay()
                torch.npu.synchronize()
                return torch.stack([x.cpu() for x in outputs])

            # A -> B -> eager B -> A, without recapturing or replacing device buffers.
            original = snapshot(host)
            error = check(original, refs, host)
            updated = snapshot(changed)
            changed_error = check(updated, changed_ref, changed)
            for meta, expected, eager in ((changed, updated, True), (host, original, False)):
                replayed = snapshot(meta, eager=eager)
                assert torch.equal(expected.view(torch.int16),
                                   replayed.view(torch.int16)), (name, mode, variant,
                                                                 "changed vs eager" if eager else "restored replay")
            if mode == "baseline":
                baseline, baseline_changed = original, updated
            record = dict(case=name, mode=mode, splits=getattr(scratch, "splits",
                                                               1), chunk_pages=getattr(scratch, "chunk_pages", 0),
                          tile_pages=getattr(scratch, "tile_pages",
                                             8), tail_only=getattr(scratch, "tail_only",
                                                                   False), batch=batch, q_len=q_len, ctx=ctx,
                          bucket=bucket, layers=LAYERS, ms_36L=ms, us_per_layer=ms * 1000 / LAYERS, samples_ms=times,
                          replays_per_sample=loops, logical_kv_bytes=kv_bytes, effective_kv_GB_s=kv_bytes / ms / 1e6,
                          kv_floor_ms=kv_bytes / 762.7e6, logical_kv_pct_of_peak=100 * kv_bytes / (ms * 762.7e6),
                          checked_layers=len(refs), max_abs=error, changed_replay_max_abs=changed_error,
                          changed_eager_exact=True, restored_replay_exact=True, vs_baseline=bf16_delta(
                              original, baseline,
                              batch * q_len), changed_vs_baseline=bf16_delta(updated, baseline_changed,
                                                                             int(changed[3][0, 1])))
            print(json.dumps(record), flush=True)
            graph = scratch = None
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--splits", type=int, nargs="+", choices=(2, 4, 5), default=[5])
    parser.add_argument("--chunk-pages", type=int, nargs="+", choices=(8, 16, 32), default=[32],
                        help="fixed logical pages per det_splitk chunk (default 32)")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--replays", type=int, default=0, help="0 probes a replay count per case")
    parser.add_argument("--check-layers", type=int, default=LAYERS, choices=range(1, LAYERS + 1))
    parser.add_argument("--profile-inputs", action="store_true", help="use the frozen profile's uniform BF16 inputs")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.replays < 0:
        parser.error("expected samples >= 1 and replays >= 0")
    sys.path.insert(0, str(SAMPLE))
    import torch_npu  # noqa: F401
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    torch.manual_seed(9104)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    results = []
    start = perf_counter()
    for name in args.cases:
        for record in bench_case(name, args):
            results.append(record)
            if args.json:
                args.json.write_text(json.dumps(dict(args=vars(args), results=results), default=str, indent=2),
                                     encoding="utf-8")
        torch.npu.empty_cache()
    print(f"Finished {len(results)} measurements in {perf_counter() - start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
