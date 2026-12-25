# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Attention-only 910B4 A/B. Run from examples/pyasc-qwen3 with PYTHONPATH=.

The default CPU FP32 oracle checks every output. --ref-rows N samples N
query positions per request, still using every head and the entire prefix.
Device comparisons always cover every output. No model weights are needed.
--compare ablation holds NZ pages and KV_TILE=512 fixed and successively
enables the v2 Vector path, cross-job overlap, four-core GQA scheduling,
and finally the two-head L1 reuse kernel.
--compare v3 defaults to 1k, 4k, 40k and 40k-3136. It checks v2 and strict
v3 against dense and FP32, then times the v3 Cube without Vector work.
Precision failures are reported after all requested cases.

--fast selects a fixed Layer-1 gate. Compare all BF16 outputs to packed
dense attention (rtol=0, atol=1e-3), skipping the FP32 oracle and eager loop.
Report causal QK+PV TFLOP/s and extrapolate graph time per layer to 36 layers.
"""

import argparse
from functools import partial
import math
import time
from unittest.mock import patch

import torch

CASES = {
    "1k": (1, 1024, 0),
    "4k": (1, 4096, 0),
    "8k": (1, 4096, 4096),
    "20k": (1, 4096, 16384),
    "36k": (1, 4096, 32768),
    "40k": (1, 4096, 36864),
    "40k-3136": (1, 3136, 36864),
    "batch": (2, 1024, 128),
    "tail": (1, 192, 128),
    "batch-tail": (2, 192, 128),
    "offset": (2, 576, 448),
}
FAST_CHUNK = 4096
FAST_CASES = {"4k_fresh": 0, "4k_chunk": 4096, "40k_tail": 36864}
FAST_PREFIXES = range(0, 40960, FAST_CHUNK)
V3_CASES = ("1k", "4k", "40k", "40k-3136")


def inputs(batch, count, prefix):
    """Create independent logical heads and shuffled, padded physical pages."""
    rng = torch.Generator().manual_seed(2026 + count + prefix)
    length = count + prefix
    pages = (length + 127) // 128
    q = torch.randn(batch * 32, count, 128, generator=rng).bfloat16()
    kv = torch.randn(2, batch, 8, pages * 128, 128, generator=rng).bfloat16()
    kv[:, :, :, length:] = float("nan")
    table = torch.full((batch, pages + 3), -1, dtype=torch.int32)
    order = torch.randperm(batch * pages, generator=rng)
    table[:, :pages] = order.view(batch, pages)
    physical = torch.empty((2, batch * pages, 8, 8, 128, 16), dtype=torch.bfloat16)
    logical = kv.view(2, batch, 8, pages, 128, 8, 16).permute(0, 1, 3, 2, 5, 4, 6)
    physical[:, order] = logical.flatten(1, 2)
    dense = kv[:, :, :, :length].reshape(2, batch * 8, length, 128).contiguous()
    return q, dense, physical, table


def reference(q, dense, prefix, ref_rows):
    """Bound temporary storage to one GQA group and 128 query positions."""
    count = q.size(1)
    batch = q.size(0) // 32
    rows = torch.arange(count)
    if 0 < ref_rows < count:
        rows = torch.linspace(0, count - 1, ref_rows).round().long()
    result = torch.empty(batch, len(rows), 32, 128, dtype=torch.float32)
    keys = torch.arange(prefix + count)
    for group in range(batch * 8):
        b, head = divmod(group, 8)
        k, v = dense[:, group].float()
        q4 = q[group * 4:group * 4 + 4].float()
        for start in range(0, len(rows), 128):
            pos = rows[start:start + 128]
            end = prefix + int(pos[-1]) + 1
            logits = (q4[:, pos].flatten(0, 1) @ k[:end].T).view(4, len(pos), end)
            logits.mul_(128**-0.5)
            logits.masked_fill_(keys[None, :end] > prefix + pos[:, None], -torch.inf)
            out = logits.softmax(-1).flatten(0, 1) @ v[:end]
            result[b, start:start + len(pos), head * 4:head * 4 + 4] = out.view(4, len(pos), 128).transpose(0, 1)
    return rows, result


def graph_time(fn, output, warmup, iters):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

    # Compile the exact specialization and initialize mask/bounds outside capture.
    with torch_npu_launch_batch(synchronize=False):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        fn()
    if output is not None:
        output.fill_(float("nan"))
    for _ in range(warmup):
        graph.replay()
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iters):
        graph.replay()
    stop.record()
    stop.synchronize()
    us = start.elapsed_time(stop) * 1000 / iters
    if not math.isfinite(us) or us <= 0:
        raise RuntimeError(f"Invalid NPUGraph replay interval {us} us")
    return us, output.cpu() if output is not None else None


def eager_40k(name, paged_cube_prefill, q, physical, table, output, expected):
    """Enqueue ten chunks x 36 attention layers with one final event wait."""
    from asc.runtime import launcher
    from asc.runtime.launcher import torch_npu_launch_batch

    # Independent 160 MiB caches, identical contents. Reuse Q and the output
    # buffer to isolate attention allocations. All page tables are already live.
    layers = [physical.unbind(0)] + [physical.clone().unbind(0) for _ in range(35)]
    prefixes = range(0, 40960, 4096)
    with torch_npu_launch_batch(synchronize=False):
        for prefix in prefixes:
            paged_cube_prefill(q, *layers[0], table, prefix, output, packed_query=True)
    output.fill_(float("nan"))
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_stats()
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    host = time.perf_counter()
    stream_type = type(torch.npu.current_stream())
    with (patch.object(stream_type, "synchronize", autospec=True, side_effect=stream_type.synchronize) as
          stream_sync, patch.object(launcher.rt, "synchronize", wraps=launcher.rt.synchronize) as
          runtime_sync, torch_npu_launch_batch(synchronize=False)):
        for prefix in prefixes:
            for key, value in layers:
                paged_cube_prefill(q, key, value, table, prefix, output, packed_query=True)
    enqueue_ms = (time.perf_counter() - host) * 1000
    stop.record()
    stop.synchronize()
    after = torch.npu.memory_stats()
    retries = (after["num_alloc_retries"] - before["num_alloc_retries"] if "num_alloc_retries" in before else None)
    peak = (after["allocated_bytes.all.peak"] - before["allocated_bytes.all.current"]) / 2**20
    reserved = (after["reserved_bytes.all.current"] - before["reserved_bytes.all.current"]) / 2**20
    print(
        f"{name} eager 40K 10x36  device={start.elapsed_time(stop):.2f}ms  enqueue={enqueue_ms:.2f}ms  "
        f"peak_extra={peak:.2f}MiB  reserved_delta={reserved:.2f}MiB  "
        f"allocator_retries={retries if retries is not None else 'unavailable'}  "
        f"stream_syncs={stream_sync.call_count}  runtime_syncs={runtime_sync.call_count}", flush=True)
    if stream_sync.call_count or runtime_sync.call_count:
        raise AssertionError("A paged launch synchronized during the eager loop")
    torch.testing.assert_close(output.cpu().float(), expected.float(), rtol=0, atol=1e-3)
    if retries:
        raise AssertionError(f"Allocator retried {retries} times during the eager loop")


def variants(q, dense, physical, table, out, count, prefix, compare):
    from kernels.attention import cube_prefill as base
    from kernels.attention import cube_prefill_opt as opt
    from kernels.attention import cube_prefill_v2 as v2
    from kernels.attention.paged_prefill import paged_cube_prefill

    packed = (q, *dense, count, prefix)
    cache = (q, *physical, table, prefix)
    control = "baseline" if compare == "fast" else "dense"
    runs = {control: partial(base.attend_packed_heads, *packed, output=out)}
    if compare == "v3":
        from kernels.attention import cube_prefill_v3 as v3

        runs["paged_v2"] = partial(v2.paged_cube_prefill, *cache, output=out, packed_query=True)
        runs["paged_v3"] = partial(v3.paged_cube_prefill, *cache, output=out, packed_query=True)
        runs["iso_cube_v3"] = v3.isolated_cube(*cache)
        return runs
    if compare in ("all", "pipelined", "fast"):
        runs["dense_opt"] = partial(opt.attend_packed_heads, *packed, output=out)
    if compare in ("all", "pipelined"):
        runs["dense_v2"] = partial(v2.attend_packed_heads, *packed, output=out)
        runs["gather"] = partial(base.cube_prefill, *cache, output=out, packed_query=True)
        runs["gather_opt"] = partial(opt.cube_prefill, *cache, output=out, packed_query=True)
        runs["gather_v2"] = partial(v2.cube_prefill, *cache, output=out, packed_query=True)
    if compare != "pipelined":
        runs["paged512"] = partial(paged_cube_prefill, *cache, output=out, packed_query=True)
        paged_v2 = partial(v2.paged_cube_prefill, *cache, output=out, packed_query=True)
        if compare == "ablation":
            runs["paged_aiv"] = partial(paged_v2, overlap=False, grouped=False)
            runs["paged_overlap"] = partial(paged_v2, grouped=False)
            runs["paged_grouped"] = partial(paged_v2, paired=False)
        runs["paged_v2"] = paged_v2
    if compare in ("all", "fast"):
        runs["paged1024"] = partial(paged_cube_prefill, *cache, output=out, packed_query=True, kv_tile=1024)
    return runs


def fast_report(name, variant, prefixes, us, error):
    # Each visible query-key pair costs two 128-wide dot products per head.
    pairs = sum(FAST_CHUNK * prefix + FAST_CHUNK * (FAST_CHUNK + 1) // 2 for prefix in prefixes)
    tflops = 4 * 32 * 128 * pairs / (us * 1e6)
    print(
        f"{name:12s} {variant:10s} NPUGraph {us * 36 / 1000:9.2f} ms/36L  "
        f"{tflops:7.2f} TFLOP/s  max_abs_baseline={error:.7f}", flush=True)


def run_fast(args):
    # Share one shuffled 40K cache and query across prefixes as in eager_40k.
    # Compact the dense controls outside graph capture and retain their views.
    q, dense, physical, table = inputs(1, FAST_CHUNK, FAST_PREFIXES[-1])
    q, dense, physical, table = q.npu(), dense.npu(), physical.npu(), table.npu()
    groups = [(name, (prefix, )) for name, prefix in FAST_CASES.items()]
    # Measure the other seven chunks in one graph per variant. Add the three
    # standalone timings exactly once, without extrapolating from the tail.
    groups.append(("middle", tuple(p for p in FAST_PREFIXES if p not in FAST_CASES.values())))
    totals, worst, failures = {}, {}, []
    print("Packed baseline, rtol=0 atol=1e-3, causal QK+PV, 36x single-layer graph time", flush=True)
    for name, prefixes in groups:
        if name in FAST_CASES:
            print(f"\n{name}  count={FAST_CHUNK} prefix={prefixes[0]}", flush=True)
        else:
            print("\n40K sum over ten 4096-token chunks", flush=True)
        out = q.new_empty((len(prefixes), FAST_CHUNK, 32, 128))
        chunks = []
        for prefix, dest in zip(prefixes, out):
            length = prefix + FAST_CHUNK
            packed = dense[:, :, :length].contiguous()
            chunks.append(variants(q, packed, physical, table[:, :length // 128], dest, FAST_CHUNK, prefix, "fast"))

        for variant in chunks[0]:

            def launch():
                for chunk in chunks:
                    chunk[variant]()

            us, actual = graph_time(launch, out, args.warmup, args.iters)
            if variant == "baseline":
                baseline = actual
            # With rtol=0 a per-chunk maximum checks every output. Bound CPU
            # FP32 temporaries to one chunk even for the seven-chunk graph.
            totals[variant] = totals.get(variant, 0.0) + us
            for prefix, value, reference in zip(prefixes, actual, baseline):
                error = abs(value.float() - reference.float()).max().item()
                if not math.isfinite(error) or error > 1e-3:
                    failures.append(f"{name}/{variant} prefix={prefix} max_abs={error:.7f}")
                worst[variant] = max(worst.get(variant, 0.0), error if math.isfinite(error) else math.inf)
                if name in FAST_CASES:
                    fast_report(name, variant, prefixes, us, error)
    for variant, us in totals.items():
        fast_report("40k_10chunks", variant, FAST_PREFIXES, us, worst[variant])
    if failures:
        raise AssertionError("Fast gate failed (rtol=0, atol=1e-3)\n" + "\n".join(failures))


def run_case(name, args):
    from kernels.attention import cube_prefill_v2 as v2
    from kernels.attention.paged_prefill import paged_cube_prefill

    batch, count, prefix = CASES[name]
    print(f"\n{name}  batch={batch} count={count} prefix={prefix}", flush=True)
    q, dense, physical, table = inputs(batch, count, prefix)
    rows, oracle = reference(q, dense, prefix, args.ref_rows)
    print(f"FP32 rows per request={len(rows)}", flush=True)
    q, dense, physical, table = q.npu(), dense.npu(), physical.npu(), table.npu()[:, :-3]
    out = q.new_empty((batch * count, 32, 128))
    runs = variants(q, dense, physical, table, out, count, prefix, args.compare)
    controls = {
        "dense_v2": "dense_opt",
        "gather_v2": "gather_opt",
        "paged_aiv": "paged512",
        "paged_overlap": "paged512",
        "paged_grouped": "paged512",
        "paged_v2": "paged512",
    }
    if args.compare == "v3":
        controls = {"paged_v3": "paged_v2"}
    times = {}
    references = {}
    failures = []
    visible = batch * (count * prefix + count * (count + 1) // 2)
    for variant, fn in runs.items():
        print(f"running {variant}", flush=True)
        isolated = variant.startswith("iso_cube_")
        us, actual = graph_time(fn, None if isolated else out, args.warmup, args.iters)
        times[variant] = us
        tflops = 4 * 32 * 128 * visible / (us * 1e6)
        if isolated:
            print(
                f"{variant:17s} {us:10.2f} us/layer  {us * 36 / 1000:.3f} ms/36L  "
                f"{tflops:.2f} equivalent TFLOP/s (synthetic P, no attention output)", flush=True)
            continue
        if variant == "dense" or variant in controls.values():
            references[variant] = actual
        baseline = references["dense"]
        comparison = ""
        if variant in controls:
            control = references[controls[variant]]
            delta = (actual.float() - control.float()).abs().max().item()
            label = controls[variant] if args.compare == "v3" else "v1"
            comparison = f"  max_abs_{label}={delta:.7f}"
        sample = actual.view(batch, count, 32, 128)[:, rows].float()
        err = (sample - oracle).abs().max().item()
        diff = (actual.float() - baseline.float()).abs().max().item()
        print(
            f"{variant:13s} {us:10.2f} us/layer  max_abs_fp32={err:.7f}  "
            f"max_abs_dense={diff:.7f}  equal={torch.equal(actual, baseline)}{comparison}  "
            f"{us * 36 / 1000:.3f} ms/36L  {tflops:.2f} TFLOP/s", flush=True)
        if args.compare == "v3":
            if not math.isfinite(diff) or diff > 1e-3:
                failures.append(f"{name}/{variant} max_abs_dense={diff:.7f}")
            if variant in controls and (not math.isfinite(delta) or delta > 1e-3):
                failures.append(f"{name}/{variant} max_abs_paged_v2={delta:.7f}")
            if not torch.allclose(sample, oracle, rtol=0.015, atol=0.012):
                failures.append(f"{name}/{variant} max_abs_fp32={err:.7f}")
            continue
        if variant in controls:
            torch.testing.assert_close(actual.float(), control.float(), rtol=0, atol=1e-3)
        torch.testing.assert_close(sample, oracle, rtol=0.015, atol=0.012)
        # 1024 changes the online reduction order and BF16 P quantization.
        if variant == "paged1024":
            torch.testing.assert_close(actual.float(), baseline.float(), rtol=0.015, atol=0.012)
        else:
            torch.testing.assert_close(actual.float(), baseline.float(), rtol=0, atol=1e-3)
    model_base = "gather" if prefix else "dense"
    pairs = [
        ("dense", "dense_opt"),
        ("gather_opt", "paged512"),
        (model_base, "paged512"),
        ("paged512", "paged1024"),
        ("dense_opt", "dense_v2"),
        ("gather_opt", "gather_v2"),
        ("paged512", "paged_v2"),
        ("paged512", "paged_aiv"),
        ("paged_aiv", "paged_overlap"),
        ("paged_overlap", "paged_grouped"),
        ("paged_grouped", "paged_v2"),
        ("paged_v2", "paged_v3"),
    ]
    print("  ".join(f"{a}->{b}={times[a] / times[b]:.3f}x" for a, b in pairs if a in times and b in times), flush=True)
    if name == "40k" and not args.skip_eager and "paged512" in runs:
        eager_40k("paged512", paged_cube_prefill, q, physical, table, out, baseline)
        eager_40k("paged_v2", v2.paged_cube_prefill, q, physical, table, out, baseline)
    if name == "40k" and not args.skip_eager and args.compare == "v3":
        from kernels.attention import cube_prefill_v3 as v3

        eager_40k("paged_v3", v3.paged_cube_prefill, q, physical, table, out, baseline)
    return failures


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="logical NPU index")
    parser.add_argument("--fast", action="store_true",
                        help="fixed 4k_fresh, 4k_chunk, 40k_tail and 40K ten-chunk gate over five variants")
    parser.add_argument("--case", nargs="+", choices=CASES)
    parser.add_argument("--compare", choices=("all", "pipelined", "paged", "ablation", "v3"), default="all")
    parser.add_argument("--iters", type=int, help="timed replays (default 10, --fast 1)")
    parser.add_argument("--warmup", type=int, help="untimed replays (default 3, --fast 1)")
    parser.add_argument("--ref-rows", type=int, default=0, help="0 checks every query against FP32")
    parser.add_argument("--skip-eager", action="store_true", help="skip the 36-layer loop for case 40k")
    args = parser.parse_args()
    if args.fast and args.compare == "v3":
        parser.error("--fast uses the original five variants. Use --compare v3 separately.")
    if args.case is None:
        args.case = V3_CASES if args.compare == "v3" else list(CASES)
    if args.iters is None:
        args.iters = 1 if args.fast else 10
    if args.warmup is None:
        args.warmup = 1 if args.fast else 3
    if args.iters < 1 or args.warmup < 0 or args.ref_rows < 0:
        parser.error("Expected positive iterations and nonnegative warmup and reference rows")

    import torch_npu  # noqa: F401
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    with torch.inference_mode():
        if args.fast:
            try:
                run_fast(args)
            finally:
                print(f"Fast gate wall time {time.perf_counter() - start:.2f} s", flush=True)
            return
        failures = []
        for name in args.case:
            failures.extend(run_case(name, args))
        if failures:
            raise AssertionError("v3 gate failed (BF16 atol=1e-3, FP32 rtol=0.015 atol=0.012)\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
