# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Accuracy and graph replay latency of the 910B4 prefill candidates.

From the repository root in the PyAsc environment, with one visible device:
    python examples/pyasc-qwen3/tests/perf/bench_p0_gemm.py --device 0 --fast-gate
    python examples/pyasc-qwen3/tests/perf/bench_p0_gemm.py --device 0 --verify-buckets
    python examples/pyasc-qwen3/tests/perf/bench_p0_gemm.py --device 0 --sweep
    python examples/pyasc-qwen3/tests/perf/bench_p0_gemm.py --device 0 --tune
    python examples/pyasc-qwen3/tests/perf/bench_p0_gemm.py --device 0 --reuse

--verify-buckets times 36 distinct layers in one graph (about 13 GiB of
weights). It excludes norm, attention and SwiGLU. The other modes measure
one projection per layer and ms/36L is a linear estimate.
Speedup is 100 * (baseline_ms / measured_ms - 1). ND paths include any
panel conversion inside the graph. Panel and full NZ paths assume the
producer provided the layout and use the prepacked direct baseline.
Fast-gate serving totals assume ND attention, panel producers and NZ
gate_up output. An NZ-input microbenchmark never counts as a free ND pack.

--fast-gate reports each M immediately. It checks every BF16 bit against
the serving baseline and checks FP32 on both edges of every 256-column
panel for every row. The verify graphs compare complete BF16 outputs.
"""

import argparse
import csv
import itertools
import statistics
import sys
import time
from functools import lru_cache, partial
from pathlib import Path

import torch

PROJECTIONS = {
    "qkv": (6144, 4096),
    "o_proj": (4096, 4096),
    "gate_up": (24576, 4096),
    "down": (4096, 12288),
}
ROWS = (128, 192, 256, 512, 1024, 2048, 4096, 4624)
VERIFY_ROWS = (64, 128, 192)
FAST_ROWS = (*VERIFY_ROWS, 1024, 4096)
LAYERS = 36


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, required=True, help="Logical NPU index")
    parser.add_argument("--rows", nargs="+", type=int, help="Fast gate defaults to 64 128 192 1024 4096")
    parser.add_argument("--projections", choices=PROJECTIONS, nargs="+", default=list(PROJECTIONS))
    parser.add_argument("--outputs", nargs="+", choices=("nd", "nz"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast-gate", action="store_true", help="Shortlist in the four serving layouts, M first")
    mode.add_argument("--verify-buckets", action="store_true", help="36-layer graphs, default M=64,128,192")
    mode.add_argument("--sweep", action="store_true", help="Sweep B1/B2 groups 2/4/8 and both traversal orders")
    mode.add_argument("--tune", action="store_true", help="Test serving row tiles, traversal orders and L1 depths")
    mode.add_argument("--reuse", action="store_true", help="Retain A in L1 across adjacent N tiles in serving layouts")
    parser.add_argument("--warmup", type=int, help="Untimed graph replays (fast gate 1, otherwise 3)")
    parser.add_argument("--iters", type=int, help="Replays per event pair (fast gate 3, otherwise 10)")
    parser.add_argument("--repeats", type=int, help="Median over this many event pairs (fast gate 3, otherwise 5)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.verify_buckets:
        if args.outputs or sorted(args.projections) != sorted(PROJECTIONS):
            parser.error("--verify-buckets fixes all four serving projections and their outputs")
        args.rows = args.rows or VERIFY_ROWS
        if len(set(args.rows)) != len(args.rows) or set(args.rows) - {*VERIFY_ROWS, 96, 256}:
            parser.error("--verify-buckets accepts distinct rows from 64 96 128 192 256")
    args.rows = args.rows or (FAST_ROWS if args.fast_gate else ROWS)
    if args.fast_gate:
        if args.outputs or sorted(args.projections) != sorted(PROJECTIONS):
            parser.error("--fast-gate requires all four projections and selects their serving outputs")
        if len(set(args.rows)) != len(args.rows) or set(args.rows) - {*FAST_ROWS, 96, 256, 512, 2048, 3136, 4624}:
            parser.error("--fast-gate accepts distinct rows from 64 96 128 192 256 512 1024 2048 3136 4096 4624")
    args.outputs = args.outputs or ["nd", "nz"]
    defaults = (1, 3, 3) if args.fast_gate or args.verify_buckets else (3, 10, 5)
    for key, default in zip(("warmup", "iters", "repeats"), defaults):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.device < 0 or min(args.iters, args.repeats, args.warmup) < 1:
        parser.error("Use a nonnegative device and positive warmup, iters and repeats")
    if any(m % 16 or not 16 <= m <= 16384 for m in args.rows):
        parser.error("Rows must be multiples of 16 in [16, 16384]")
    return args


def _variants(projection, nd, panel, nz, weight, packed, args):
    from kernels.gemm.direct_prefill import direct_prefill_baseline
    from kernels.gemm.pack_activation_panels import pack_activation_panels
    from kernels.gemm.prefill_opt import direct_prefill_v2, l1_nd_pingpong, l1_reuse_pingpong

    def run(kernel, layout, **kwargs):
        # The closure owns the external inputs. Return any temporary so it
        # stays live through replay and can be poisoned independently.
        if layout == "nd+pack":
            activation = pack_activation_panels(nd)
        else:
            activation = {"nd": nd, "panel": panel, "nz": nz}[layout]
        output = kernel(activation, weight, packed_output=packed, **kwargs)
        return output, activation if layout == "nd+pack" else None

    source = "nd" if projection == "o_proj" else "panel"
    layout = "nd+pack" if source == "nd" else "panel"
    yield "direct", "panel", partial(run, direct_prefill_baseline, "panel")
    yield "pack+direct", "nd+pack", partial(run, direct_prefill_baseline, "nd+pack")
    if args.fast_gate:
        from kernels.gemm.prefill_opt import a2_prefill, verify_bucket

        yield "A", "panel", partial(run, l1_reuse_pingpong, "panel")
        c = partial(run, l1_nd_pingpong, "panel", input_layout="panel")
        yield "C.panel", "panel", c
        yield "C.nz", "nz", partial(run, l1_nd_pingpong, "nz", input_layout="nz")
        yield "A_nd_fast", "panel", partial(run, a2_prefill, "panel")
        if len(nd) in (64, 96, 128, 192):
            yield f"verify_m{len(nd)}", "panel", partial(run, verify_bucket, "panel")
        else:
            yield "A_k256", "panel", partial(run, a2_prefill, "panel", k_l1=256)
        if projection == "o_proj":
            yield "C.nd.k256", "nd", partial(run, l1_nd_pingpong, "nd", input_layout="nd", k_l1=256)
            yield "A.nz", "nz", partial(run, a2_prefill, "nz", input_layout="nz")
            if len(nd) in (64, 96, 128, 192):
                yield f"verify_m{len(nd)}.nd", "nd", partial(run, verify_bucket, "nd", input_layout="nd")
        if projection in ("gate_up", "down") and len(nd) >= 1024:
            yield "C_reuse2", "panel", partial(c, k_l1=128, reuse=2, group=0)
            if ((len(nd) + 255) // 256) * (weight.size(0) // 1024) >= 20:
                yield "A_reuse4", "panel", partial(run, a2_prefill, "panel", k_l1=128, reuse=4)
        return
    yield "A", layout, partial(run, l1_reuse_pingpong, layout)
    if args.reuse:
        for depth in (64, 128, 256):
            for reuse in (1, 2, 4):
                name = f"C.{source}.k{depth}.x{reuse}"
                yield name, source, partial(run, l1_nd_pingpong, source, input_layout=source, k_l1=depth, reuse=reuse,
                                            group=0)
        return
    if args.tune:
        if len(nd) <= 512:
            for tm, tn in ((64, 128), (64, 256), (96, 256)):
                yield f"B{256 // tn}.tm{tm}", layout, partial(run, direct_prefill_v2, layout, tm=tm, tn=tn)
        for group in (4, 0):
            order = "n" if group else "m"
            yield f"B1.u2.{order}", layout, partial(run, direct_prefill_v2, layout, unroll=2, group=group)
        for depth in (64, 128, 256):
            for group in (4, 0):
                order = "n" if group else "m"
                name = f"C.panel.k{depth}.{order}"
                yield name, layout, partial(run, l1_nd_pingpong, layout, input_layout="panel", group=group, k_l1=depth)
            if projection == "o_proj":
                yield f"C.nd.k{depth}", "nd", partial(run, l1_nd_pingpong, "nd", k_l1=depth)
        return
    for tn in (256, 128):
        configs = itertools.product((2, 4, 8), (False, True)) if args.sweep else [(4, False)]
        for group, m_first in configs:
            name = f"B{256 // tn}.g{group}.{'m' if m_first else 'n'}"
            yield name, layout, partial(run, direct_prefill_v2, layout, tn=tn, group=group, m_first=m_first)
    for layout in ("nd", "panel", "nz"):
        yield f"C.{layout}", layout, partial(run, l1_nd_pingpong, layout, input_layout=layout)


def _measure(run, args):
    from asc.runtime.launcher import torch_npu_graph_capture

    def tensors(value):
        return value if isinstance(value, tuple) else (value, )

    # Compile and register every launch before capture. All work including
    # the two timing events is submitted to the same non-default stream.
    stream = torch.npu.current_stream()
    eager = tuple(t.cpu() for t in tensors(run()[0]))
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream), torch_npu_graph_capture():
        output, temporary = run()
    # A missing pack or GEMM in the captured graph must not pass on stale data.
    if temporary is not None:
        for tensor in tensors(temporary):
            tensor.fill_(float("nan"))
    for tensor in tensors(output):
        tensor.fill_(float("nan"))
    for _ in range(args.warmup):
        graph.replay()
    stream.synchronize()
    samples = []
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for _ in range(args.repeats):
        start.record()
        for _ in range(args.iters):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iters)
    if min(samples) <= 0:
        raise RuntimeError("NPU events returned a nonpositive interval")
    result = tuple(t.cpu() for t in tensors(output))
    _equal_bits(result, eager, "Graph replay vs eager")
    return (result if isinstance(output, tuple) else result[0]), statistics.median(samples)


def _equal_bits(result, expected, name):
    for i, (a, b) in enumerate(zip(result, expected, strict=True)):
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise AssertionError(f"{name} BF16 outputs differ at tensor {i}")


def _check(output, baseline, reference, packed, n, sample):
    """Compare all physical BF16 bits, including tails, before sampling."""
    m = reference.size(0)
    if output.shape != (m, n) or output.dtype != torch.bfloat16:
        raise AssertionError(f"Unexpected result {output.shape} {output.dtype}")
    if baseline is not None:
        direct, error = baseline
        if not torch.equal(output.view(torch.int16), direct.view(torch.int16)):
            torch.testing.assert_close(output.view(torch.int16), direct.view(torch.int16), atol=0, rtol=0)
        # Identical storage and layout imply the exact same FP32 error.
        return error
    if sample is not None:
        # The bitwise comparisons also match identical NaN payloads. Detect
        # unwritten/poisoned baseline values even outside the FP32 sample.
        if not all(torch.isfinite(value) for value in torch.aminmax(output)):
            raise AssertionError("Nonfinite BF16 serving baseline")
        if packed:
            output = output.view(n // 16, m, 16)[sample // 16, :, sample % 16].T
        else:
            output = output.index_select(1, sample)
    elif packed:
        output = output.view(n // 16, m, 16).transpose(0, 1)
    # Bound CPU scratch for the 4624 x 24576 gate/up result. Compare with
    # unrounded FP32, independently of the direct kernel and weight packer.
    worst = 0.0
    for start in range(0, m, 256):
        expected = reference[start:start + 256]
        actual = output[start:start + 256].reshape_as(expected).float()
        diff = (actual - expected).abs()
        if not torch.all(diff <= 0.008 + 0.008 * expected.abs()):
            torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.008,
                                       msg=lambda msg: f"Rows starting at {start}\n{msg}")
        worst = max(worst, diff.max().item())
    return worst


def _case(args, writer, projection, x, weight, reference, packed, sample):
    from kernels.gemm.pack_activation_panels import pack_activation_panels

    m, k = x.shape
    n = weight.size(0)
    nd = x.to(weight.device)
    panel = pack_activation_panels(nd)
    nz = None
    if not (args.tune or args.reuse):
        nz = x.view(m, k // 16, 16).transpose(0, 1).contiguous().view(m, k).to(weight.device)
    baseline = None
    times = {}
    serving = {}
    serving_input = "nd" if projection == "o_proj" else "panel"
    out_layout = "nz" if packed else "nd"
    for name, layout, run in _variants(projection, nd, panel, nz, weight, packed, args):
        print(f"{projection} M={m} out={out_layout} {name}", file=sys.stderr, flush=True)
        output, ms = _measure(run, args)
        max_abs = _check(output, baseline, reference, packed, n, sample)
        # Always pin the reference to the original kernel, even under opt.
        if baseline is None:
            baseline = output, max_abs
        times[name] = ms
        source = "nd" if layout == "nd+pack" else layout
        if source == serving_input:
            serving[name] = ms
        vs = "pack+direct" if source == "nd" else "direct"
        speedup = 100 * (times[vs] / ms - 1)
        writer.writerow([
            projection, m, n, k, layout, out_layout, name, vs, f"{ms:.6f}", f"{36 * ms:.4f}",
            f"{2 * m * n * k / (ms * 1e9):.2f}", f"{speedup:+.2f}", f"{max_abs:.9g}"
        ])
        sys.stdout.flush()
    base = "pack+direct" if serving_input == "nd" else "direct"
    if args.fast_gate and projection == "o_proj":
        print(
            f"O M={m} pack+direct -> C.nz with NZ already available "
            f"{36 * times[base]:.4f} -> {36 * times['C.nz']:.4f} ms/36L "
            "(extrapolated, excludes attention writeback)", file=sys.stderr, flush=True)
    best = min(serving, key=serving.get)
    return times[base], serving[best], best


def _summarize(m, projections, elapsed):
    base = sum(t[0] for t in projections.values())
    best = sum(t[1] for t in projections.values())
    choices = " ".join(f"{p}={t[2]}" for p, t in projections.items())
    print(
        f"M={m} four serving projections, sum of medians, baseline -> fastest including baseline "
        f"{base:.4f} -> {best:.4f} ms/layer, {36 * base:.3f} -> {36 * best:.3f} ms/36L, "
        f"speedup {100 * (base / best - 1):+.2f}%  {choices}  elapsed={elapsed:.1f}s", file=sys.stderr, flush=True)


def _benchmark(args, device, start):
    from kernels.gemm.panel_projection import pack_weight

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "projection", "M", "N", "K", "input", "output", "variant", "vs", "ms/layer", "ms/36L", "TFLOP/s", "speedup_pct",
        "max_abs_fp32_panel_edges" if args.fast_gate else "max_abs_fp32"
    ])
    sys.stdout.flush()

    # Pack each weight once. Only the M-first gate caches all four projections.
    @lru_cache(maxsize=len(PROJECTIONS) if args.fast_gate else 1)
    def prepare(projection):
        n, k = PROJECTIONS[projection]
        seed = args.seed + list(PROJECTIONS).index(projection) * 100000
        w = torch.randn(n, k, generator=torch.Generator().manual_seed(seed)).mul_(k**-0.5).bfloat16()
        weight = pack_weight(w, 256).to(device)
        sample = None
        if args.fast_gate:
            sample = (torch.arange(0, n, 256)[:, None] + torch.tensor([0, 255])).flatten()
            w = w.index_select(0, sample)
        return seed, weight, w, sample

    if args.fast_gate:
        cases = itertools.product(args.rows, args.projections)
    else:
        cases = ((m, p) for p in args.projections for m in args.rows)
    totals = {m: {} for m in args.rows}
    for m, projection in cases:
        seed, weight, w, sample = prepare(projection)
        x = torch.randn(m, w.size(1), generator=torch.Generator().manual_seed(seed + m)).bfloat16()
        reference = x.float() @ w.float().T
        outputs = args.outputs
        if args.fast_gate or args.tune or args.reuse:
            outputs = ["nz" if projection == "gate_up" else "nd"]
        for layout in outputs:
            packed = layout == "nz"
            timing = _case(args, writer, projection, x, weight, reference, packed, sample)
            if packed == (projection == "gate_up"):
                totals[m][projection] = timing
        del reference
        if totals[m].keys() == PROJECTIONS.keys():
            _summarize(m, totals[m], time.perf_counter() - start)


def _verify_graph(layers, rows, mode):
    """One replay issues all 144 projections, or the 36 standalone O packs."""
    from kernels.gemm.direct_prefill import direct_prefill, o_prefill
    from kernels.gemm.pack_activation_panels import pack_activation_panels
    from kernels.gemm.raw_prefill_mm import prefill_projection
    from kernels.gemm.tile_plans import PLANS

    results, scratch = [], []
    for layer in layers:
        if mode == "pack":
            results.append(pack_activation_panels(layer["o_proj"][0]))
            continue
        for name, (nd, panel, weight) in layer.items():
            if rows in (64, 96) and mode == "baseline":
                # This bucket currently uses plain ND and K128, including
                # ND gate output. Use the exact serving prefill tile plan.
                _, width, step = PLANS[tuple(weight.shape)][3]
                y = prefill_projection(nd, weight, 256, rows, width, step)
            elif name == "o_proj" and mode == "opt":
                y = o_prefill(nd, weight, mode=mode)
            else:
                if name == "o_proj" and mode != "direct":
                    panel = pack_activation_panels(nd)
                    scratch.append(panel)
                y = direct_prefill(panel, weight, packed_output=name == "gate_up",
                                   mode="baseline" if mode == "direct" else mode)
            results.append(y)
    return tuple(results), tuple(scratch)


def _verify_buckets(args, device, start):
    from kernels.gemm.direct_prefill import O_ND_DEPTH
    from kernels.gemm.pack_activation_panels import pack_activation_panels

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["M", "variant", "layers", "o_input", "ms/36L", "saved_vs_baseline_ms", "speedup_pct"])
    # IID entries in physical panel order are valid synthetic weights.
    # Allocate distinct storage per layer to avoid replaying hot L2 weights.
    torch.manual_seed(args.seed)
    weights = [{
        p: torch.randn(n, k, device=device, dtype=torch.bfloat16).mul_(k**-0.5)
        for p, (n, k) in PROJECTIONS.items()
    }
               for _ in range(LAYERS)]
    for m in args.rows:
        layers = []
        for group in weights:
            layer = {}
            for name, w in group.items():
                x = torch.randn(m, w.size(1), device=device, dtype=torch.bfloat16)
                layer[name] = x, pack_activation_panels(x), w
            layers.append(layer)
        times = {}
        for mode in ("direct", "baseline", "opt", "a", "c_panel", "pack"):
            print(f"M={m} {mode} {LAYERS}-layer graph", file=sys.stderr, flush=True)
            result, times[mode] = _measure(partial(_verify_graph, layers, m, mode), args)
            if mode == "direct":
                reference = result
                if any(not all(torch.isfinite(v) for v in torch.aminmax(t)) for t in reference):
                    raise AssertionError("Nonfinite verify reference")
            elif mode == "pack":
                _equal_bits(result, (layer["o_proj"][1].cpu() for layer in layers), mode)
            else:
                if mode == "baseline" and m in (64, 96):
                    # Match the physical NZ reference outside the timed graph.
                    result = tuple(
                        t.view(m, -1, 16).transpose(0, 1).contiguous().view_as(t) if name == "gate_up" else t
                        for t, name in zip(result, itertools.cycle(PROJECTIONS)))
                _equal_bits(result, reference, mode)
            del result
        del reference, layers
        base = times["baseline"]
        for mode, ms in times.items():
            layout = "nd+pack"
            if mode == "direct":
                layout = "panel"
            elif mode == "pack" or (mode == "opt" and m in O_ND_DEPTH) or (mode == "baseline" and m in (64, 96)):
                layout = "nd"
            delta = ("", "") if mode == "pack" else (f"{base - ms:.4f}", f"{100 * (base / ms - 1):+.2f}")
            writer.writerow([m, mode, LAYERS, layout, f"{ms:.4f}", *delta])
        sys.stdout.flush()
        print(
            f"M={m} measured four-projection graph {base:.4f} -> {times['opt']:.4f} ms/36L, "
            f"isolated O pack {times['pack']:.4f} ms/36L, elapsed={time.perf_counter() - start:.1f}s", file=sys.stderr,
            flush=True)


@torch.inference_mode()
def main():
    start = time.perf_counter()
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch_npu  # noqa: F401
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    with torch.npu.stream(torch.npu.Stream()):
        benchmark = _verify_buckets if args.verify_buckets else _benchmark
        benchmark(args, f"npu:{args.device}", start)


if __name__ == "__main__":
    main()
