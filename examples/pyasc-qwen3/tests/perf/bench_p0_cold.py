# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Cold-weight 910B4 projection and attention benchmarks. Output is JSONL.

Run from the sample root with one visible device. Example:
    python tests/perf/bench_p0_cold.py --device 0 --rows 64 96 128 192 256
    python tests/perf/bench_p0_cold.py --device 0 --attention --rows 1024 3136 4096

Every replay visits 36 separate weight allocations. Physical panel weights
contain independent random BF16 values. All conversions for a given input
contract are inside the graph unless the producer supplies the layout.
"""

import argparse
import json
import statistics
import sys
from functools import partial
from pathlib import Path

import torch

from bench_p0_gemm import LAYERS, PROJECTIONS, _check, _equal_bits, _variants


def _nz(x):
    return x.view(len(x), -1, 16).transpose(0, 1).contiguous().view_as(x)


def _time(run, args):
    from asc.runtime.launcher import torch_npu_graph_capture

    stream = torch.npu.current_stream()
    run()  # Register all JIT launches before capture.
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream), torch_npu_graph_capture():
        outputs = run()
    for y in outputs:
        y.fill_(float("nan"))
    for _ in range(args.warmup):
        graph.replay()
    stream.synchronize()
    samples = []
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(args.repeats):
        start.record()
        for _ in range(args.iters):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iters)
    if min(samples) <= 0:
        raise RuntimeError("Invalid NPU event interval")
    # Keep CPU copies so the next candidate can reuse the graph memory.
    return tuple(y.cpu() for y in outputs), samples


def _report(args, m, projection, variant, samples, **details):
    ms = statistics.median(samples)
    if args.serving or args.totals:
        from kernels.gemm.direct_prefill import PREFILL_GEMM

        details["mode"] = PREFILL_GEMM
    if projection in PROJECTIONS and variant != "pack":
        n, k = PROJECTIONS[projection]
        details["tflops"] = 2 * m * n * k * LAYERS / (ms * 1e9)
    print(
        json.dumps(
            dict(M=m, projection=projection, variant=variant, layers=LAYERS, ms=ms, samples_ms=samples,
                 iters=args.iters, warmup=args.warmup, seed=args.seed, **details)), flush=True)


def _random(shape, device):
    return torch.randn(*shape, device=device, dtype=torch.bfloat16)


def _weights(projection, device):
    n, k = PROJECTIONS[projection]
    weights = [_random((n, k), device).mul_(k**-0.5) for _ in range(LAYERS)]
    assert len({w.data_ptr() for w in weights}) == LAYERS
    return weights


def _raw(x, w):
    from kernels.gemm.raw_prefill_mm import prefill_projection
    from kernels.gemm.tile_plans import PLANS

    _, width, step = PLANS[tuple(w.shape)][3]
    return prefill_projection(x, w, 256, len(x), width, step)


def _candidates(p, nd, panel, nz, w, args):
    from kernels.gemm.direct_prefill import direct_prefill, direct_prefill_baseline
    from kernels.gemm.pack_activation_panels import pack_activation_panels
    from kernels.gemm.prefill_opt import a2_prefill, l1_nd_pingpong, l1_reuse_pingpong, verify_bucket

    gate = p == "gate_up"
    if args.serving:
        from kernels.gemm.serving_tiles import projection, uses_direct_prefill, uses_nz_attention

        yield "direct", partial(direct_prefill_baseline, panel, w, packed_output=gate)
        if p == "o_proj":
            yield "pack", partial(pack_activation_panels, nd)
            yield "panel", partial(direct_prefill, panel, w)
            yield "nd", partial(projection, nd, w)
            if uses_nz_attention(len(nd)):
                yield "nz", partial(projection, nz, w, packed_input=True)
        elif uses_direct_prefill(len(nd)):
            yield "serving", partial(direct_prefill, panel, w, packed_output=gate)
        else:
            yield "raw", partial(projection, nd, w)
        return
    for name, layout, launch in _variants(p, nd, panel, nz, w, gate, args):
        if p != "o_proj" and layout != "panel":
            continue
        if args.tune and name not in ("direct", "pack+direct", "C.nd.k256"):
            continue
        yield name, lambda f=launch: f()[0]
    if len(nd) < 128:
        yield "raw", partial(_raw, nd, w)
    if args.tune:
        c = partial(l1_nd_pingpong, panel, w, packed_output=gate, input_layout="panel")
        if p == "o_proj":
            for depth in (64, 128):
                yield f"C.nd.k{depth}", partial(l1_nd_pingpong, nd, w, k_l1=depth)
            for depth in (128, 256):
                yield f"C.nz.k{depth}", partial(l1_nd_pingpong, nz, w, input_layout="nz", k_l1=depth)
                yield f"A.nd.k{depth}", partial(a2_prefill, nd, w, input_layout="nd", k_l1=depth)
            yield "A.nz.k256", partial(a2_prefill, nz, w, input_layout="nz", k_l1=256)
        else:
            yield "A_k128", partial(a2_prefill, panel, w, packed_output=gate, k_l1=128)
            if 128 < len(nd) <= 256:
                yield "C.panel.g0", partial(c, group=0)
                yield "C.panel.g8", partial(c, group=8)
        for depth in (128, 256):
            yield f"C.panel.k{depth}", partial(c, k_l1=depth)
        if len(nd) >= 1024:
            for group in (0, 8):
                yield f"C.panel.k256.g{group}", partial(c, k_l1=256, group=group)
        return
    if p == "o_proj":
        yield "pack", partial(pack_activation_panels, nd)
        yield "pack+A", lambda: l1_reuse_pingpong(pack_activation_panels(nd), w)
        yield "pack+C", lambda: l1_nd_pingpong(pack_activation_panels(nd), w, input_layout="panel")
        yield "pack+A2", lambda: a2_prefill(pack_activation_panels(nd), w)
        if len(nd) <= 192:
            yield "pack+verify", lambda: verify_bucket(pack_activation_panels(nd), w)
    if len(nd) >= 1024 and p in ("qkv", "o_proj"):
        yield "A_reuse4", partial(a2_prefill, panel, w, k_l1=128, reuse=4)
        yield "C_reuse2", partial(l1_nd_pingpong, panel, w, input_layout="panel", k_l1=128, reuse=2, group=0)
    if len(nd) == 1024 and p == "down":
        yield "A_reuse4", partial(a2_prefill, panel, w, k_l1=128, reuse=4)


def _projection(args, m, p, weights):
    from kernels.gemm.pack_activation_panels import pack_activation_panels

    cases = {}
    panels = []
    for w in weights:
        x = _random((m, w.size(1)), w.device)
        if not panels:
            # Physical B is [N/256, K/16, 256, 16]. Unpack just the
            # panel edges of layer one for the independent FP32 check.
            n, k = w.shape
            sample = (torch.arange(0, n, 256)[:, None] + torch.tensor([0, 255])).flatten()
            stripes = w.cpu().view(-1, k // 16, 256, 16)[:, :, ::255, :]
            ref = x.cpu().float() @ stripes.transpose(1, 2).reshape(-1, k).float().T
        panel = pack_activation_panels(x)
        panels.append(panel)
        nz = _nz(x) if p == "o_proj" else None
        for name, launch in _candidates(p, x, panel, nz, w, args):
            cases.setdefault(name, []).append(launch)
    for name, launches in cases.items():
        assert len(launches) == LAYERS
        print(f"{m} {p} {name}", file=sys.stderr, flush=True)
        result, samples = _time(lambda: tuple(f() for f in launches), args)
        if name == "direct":
            if any(not all(torch.isfinite(v) for v in torch.aminmax(y)) for y in result):
                raise AssertionError("Nonfinite direct result")
            reference = result
            error = _check(result[0], None, ref, p == "gate_up", n, sample)
        elif name == "pack":
            _equal_bits(result, (y.cpu() for y in panels), name)
        else:
            if name == "raw" and p == "gate_up":
                result = tuple(_nz(y) for y in result)
            _equal_bits(result, reference, name)
        _report(args, m, p, name, samples, max_abs_bf16=0, max_abs_fp32_layer1_edges=None if name == "pack" else error)
        del result


def _totals(args, m, weights):
    """Keep all 144 weights and inputs live, reusing intermediate output storage."""
    from kernels.gemm.direct_prefill import direct_prefill, direct_prefill_baseline
    from kernels.gemm.pack_activation_panels import pack_activation_panels
    from kernels.gemm.serving_tiles import projection, uses_direct_prefill, uses_nz_attention

    panels = uses_direct_prefill(m)
    layers, reference = [], []
    for i in range(LAYERS):
        layer = {}
        for p, group in weights.items():
            w = group[i]
            nd = _random((m, w.size(1)), w.device)
            panel = pack_activation_panels(nd)
            if i == LAYERS - 1:
                y = direct_prefill_baseline(panel, w, packed_output=panels and p == "gate_up")
                reference.append(y.cpu())
            if p == "o_proj":
                layer[p] = (nd, w)
                layer["panel"] = panel
                if uses_nz_attention(m):
                    layer["nz"] = _nz(nd)
            else:
                layer[p] = (panel if panels else nd, w)
        layers.append(layer)

    def run(layout):
        for layer in layers:
            outputs = []
            for p in PROJECTIONS:
                x, w = layer[p]
                if p == "o_proj":
                    if layout == "panel":
                        y = direct_prefill(layer[layout], w)
                    elif layout == "nz":
                        y = projection(layer[layout], w, packed_input=True)
                    else:
                        y = projection(x, w)
                elif panels:
                    y = direct_prefill(x, w, packed_output=p == "gate_up")
                else:
                    y = projection(x, w)
                outputs.append(y)
        # The per-projection benchmark checks every layer. Retaining all
        # 144 outputs as well as the inputs here would exceed 32 GiB.
        return outputs

    layouts = ["nd", "panel"] if panels else ["nd"]
    if uses_nz_attention(m):
        layouts.append("nz")
    for layout in layouts:
        result, samples = _time(partial(run, layout), args)
        _equal_bits(result, reference, layout)
        _report(args, m, "total", layout, samples, checked_layer=LAYERS, max_abs_bf16=0)


def _attention(args, m, weights):
    from kernels.attention.cube_prefill import attend_packed_heads
    from kernels.gemm.direct_prefill import o_prefill
    from kernels.gemm.prefill_opt import a2_prefill, l1_nd_pingpong

    data = [(_random((32, m, 128), w.device), _random((8, m, 128), w.device), _random((8, m, 128), w.device), w)
            for w in weights]

    def run(name):
        outputs = []
        for q, k, v, w in data:
            nz = ".nz" in name
            x = attend_packed_heads(q, k, v, m, nz_output=nz).view(m, 4096)
            if name == "pack+direct":
                y = o_prefill(x, w, mode="baseline")
            elif name == "raw":
                y = _raw(x, w)
            else:
                kernel = a2_prefill if name.startswith("A.") else l1_nd_pingpong
                depth = int(name.split(".k")[1]) if ".k" in name else 64
                y = kernel(x, w, input_layout="nz" if nz else "nd", k_l1=depth)
            outputs.append(y)
        return outputs

    variants = [
        "pack+direct", "C.nz", "A.nz", "C.nz.k128", "C.nz.k256", "C.nd.k64", "C.nd.k128", "C.nd.k256", "A.nd.k256",
        "A.nz.k256"
    ]
    if m < 128:
        variants.append("raw")
    for name in variants:
        result, samples = _time(partial(run, name), args)
        if name == "pack+direct":
            if any(not all(torch.isfinite(v) for v in torch.aminmax(y)) for y in result):
                raise AssertionError("Nonfinite attention reference")
            reference = result
        else:
            _equal_bits(result, reference, name)
        _report(args, m, "attention+o", name, samples, max_abs_bf16=0, prefix=0)
        del result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--rows", nargs="+", type=int, required=True,
                        choices=[64, 96, 128, 192, 256, 1024, 3136, 4096, 4608])
    parser.add_argument("--projections", choices=PROJECTIONS, nargs="+", default=list(PROJECTIONS))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attention", action="store_true")
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--serving", action="store_true", help="Time the current PYASC_PREFILL_GEMM dispatch")
    mode.add_argument("--totals", action="store_true", help="Time a graph with all 144 serving projections")
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) <= 0:
        parser.error("Timing counts must be positive")
    if args.attention and any(m % 64 for m in args.rows):
        parser.error("Dense NZ attention requires 64-row alignment")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch_npu  # noqa: F401
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    torch.manual_seed(args.seed)
    args.fast_gate = True
    with torch.npu.stream(torch.npu.Stream()):
        if args.totals:
            groups = {p: _weights(p, f"npu:{args.device}") for p in PROJECTIONS}
            assert len({w.data_ptr() for group in groups.values() for w in group}) == LAYERS * len(PROJECTIONS)
            for m in args.rows:
                _totals(args, m, groups)
            return
        for p in (["o_proj"] if args.attention else args.projections):
            weights = _weights(p, f"npu:{args.device}")
            for m in args.rows:
                if args.attention:
                    _attention(args, m, weights)
                else:
                    _projection(args, m, p, weights)
            del weights


if __name__ == "__main__":
    main()
