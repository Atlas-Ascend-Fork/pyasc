# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare signature paths using real JIT host methods and stubbed device boundaries.

Requires importable asc native bindings. Does not compile, launch, synchronize,
or measure a real compiled-kernel cache. Mutation/reset cost is included in the
miss and invalidation observations, equally for baseline and candidate.

Use a baseline and candidate based on the same upstream revision. The root
must contain python/asc and compatible native bindings. Example::

    python benchmarks/bench_jit_signature.py --root /path/to/baseline \
        --baseline-source /path/to/baseline/jit.py \
        --candidate-source /path/to/candidate/jit.py --output host-result.json

Run twice in separate processes. The JSON preserves each round and diagnostic
counts. Negative paired reductions mean the candidate is slower. Stable hits
avoid parsing; forced misses and metadata changes also measure cache guards
and snapshots. These host-only results are not device or SDPA speedups.
"""

import argparse
import ast
import cProfile
import gc
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time
from types import FunctionType


def load_methods(jm, path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "JITFunction")
    names = {"_run_with_options", "create_compile_prereqs", "_get_signature", "_signature_mapping_matches"}
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(vars(jm), FunctionType=FunctionType)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return {n.name: namespace[n.name] for n in nodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    if min(args.rounds, args.iters, args.warmup) < 1:
        parser.error("rounds, iters and warmup must be positive")
    sys.path.insert(0, str(args.root.resolve() / "python"))
    jm = importlib.import_module("asc.runtime.jit")
    from asc.language.core.constexpr import ConstExpr
    from asc.runtime.launcher import LaunchOptions
    if args.root.resolve() not in Path(jm.__file__).resolve().parents:
        raise RuntimeError("Unexpected asc installation")
    methods = {"baseline": load_methods(jm, args.baseline_source), "candidate": load_methods(jm, args.candidate_source)}
    required = {"_run_with_options", "_get_signature", "_signature_mapping_matches"}
    if not required.issubset(methods["candidate"]):
        raise RuntimeError("Candidate helpers missing")
    if ("create_compile_prereqs" in methods["baseline"]) != ("create_compile_prereqs" in methods["candidate"]):
        raise RuntimeError("Baseline and candidate must use the same compile-prerequisite path")
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {affinity[0]})

    def install(mode):
        for name, value in methods[mode].items():
            setattr(jm.JITFunction, name, value)

    def setup(mode, arity, path, scope):
        if arity == 2:

            def fn(value: int = 7, *, flag: bool = False):
                pass
        else:

            def fn(a: int = 1, b: int = 2, c: int = 3, d: int = 4, e: int = 5, f: int = 6, tile: ConstExpr[int] = 128,
                   *, flag: bool = False):
                pass

        if path == "fallback":
            fn.__signature__ = inspect.signature(fn)
        obj = jm.JITFunction.__new__(jm.JITFunction)
        obj.fn = fn
        obj.default_options = {"always_compile": False}
        obj.launch_options = LaunchOptions()

        def compile_stub(prereqs):
            return None, "host-boundary-stub"

        def launch_stub(kernel, options, values, key):
            obj.last_values = values

        obj._compile_and_cache = compile_stub
        obj._run_launcher = launch_stub
        if scope == "signature":
            target = (lambda: inspect.signature(obj.fn)) if mode == "baseline" else obj._get_signature
        else:
            target = obj._run
        target()
        if path == "miss":

            def operation():
                obj.__dict__.pop("_signature_cache", None)
                return target()
        elif path == "invalidate":

            def operation():
                fn.__kwdefaults__["flag"] = not fn.__kwdefaults__["flag"]
                return target()
        else:
            operation = target
        return operation

    report = {
        "python":
        sys.version, "cpu":
        platform.processor(), "platform":
        platform.platform(), "pid":
        os.getpid(), "module":
        jm.__file__, "affinity_before":
        affinity, "affinity_used":
        sorted(os.sched_getaffinity(0)) if affinity else None, "rounds":
        args.rounds, "iters":
        args.iters, "warmup":
        args.warmup, "scope_note":
        "Host methods only; compile/cache and launch boundaries are stubs. "
        "No profiler or mock wrappers in timing; GC disabled within timed batches. "
        "Miss includes cache reset; invalidation includes keyword-default toggle.", "sources": {
            mode: hashlib.sha256(path.read_bytes()).hexdigest()
            for mode, path in (("baseline", args.baseline_source), ("candidate", args.candidate_source))
        }, "diagnostics": [], "samples": [], "summary": []
    }
    for arity in (2, 8):
        for scope in ("signature", "prepare"):
            for path in ("hit", "miss", "invalidate", "fallback"):
                for mode in ("baseline", "candidate"):
                    install(mode)
                    op = setup(mode, arity, path, scope)
                    profiler = cProfile.Profile()
                    profiler.enable()
                    for _ in range(10):
                        op()
                    profiler.disable()
                    stats = pstats.Stats(profiler).stats
                    counts = {
                        name: sum(value[1]
                                  for key, value in stats.items()
                                  if key[0] == inspect.__file__ and key[2] == name)
                        for name in ("signature", "bind", "apply_defaults")
                    }
                    counts.update({
                        name: sum(value[1]
                                  for key, value in stats.items()
                                  if key[2] == name)
                        for name in ("compile_stub", "launch_stub")
                    })
                    expected_parse = 0 if mode == "candidate" and path == "hit" else 10
                    expected_bound = 10 if scope == "prepare" else 0
                    if counts != dict(signature=expected_parse, bind=expected_bound, apply_defaults=expected_bound,
                                      compile_stub=expected_bound, launch_stub=expected_bound):
                        raise AssertionError((arity, scope, path, mode, counts))
                    report["diagnostics"].append(dict(arity=arity, scope=scope, path=path, mode=mode, **counts))
                series = {"baseline": [], "candidate": []}
                paired = []
                for round_index in range(args.rounds):
                    order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
                    values = {}
                    for mode in order:
                        install(mode)
                        op = setup(mode, arity, path, scope)
                        for _ in range(args.warmup):
                            op()
                        enabled = gc.isenabled()
                        gc.disable()
                        try:
                            start = time.perf_counter_ns()
                            for _ in range(args.iters):
                                op()
                            elapsed = time.perf_counter_ns() - start
                        finally:
                            if enabled:
                                gc.enable()
                        values[mode] = elapsed / args.iters
                        series[mode].append(values[mode])
                        report["samples"].append(
                            dict(arity=arity, scope=scope, path=path, mode=mode, round=round_index, order=list(order),
                                 ns=values[mode]))
                    paired.append((values["baseline"] - values["candidate"]) / values["baseline"] * 100)
                summary = dict(arity=arity, scope=scope, path=path, baseline_ns=statistics.median(series["baseline"]),
                               candidate_ns=statistics.median(series["candidate"]),
                               paired_reduction_pct=statistics.median(paired))
                report["summary"].append(summary)
                print(json.dumps(summary), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["status"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
