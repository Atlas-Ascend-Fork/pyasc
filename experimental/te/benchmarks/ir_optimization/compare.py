#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pair pre/post-optimization Ascend C artifacts on a physical Ascend 950PR.

The input directories use the ``<sample>/dump/ascendc.cpp`` layout produced by
PYASC_DUMP_PATH. Compilation is separated from warmed, interleaved launches.
Run the whole command under msprof and use summarize.py for device durations.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import statistics
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asc._C import ir
from asc.experimental.te.runtime import TeCompileOptions, TeCompiler
from asc.runtime.config import Backend, KernelType, Platform, set_platform
from asc.runtime.launcher import Launcher, LaunchOptions

TE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Spec:
    kernel: str
    argument_count: int
    kernel_type: KernelType
    kind: str


SPECS = {
    "06": Spec("matmul_tensor_api_kernel", 3, KernelType.AIC_ONLY, "gemm_16"),
    "06a": Spec("matmul_algebra_kernel", 3, KernelType.AIC_ONLY, "gemm_16"),
    "09": Spec("matmul_pipeline_tensor_api_kernel", 3, KernelType.AIC_ONLY, "gemm_pipeline"),
    "13": Spec("dynamic_extent_gemm", 6, KernelType.AIC_ONLY, "gemm_dynamic"),
    "16": Spec("identity_copy", 2, KernelType.AIV_ONLY, "identity"),
    "20": Spec("gemm_l0c_to_ub", 3, KernelType.AIC_ONLY, "gemm_16"),
    "22": Spec("advanced_token_gemm", 3, KernelType.AIC_ONLY, "gemm_16"),
    "25": Spec("vector_arithmetic_operations", 3, KernelType.AIV_ONLY, "vector_f32"),
}


def text_section(binary):
    """Read .text from the little-endian ELF64 emitted for dav-3510."""
    if binary[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected a little-endian ELF64 kernel")
    offset = struct.unpack_from("<Q", binary, 40)[0]
    entry_size, count, names_index = struct.unpack_from("<HHH", binary, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", binary, offset + i * entry_size) for i in range(count)]
    names = sections[names_index]
    strings = binary[names[4]:names[4] + names[5]]
    for section in sections:
        name = strings[section[0]:].split(b"\0", 1)[0]
        if name == b".text":
            return binary[section[4]:section[4] + section[5]]
    raise ValueError("kernel ELF has no .text section")


def load_module(relative):
    path = TE_ROOT / "examples/tensor_api" / relative
    spec = importlib.util.spec_from_file_location("te_ir_opt_" + path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gemm_case(m, n, k, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-10, 10, (m, k)).astype(np.float16)
    b = rng.integers(-10, 10, (k, n)).astype(np.float16)
    initial = np.zeros((m, n), dtype=np.float16)
    golden = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
    return {
        "name": f"{m}x{n}x{k}",
        "inputs": (a, b),
        "initial": initial,
        "scalars": (m, n, k),
        "golden": golden,
        "tolerance": 1e-3,
    }


def make_cases(kind):
    if kind == "gemm_16":
        return [gemm_case(16, 16, 16, 6)]
    if kind == "gemm_pipeline":
        return [gemm_case(16, 16, 64, 9)]
    if kind == "gemm_dynamic":
        return [gemm_case(*shape, 13) for shape in ((16, 16, 16), (16, 32, 16), (32, 16, 32), (17, 19, 23))]
    if kind == "identity":
        rng = np.random.default_rng(16)
        source = rng.uniform(-4, 4, (16, 16)).astype(np.float16)
        return [{
            "name": "16x16", "inputs": (source, ), "initial": np.zeros_like(source), "scalars": (), "golden": source,
            "tolerance": 0.0
        }]
    if kind == "vector_f32":
        module = load_module("25_vector_arithmetic/vector_arithmetic.py")
        a, b = module.make_operands("f32")
        initial = np.full((module.ARITHMETIC_CASE_COUNT, module.ROW_CAPACITY), -91, dtype=np.float32)
        golden, records = module.expected_operations_output(a, b, initial)
        return [{
            "name": "f32_operations", "inputs": (a, b), "initial": initial, "scalars": (), "golden": golden,
            "tolerance": 0.0, "vector_module": module, "vector_records": records
        }]
    raise ValueError(kind)


def arguments(case, output):
    return (*case["inputs"], output, *case["scalars"])


def verify(case, output):
    if "vector_module" in case:
        module = case["vector_module"]
        module._verify_with_division(output, case["golden"], case["vector_records"], "f32")
    elif case["tolerance"]:
        np.testing.assert_allclose(output, case["golden"], rtol=case["tolerance"], atol=case["tolerance"])
    else:
        np.testing.assert_array_equal(output, case["golden"])


def kernel_body(source, kernel):
    return source.split(f"void {kernel}(", 1)[1]


def source_metrics(source, kernel):
    body = kernel_body(source, kernel)
    return {
        "source_bytes": len(source.encode()),
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "kernel_sync_pipe_calls": len(re.findall(r"\bsync_pipe\(", body)),
        "kernel_token_wait_calls": len(re.findall(r"\bPyAscTeWaitToken[A-Za-z0-9_]*\(", body)),
        "kernel_event_notify_calls": len(re.findall(r"\bPyAscTeEventNotify<", body)),
        "kernel_event_wait_calls": len(re.findall(r"\bPyAscTeEventWait<", body)),
        "kernel_make_shape_calls": len(re.findall(r"\bmake_shape\(", body)),
        "kernel_make_frame_layout_calls": len(re.findall(r"\bmake_frame_layout<", body)),
        "kernel_make_tensor_calls": len(re.findall(r"\bmake_tensor\(", body)),
    }


def timing(values):
    return {
        "count": len(values),
        "min_seconds": min(values),
        "median_seconds": statistics.median(values),
        "mean_seconds": statistics.fmean(values),
        "p95_seconds": float(np.percentile(values, 95)),
        "max_seconds": max(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--optimized-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", nargs="+", choices=sorted(SPECS), default=sorted(SPECS))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--compile-repeat", type=int, default=1)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1 or args.compile_repeat < 1:
        parser.error("warmup must be non-negative; repeat and compile-repeat must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    set_platform(Backend.NPU, Platform.Ascend950PR_9579, device_id=0)
    launcher = Launcher(LaunchOptions(core_num=1))
    report = {
        "backend": "NPU", "soc": "Ascend950PR_9579", "warmup": args.warmup, "repeat": args.repeat, "compile_repeat":
        args.compile_repeat, "samples": {}
    }
    for sample in args.samples:
        spec = SPECS[sample]
        sample_output = args.output / sample
        sample_output.mkdir(exist_ok=True)
        sources = {}
        for label, root in (("baseline", args.baseline_root), ("optimized", args.optimized_root)):
            source_path = root / sample / "dump/ascendc.cpp"
            source = source_path.read_text()
            if label == "optimized":
                source = source.replace(f"void {spec.kernel}(", f"void {spec.kernel}_ir_opt(", 1)
            sources[label] = source
        options = TeCompileOptions(kernel_type=spec.kernel_type,
                                   matmul_cube_only=spec.kernel_type == KernelType.AIC_ONLY, auto_sync=False,
                                   npu_arch="dav-3510")
        compiler = TeCompiler(options)
        kernels = {}
        sample_report = {"kernel": spec.kernel, "kind": spec.kind, "variants": {}, "cases": []}
        for label, source in sources.items():
            name = spec.kernel + ("_ir_opt" if label == "optimized" else "")
            (sample_output / f"{label}.cpp").write_text(source)
            compile_samples = []
            for _ in range(args.compile_repeat):
                started = time.perf_counter()
                kernel = compiler.run_compilation(source,
                                                  kernel_args=(ir.KernelArgument.Explicit, ) * spec.argument_count)
                compile_samples.append(time.perf_counter() - started)
            binary = kernel.binary
            text = text_section(binary)
            (sample_output / f"{label}.o").write_bytes(binary)
            (sample_output / f"{label}.text").write_bytes(text)
            kernels[label] = (name, kernel)
            sample_report["variants"][label] = {
                **source_metrics(source, name),
                "compile_seconds": statistics.median(compile_samples),
                "compile_samples_seconds": compile_samples,
                "text_bytes": len(text),
                "text_sha256": hashlib.sha256(text).hexdigest(),
                "host_wall_by_case": {},
            }
        sample_report["identical_text"] = (sample_report["variants"]["baseline"]["text_sha256"] ==
                                           sample_report["variants"]["optimized"]["text_sha256"])
        for case in make_cases(spec.kind):
            case_report = {"name": case["name"], "launches_per_variant": 1 + args.warmup + args.repeat}
            for label, (name, kernel) in kernels.items():
                output = case["initial"].copy()
                launcher.run(kernel, name, arguments(case, output))
                verify(case, output)
            for index in range(args.warmup + args.repeat):
                order = ("baseline", "optimized") if index % 2 == 0 else ("optimized", "baseline")
                outputs = {}
                for label in order:
                    name, kernel = kernels[label]
                    output = case["initial"].copy()
                    started = time.perf_counter()
                    launcher.run(kernel, name, arguments(case, output))
                    elapsed = time.perf_counter() - started
                    verify(case, output)
                    outputs[label] = output
                    if index >= args.warmup:
                        sample_report["variants"][label]["host_wall_by_case"].setdefault(case["name"],
                                                                                         []).append(elapsed)
                if index >= args.warmup:
                    np.testing.assert_array_equal(outputs["baseline"], outputs["optimized"])
            for label in kernels:
                values = sample_report["variants"][label]["host_wall_by_case"].pop(case["name"])
                sample_report["variants"][label]["host_wall_by_case"][case["name"]] = timing(values)
            case_report["numerics"] = "golden checks and exact baseline/optimized output comparison passed"
            sample_report["cases"].append(case_report)
        report["samples"][sample] = sample_report
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"PASS {sample}: {len(sample_report['cases'])} case(s), identical_text={sample_report['identical_text']}",
              flush=True)
    print(json.dumps({"output": str(args.output), "samples": list(report["samples"])}, indent=2), flush=True)


if __name__ == "__main__":
    main()
