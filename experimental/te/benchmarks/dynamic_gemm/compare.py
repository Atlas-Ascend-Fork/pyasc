# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the same dynamic GEMM in native C++ and TE; compare code and numbers.

Run from the repository root with PYTHONPATH=python and ASC_DEVKIT_PATH set.
This reports compiler cost and machine-code equality, not device throughput.
"""

import argparse
import hashlib
import importlib.util
import json
import struct
import time
from pathlib import Path

import numpy as np

from asc._C import ir
from asc.experimental.te._te_trace import compile_te_module, trace_te_module
from asc.experimental.te.runtime import TeCompileOptions, TeCompiler
from asc.language.core.dtype import half
from asc.runtime.config import Backend, KernelType, set_platform
from asc.runtime.launcher import Launcher, LaunchOptions


def text_section(binary):
    """Read .text from the little-endian ELF64 emitted by BiSheng for dav-3510."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("Model", "NPU"), default="Model")
    parser.add_argument("--check", action="store_true", help="run four numerical shapes on both compiled kernels")
    parser.add_argument("--require-identical-text", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    set_platform(Backend(args.backend), None)
    te_root = Path(__file__).resolve().parents[2]
    sample = te_root / "examples/tensor_api/13_dynamic_shape_tensor_api/dynamic_shape_tensor_api.py"
    spec = importlib.util.spec_from_file_location("te_dynamic_gemm_sample", sample)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = TeCompileOptions(kernel_type=KernelType.AIC_ONLY, matmul_cube_only=True, auto_sync=False,
                               npu_arch="dav-3510")
    start = time.perf_counter()
    trace = trace_te_module(module.dynamic_extent_gemm.fn, [half, half, half, "i32", "i32", "i32"],
                            func_name="dynamic_extent_gemm")
    try:
        trace.finalize()
        dsl_source = compile_te_module(trace.module, "dynamic_extent_gemm", options)
    finally:
        trace.close()
    report = {
        "backend": args.backend, "target": "dav-3510", "options": repr(options), "dsl_trace_lower_translate_seconds":
        time.perf_counter() - start, "cases": {}
    }
    sources = {"native": Path(__file__).with_name("native.cpp").read_text(), "dsl": dsl_source}
    compiler = TeCompiler(options)
    report["compiler"] = compiler.compiler
    report["devkit_roots"] = compiler._devkit_roots()
    kernels = {}
    machine_code = {}
    for label, source in sources.items():
        (args.output / f"{label}.cpp").write_text(source)
        start = time.perf_counter()
        kernel = compiler.run_compilation(source, kernel_args=(ir.KernelArgument.Explicit, ) * 6)
        elapsed = time.perf_counter() - start
        kernels[label] = kernel
        machine_code[label] = text_section(kernel.binary)
        (args.output / f"{label}.o").write_bytes(kernel.binary)
        (args.output / f"{label}.text").write_bytes(machine_code[label])
        report["cases"][label] = dict(compile_seconds=elapsed, text_bytes=len(machine_code[label]),
                                      text_sha256=hashlib.sha256(machine_code[label]).hexdigest())
    report["identical_text"] = machine_code["native"] == machine_code["dsl"]
    if args.check:
        rng = np.random.default_rng(0)
        shapes = ((16, 16, 16), (16, 32, 16), (32, 16, 32), (17, 19, 23))
        launcher = Launcher(LaunchOptions(core_num=1))
        for m, n, k in shapes:
            a = rng.integers(-10, 10, (m, k)).astype(np.float16)
            b = rng.integers(-10, 10, (k, n)).astype(np.float16)
            golden = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
            for kernel in kernels.values():
                c = np.zeros((m, n), dtype=np.float16)
                launcher.run(kernel, "dynamic_extent_gemm", (a, b, c, m, n, k))
                np.testing.assert_array_equal(c, golden)
        report["verified_shapes"] = shapes
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.require_identical_text and not report["identical_text"]:
        raise SystemExit("native and DSL machine code differ; inspect the artifacts before claiming parity")


if __name__ == "__main__":
    main()
