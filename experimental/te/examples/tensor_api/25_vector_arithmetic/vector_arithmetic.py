#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Whole-tile Vector arithmetic, tails, exact aliases, and padding on dav-3510.

Each dtype specializes two AIV kernels. ``vector_arithmetic_matrix`` runs 64
cases: eight logical lengths, add/mul, and separate/dst=lhs/dst=rhs/all-same
buffers. ``vector_arithmetic_operations`` runs 16 cases covering the rest of
the arithmetic set CANN 9.3.0 declares - sub/div/max/min - over two lengths and
the two alias shapes that differ in kind rather than in which slot is shared.
Tuple loops execute at trace time. DMA views include 32-byte padding, whereas
direct arithmetic views contain only the logical elements. GM slices are used
only for copy operations. All pipeline transitions are explicit.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "python"))

import asc
import asc.experimental.te
import asc.lib.runtime as rt
from asc.experimental import te
from asc.runtime import config

LENGTHS = (1, 63, 64, 65, 127, 128, 129, 513)
OPERATIONS = ("add", "mul")
ALIASES = ("separate", "lhs", "rhs", "both")
ROW_CAPACITY = 1024
CASE_COUNT = len(LENGTHS) * len(OPERATIONS) * len(ALIASES)
UB_SLOT_BYTES = 4096

# The rest of the arithmetic set. "lhs"/"rhs" only select which slot the
# destination reuses, and the arithmetic is elementwise, so those two add no
# coverage an op can fail independently of add/mul; "separate" and "both" do.
# Length 65 is a partial register, 128 a whole f32/f16 register pair.
ARITHMETIC_OPERATIONS = ("sub", "div", "max", "min")
ARITHMETIC_LENGTHS = (65, 128)
ARITHMETIC_ALIASES = ("separate", "both")
ARITHMETIC_CASE_COUNT = len(ARITHMETIC_LENGTHS) * len(ARITHMETIC_OPERATIONS) * len(ARITHMETIC_ALIASES)


@asc.jit
def _trace_case(operation, length, alias, dtype, itemsize, row, gm_a, gm_b, gm_output):
    """Emit one arithmetic case: DMA in, whole-tile arithmetic, DMA out.

    Runs at trace time, so both kernels share one description of the case body
    and cannot drift apart.
    """
    padded = ((length * itemsize + 31) // 32) * 32 // itemsize
    dma_layout = te.make_nd_ext_layout(1, padded)
    a_dma = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=0), dma_layout)
    b_dma = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=UB_SLOT_BYTES), dma_layout)
    c_dma = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=2 * UB_SLOT_BYTES), dma_layout)
    gm_a_tile = te.slice_(gm_a, te.make_coord(0, 0), te.make_shape(1, padded))
    gm_b_tile = te.slice_(gm_b, te.make_coord(0, 0), te.make_shape(1, padded))
    gm_out_tile = te.slice_(gm_output, te.make_coord(row, 0), te.make_shape(1, padded))
    te.copy(te.CopyGM2UB(), a_dma, gm_a_tile)
    te.copy(te.CopyGM2UB(), b_dma, gm_b_tile)
    # Initialize the destination's padding, so masked-store errors are observable.
    te.copy(te.CopyGM2UB(), c_dma, gm_out_tile)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_V, 0)

    rhs_offset = 0 if alias == "both" else UB_SLOT_BYTES
    dst_offset = (0 if alias in ("lhs", "both") else UB_SLOT_BYTES if alias == "rhs" else 2 * UB_SLOT_BYTES)
    logical = te.make_layout((length, ), stride=(1, ))
    lhs = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=0), logical)
    rhs = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=rhs_offset), logical)
    dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=dst_offset), logical)
    getattr(te, operation)(dst, lhs, rhs)

    asc.experimental.te.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.V_MTE3, 0)
    result_dma = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=dst_offset), dma_layout)
    te.copy(te.CopyUB2GM(), gm_out_tile, result_dma)
    # Complete writeback before the next case reuses these UB slots.
    asc.experimental.te.set_flag(asc.HardEvent.MTE3_MTE2, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


@asc.jit(always_compile=False, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def vector_arithmetic_matrix(a: asc.GlobalAddress, b: asc.GlobalAddress, output: asc.GlobalAddress,
                             dtype: te.Constexpr):
    """Compute all tail/alias cases without recompiling for each case."""
    itemsize = 2 if dtype == "f16" else 4
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(1, ROW_CAPACITY))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(1, ROW_CAPACITY))
    gm_output = te.make_tensor(te.make_mem_ptr(output), te.make_nd_ext_layout(CASE_COUNT, ROW_CAPACITY))
    row = 0
    for length in LENGTHS:
        for operation in OPERATIONS:
            for alias in ALIASES:
                _trace_case(operation, length, alias, dtype, itemsize, row, gm_a, gm_b, gm_output)
                row += 1


@asc.jit(always_compile=False, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def vector_arithmetic_operations(a: asc.GlobalAddress, b: asc.GlobalAddress, output: asc.GlobalAddress,
                                 dtype: te.Constexpr):
    """Compute the sub/div/max/min cases over tails and in-place aliasing."""
    itemsize = 2 if dtype == "f16" else 4
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(1, ROW_CAPACITY))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(1, ROW_CAPACITY))
    gm_output = te.make_tensor(te.make_mem_ptr(output), te.make_nd_ext_layout(ARITHMETIC_CASE_COUNT, ROW_CAPACITY))
    row = 0
    for length in ARITHMETIC_LENGTHS:
        for operation in ARITHMETIC_OPERATIONS:
            for alias in ARITHMETIC_ALIASES:
                _trace_case(operation, length, alias, dtype, itemsize, row, gm_a, gm_b, gm_output)
                row += 1


def _numpy_dtype(dtype):
    return {"f16": np.float16, "f32": np.float32}[dtype]


def make_operands(dtype):
    """Finite random inputs exercise dtype rounding as well as tails.

    The divisor stays clear of zero: the magnitudes here make ``a / b`` a
    well-conditioned product rather than a limit case, which is the arithmetic
    the comparison is meant to pin down.
    """
    numpy_dtype = _numpy_dtype(dtype)
    rng = np.random.default_rng(21)
    a = rng.uniform(-2.0, 2.0, ROW_CAPACITY).astype(numpy_dtype)
    b = rng.uniform(-2.0, 2.0, ROW_CAPACITY).astype(numpy_dtype)
    b[np.abs(b) < 0.25] += 0.5
    return a, b


def _apply(operation, lhs, rhs):
    if operation == "add":
        return lhs + rhs
    if operation == "mul":
        return lhs * rhs
    if operation == "sub":
        return lhs - rhs
    if operation == "div":
        return lhs / rhs
    if operation == "max":
        return np.maximum(lhs, rhs)
    return np.minimum(lhs, rhs)


def _expected_row(expected, row, a, b, length, operation, alias):
    """Fold one case into ``expected``; returns the padded-element count."""
    padded = ((length * a.itemsize + 31) // 32) * 32 // a.itemsize
    if alias in ("lhs", "both"):
        expected[row, :padded] = a[:padded]
    elif alias == "rhs":
        expected[row, :padded] = b[:padded]
    rhs = a if alias == "both" else b
    expected[row, :length] = _apply(operation, a[:length], rhs[:length])
    return padded


def _expected_cases(a, b, initial, lengths, operations, aliases):
    expected = initial.copy()
    records = []
    row = 0
    for length in lengths:
        for operation in operations:
            for alias in aliases:
                padded = _expected_row(expected, row, a, b, length, operation, alias)
                records.append({"length": length, "operation": operation, "alias": alias, "padded_elements": padded})
                row += 1
    return expected, records


def make_inputs(dtype):
    a, b = make_operands(dtype)
    return a, b, np.full((CASE_COUNT, ROW_CAPACITY), -91, dtype=_numpy_dtype(dtype))


def expected_output(a, b, initial):
    return _expected_cases(a, b, initial, LENGTHS, OPERATIONS, ALIASES)


def expected_operations_output(a, b, initial):
    return _expected_cases(a, b, initial, ARITHMETIC_LENGTHS, ARITHMETIC_OPERATIONS, ARITHMETIC_ALIASES)


def _run(kernel, dtype, rows, expectations, verify):
    config.set_platform(config.Backend.Model, config.Platform.Ascend950PR_9599)
    a, b = make_operands(dtype)
    output = np.full((rows, ROW_CAPACITY), -91, dtype=_numpy_dtype(dtype))
    expected, records = expectations(a, b, output)
    kernel[1, rt.current_stream()](a, b, output, dtype)
    # Covers valid elements, padding copied from aliased inputs, and all GM guards.
    verify(output, expected, records)
    return records


# One ULP at the operand dtype. Addition, subtraction, multiplication, maximum,
# and minimum are exact by definition. Division is the device's own: on the
# dav-3510 Model, f32 lands within one ULP of the correctly rounded result
# (measured over 386 elements: 350 exact, 26 one ULP low, 10 one ULP high)
# and f16 agreed exactly on this data. The bound below is the contract; the
# f16 exactness is an observation on these inputs.
_ONE_ULP_RTOL = {"f16": 2.0**-10, "f32": 2.0**-23}


def _verify_exact(output, expected, records):
    np.testing.assert_array_equal(output, expected)


def _verify_with_division(output, expected, records, dtype):
    for row, record in enumerate(records):
        extent = record["padded_elements"]
        if record["operation"] == "div":
            np.testing.assert_allclose(output[row, :extent], expected[row, :extent], rtol=_ONE_ULP_RTOL[dtype], atol=0)
        else:
            np.testing.assert_array_equal(output[row, :extent], expected[row, :extent])


def run_model(dtype, kernel=None):
    records = _run(vector_arithmetic_matrix if kernel is None else kernel, dtype, CASE_COUNT, expected_output,
                   _verify_exact)
    return [{"dtype": dtype, **record, "status": "pass"} for record in records]


def run_operations_model(dtype, kernel=None):
    records = _run(vector_arithmetic_operations if kernel is None else kernel, dtype, ARITHMETIC_CASE_COUNT,
                   expected_operations_output, lambda out, exp, recs: _verify_with_division(out, exp, recs, dtype))
    return [{"dtype": dtype, **record, "status": "pass"} for record in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("f16", "f32", "all"), default="all")
    parser.add_argument("--json", type=Path, help="optional numerical-results file")
    args = parser.parse_args()
    records = []
    for dtype in (("f16", "f32") if args.dtype == "all" else (args.dtype, )):
        records.extend(run_model(dtype))
        print(f"PASS {dtype}: {CASE_COUNT} add/mul, tail, alias, and padding cases", flush=True)
        records.extend(run_operations_model(dtype))
        print(f"PASS {dtype}: {ARITHMETIC_CASE_COUNT} sub/div/max/min, tail, and alias cases", flush=True)
    if args.json:
        args.json.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
