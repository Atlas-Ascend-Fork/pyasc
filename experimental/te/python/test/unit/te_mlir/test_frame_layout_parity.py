# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Parity lock: the Ascend fractal formulas are written TWICE — once host-side in Python
(``layout.py:_build_*_layout``) and once in C++ (``FrameLayout.cpp:materializeFrameLayout``).
This diffs the two value-for-value over a grid of (pattern, m, n), so a drift between them
(e.g. the historical NN odd-m / raw-m stride mismatch) fails a routine test instead of
silently miscompiling. (P0/P1 single-source minimum-viable step, #6/#7.)
"""
import re

import pytest

from asc.experimental.te import layout as L

try:
    from asc._mlir import ir as _ir  # noqa: F401
    _HAVE_MLIR = True
except Exception:  # pragma: no cover - import guard
    _HAVE_MLIR = False

requires_mlir = pytest.mark.skipif(
    not _HAVE_MLIR, reason="asc._mlir bindings not importable (set LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib)")

_LEAF = re.compile(r"#te\.int<(-?\d+), 32, true>")


def _flat(int_tuple_type) -> list:
    return [int(v) for v in _LEAF.findall(str(int_tuple_type.attr))]


def _zero_singletons(shape, stride):
    # shape-1 modes carry a wildcard (stride-0 canonical) stride; normalize before comparing.
    return [0 if s == 1 else d for s, d in zip(shape, stride)]


def _cpp_frame(pattern_name, m, n, trait_str):
    """Build te.make_frame_layout(<pattern>, m, n) in-process, run te-fold-frame-layout (the C++
    materializeFrameLayout), and return the materialized (shape, stride) flat leaf lists."""
    from asc._mlir import ir
    from asc._mlir.dialects import arith, func, te
    from asc._mlir.dialects.te import LayoutType
    from asc._mlir.passmanager import PassManager

    with ir.Context(), ir.Location.unknown():
        i32 = ir.IntegerType.get_signless(32)
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp("f", ([], []))
            with ir.InsertionPoint(fn.add_entry_block()):
                dm = arith.ConstantOp(i32, m).result
                dn = arith.ConstantOp(i32, n).result
                kw = {"pattern": getattr(te.LayoutPattern, pattern_name)}
                if trait_str is not None:
                    kw["trait"] = ir.Attribute.parse(trait_str)
                te.MakeFrameLayoutOp([dm, dn], **kw)
                func.ReturnOp([])
        assert module.operation.verify()
        PassManager.parse("builtin.module(te-fold-frame-layout)").run(module.operation)
        body = module.body.operations[0].regions[0].blocks[0]
        for op in body.operations:
            if op.operation.name == "te.make_layout":
                lt = LayoutType(op.results[0].type)
                return _flat(lt.shape), _flat(lt.stride)
        raise AssertionError(f"te-fold-frame-layout did not materialize a make_layout:\n{module}")


# pattern -> (python builder, MLIR pattern name, trait string or None). Default c0 (16 for the
# 16-fractals, 2 for NN). Even m only — NN requires even m (the odd case is a separate guard test).
_C16_TRAIT = "#te.layout_trait<dtype = f16, c0 = 16>"
_CASES = [
    ("NZ", L._build_nz_layout, "NZ", _C16_TRAIT),
    ("ZN", L._build_zn_layout, "ZN", _C16_TRAIT),
    ("ZZ", L._build_zz_layout, "ZZ", _C16_TRAIT),
    ("L0C", L._build_l0c_layout, "L0C", None),
    ("NN", L._build_nn_layout, "NN", None),
    ("ND", L._build_nd_layout, "ND", None),
    ("DN", L._build_dn_layout, "DN", None),
]

_MN = [(16, 16), (32, 64), (128, 256), (64, 256), (48, 24), (80, 96)]


@requires_mlir
@pytest.mark.parametrize("name,builder,pat,trait", _CASES, ids=[c[0] for c in _CASES])
@pytest.mark.parametrize("m,n", _MN, ids=[f"{m}x{n}" for m, n in _MN])
def test_python_vs_cpp_frame_formula_parity(name, builder, pat, trait, m, n):
    ref = builder(m, n)
    py_shape, py_stride = ref.flat_shape(), ref.flat_stride()
    cpp_shape, cpp_stride = _cpp_frame(pat, m, n, trait)
    assert cpp_shape == py_shape, f"{name} {m}x{n}: C++ shape {cpp_shape} != Python {py_shape}"
    assert _zero_singletons(cpp_shape, cpp_stride) == _zero_singletons(py_shape, py_stride), \
        f"{name} {m}x{n}: C++ stride {cpp_stride} != Python {py_stride}"
