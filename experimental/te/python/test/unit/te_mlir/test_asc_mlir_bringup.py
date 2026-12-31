# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase A DoD: self-contained `asc._mlir` upstream MLIR Python Bindings bring-up.

A1: import asc._mlir.ir + dialects.{ascendc,emitasc} and a functional Context.
A2: build func.func + emitasc.call_opaque + ascendc.set_flag with the generated op
    classes, in a Context that does NOT allow unregistered dialects, verify + print.
A3: parse a real 06_matmul codegen dump round-trip in asc._mlir.

Note: asc._mlir is a subpackage of `asc`, so importing it runs asc/__init__.py
(which eagerly imports the legacy asc._C DSL). "Self-contained" here means the
asc._mlir native libs do NOT link libpyasc (verified separately via ldd at build
time); these tests additionally exercise asc._C / asc._mlir same-process coexistence.
"""
import pathlib

import pytest

try:
    from asc._mlir import ir as _ir  # noqa: F401

    _HAVE_MLIR = True
except Exception:  # pragma: no cover - import guard
    _HAVE_MLIR = False

# Legacy ``asc._mlir`` bring-up checks only; the product frontend runs on asc._C.
pytestmark = pytest.mark.skipif(
    not _HAVE_MLIR,
    reason="asc._mlir bindings not importable (set LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib)",
)

_DATA = pathlib.Path(__file__).parent / "data"


def test_A1_import_and_context():
    from asc._mlir import ir
    from asc._mlir.dialects import ascendc, emitasc, func  # noqa: F401

    # generated op classes are present
    assert hasattr(emitasc, "CallOpaqueOp")
    assert hasattr(ascendc, "SetFlagOp")

    with ir.Context(), ir.Location.unknown():
        m = ir.Module.create()
        assert m.operation.verify()


def test_A2_build_verify_print():
    from asc._mlir import ir
    from asc._mlir.dialects import ascendc, emitasc, func

    with ir.Context() as ctx, ir.Location.unknown():
        # key: dialects are CAPI-registered, no allow_unregistered needed
        assert not ctx.allow_unregistered_dialects

        i32 = ir.IntegerType.get_signless(32)
        m = ir.Module.create()
        with ir.InsertionPoint(m.body):
            # take an i32 param to use as the set_flag eventId operand
            f = func.FuncOp("k", ([i32], []))
            entry = f.add_entry_block()
            with ir.InsertionPoint(entry):
                auto = ir.Type.parse('!emitc.opaque<"auto">')
                emitasc.CallOpaqueOp(auto, "Foo", [])

                # HardEvent is an integer-backed I32EnumAttr (MTE2_MTE1 == 0).
                # Phase A generates only op bindings (no Python attr-builder is
                # registered for AscendC_HardEventAttr), so the generated
                # SetFlagOp uses the event arg as-is: pass an explicit i32 attr,
                # not a bare int. Matches TeTrace.emit_flag (IntegerAttr, not a bare int).
                ascendc.SetFlagOp(ir.IntegerAttr.get(i32, 0), entry.arguments[0])

                func.ReturnOp([])

        assert m.operation.verify()
        text = str(m)
        assert "emitasc.call_opaque" in text
        assert "ascendc.set_flag" in text


def test_A3_parse_roundtrip():
    from asc._mlir import ir

    sample = _DATA / "06_matmul_phaseA.mlir"
    if not sample.exists():
        pytest.skip(f"A3 sample missing: {sample}")
    src = sample.read_text()

    with ir.Context():  # default: allow_unregistered_dialects = False
        m = ir.Module.parse(src)
        assert m.operation.verify()
        # round-trip: printing then re-parsing must stay valid
        m2 = ir.Module.parse(str(m))
        assert m2.operation.verify()
