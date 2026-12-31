# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reject offset/frame literals before MLIR i32 construction can truncate them."""
import asc
import pytest
from asc.experimental import te
from asc.experimental.te._te_trace import trace_te_module
from asc.experimental.te.errors import UnsupportedFeatureError
from asc.language.core.dtype import float32


def _libpyasc_available():
    try:
        from asc._C import ir
        ctx = ir.Context()
        ir.load_dialects(ctx)
        from asc.experimental.te._mlir_ctx import load_te_dialects
        load_te_dialects(ctx)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _libpyasc_available(), reason="needs asc._C / libpyasc bindings")


def _literal_tensor(a: asc.GlobalAddress, kind: te.Constexpr, value: te.Constexpr):
    if kind == "offset":
        pointer = te.make_local_mem_ptr(te.AddressSpace.ub, dtype="f32", offset=value)
        layout = te.make_layout((64, ), stride=(1, ))
    else:
        pointer = te.make_local_mem_ptr(te.AddressSpace.ub, dtype="f32", offset=0)
        layout = te.make_nd_ext_layout(value, 64)
    te.make_tensor(pointer, layout)


@pytest.mark.parametrize("kind,diagnostic", [("offset", "local byte offset literal must fit signed i32"),
                                             ("frame", "frame layout extent literal must fit signed i32")])
@pytest.mark.parametrize("value", [-(1 << 32), -(1 << 31) - 1, 1 << 31, 1 << 32, (1 << 32) + 1])
def test_out_of_range_literals_fail_before_truncation(kind, diagnostic, value):
    with pytest.raises(UnsupportedFeatureError, match=diagnostic):
        trace = trace_te_module(_literal_tensor, [float32], func_name="literal_tensor",
                                constexprs={"kind": kind, "value": value})
        trace.close()


@pytest.mark.parametrize("value", [-(1 << 31), -32, 0, (1 << 31) - 1])
def test_in_range_offsets_remain_available_to_action_verifiers(value):
    trace = trace_te_module(_literal_tensor, [float32], func_name="literal_tensor",
                            constexprs={"kind": "offset", "value": value})
    try:
        text = trace.finalize()
        assert f"arith.constant {value} : i32" in text
    finally:
        trace.close()


@pytest.mark.parametrize("value", [1, 64, (1 << 31) - 1])
def test_in_range_frame_extents_are_not_narrowed(value):
    trace = trace_te_module(_literal_tensor, [float32], func_name="literal_tensor",
                            constexprs={"kind": "frame", "value": value})
    try:
        text = trace.finalize()
        assert f"arith.constant {value} : i32" in text
    finally:
        trace.close()
