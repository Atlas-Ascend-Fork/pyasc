# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side tests for the te debugging helpers ``pretty_str``, ``printf``, and ``print_tensor``.

Pure Python — no MLIR bindings required. JIT emission (``ascendc.printf`` /
``ascendc.dump_tensor``) is covered by te_mlir/test_te_debug_emission.py.
"""
import contextlib
import io

import asc
import pytest

te = asc.experimental.te


# ----------------------------------------------------------------------------------
# pretty_str: scalars, dtypes, tuples
# ----------------------------------------------------------------------------------
def test_pretty_str_scalars():
    assert te.pretty_str(None) == "None"
    assert te.pretty_str(True) == "true"
    assert te.pretty_str(False) == "false"
    assert te.pretty_str(7) == "7"
    assert te.pretty_str(1.5) == "1.5"
    assert te.pretty_str("raw") == "raw"


def test_pretty_str_dtype():
    assert te.pretty_str(te.f16) == "float16"
    assert te.pretty_str(te.T.f32) == "float32"
    assert te.pretty_str(te.as_dtype("half")) == "float16"


def test_pretty_str_tuples():
    assert te.pretty_str(()) == "()"
    assert te.pretty_str((4, )) == "(4)"
    assert te.pretty_str((4, 8)) == "(4,8)"
    assert te.pretty_str(((16, 8), (16, 4))) == "((16,8),(16,4))"
    assert te.pretty_str([2, [3, 4]]) == "(2,(3,4))"


# ----------------------------------------------------------------------------------
# pretty_str: host descriptors (layout / pointer / tensor)
# ----------------------------------------------------------------------------------
def test_pretty_str_layout():
    layout = te.make_nd_ext_layout(128, 64)
    assert te.pretty_str(layout) == "((1,128),(1,64)):((0,64),(0,1))"
    nz = te.make_nz_layout(128, 64, dtype="f16")
    assert te.pretty_str(nz) == "((16,8),(16,4)):((16,256),(1,2048))"


def test_pretty_str_renders_a_traced_leaf_inside_a_layout():
    """A dynamic layout must read `?`, not the TraceInt wrapper's repr.

    This is what next_work.md item 6 names: the eager trace always ran builtin
    print, but a dynamic layout came out as a TraceInt object address. A host
    Layout used to delegate to its own repr here, whose leaf formatter does not
    know traced scalars.
    """
    from asc.experimental.te._te_trace import trace_te_module
    from asc.language.core.dtype import float32

    seen = {}

    def kernel(gm_src: asc.GlobalAddress, gm_dst: asc.GlobalAddress):
        n = te.get_block_idx() + 64
        seen["dynamic"] = te.pretty_str(te.make_layout((n, ), stride=(1, )))
        seen["nested"] = te.pretty_str(te.make_layout((n, 4), stride=(4, 1)))
        seen["static"] = te.pretty_str(te.make_layout((8, 4), stride=(4, 1)))

    trace = trace_te_module(kernel, [float32, float32], func_name="pretty_dynamic")
    try:
        trace.finalize()
    finally:
        trace.close()

    assert seen == {"dynamic": "(?):(1)", "nested": "(?,4):(4,1)", "static": "(8,4):(4,1)"}


def test_print_renders_te_values(capsys):
    te.print(te.make_layout((5, 4), stride=(4, 1)))
    assert capsys.readouterr().out == "(5,4):(4,1)\n"

    te.print("a", 1, te.dyn)
    assert capsys.readouterr().out == "a 1 ?\n"

    te.print("x", "y", sep="-", end="!\n")
    assert capsys.readouterr().out == "x-y!\n"


def test_print_is_host_only(capsys):
    """Inside @asc.jit it prints at trace time and emits nothing."""
    from asc.experimental.te._te_trace import trace_te_module
    from asc.language.core.dtype import float32

    def kernel(gm_src: asc.GlobalAddress, gm_dst: asc.GlobalAddress):
        n = te.get_block_idx() + 64
        te.print("traced:", te.make_layout((n, ), stride=(1, )))

    trace = trace_te_module(kernel, [float32, float32], func_name="print_host_only")
    try:
        typed = trace.finalize()
        # The typed text carries the verbatim C++ helper block, so match the
        # op spellings rather than bare substrings: no device action at all.
        for op in ("te.copy(", "te.add(", "te.mul(", "ascendc.printf", "ascendc.dump_tensor"):
            assert op not in typed, f"te.print emitted a device {op}"
    finally:
        trace.close()
    assert capsys.readouterr().out == "traced: (?):(1)\n"


def test_pretty_str_pointer():
    ptr = te.make_gm_mem_ptr("gm_x", dtype=te.T.f16)
    assert te.pretty_str(ptr) == "ptr<GM, half>"
    l1 = te.make_l1_mem_ptr("l1_a", dtype="f32")
    assert te.pretty_str(l1) == "ptr<L1, float>"


def test_pretty_str_tensor():
    tensor = te.make_tensor(te.make_l1_mem_ptr("l1_a", dtype=te.T.f16), te.make_nz_layout(128, 64, dtype="f16"))
    assert te.pretty_str(tensor) == "L1 tensor<half> ((16,8),(16,4)):((16,256),(1,2048))"
    gm = te.make_tensor(te.make_gm_mem_ptr("gm_a", dtype="f16"), te.make_nd_ext_layout(8, 8))
    assert te.pretty_str(gm) == "GM tensor<half> ((1,8),(1,8)):((0,8),(0,1))"


def test_pretty_str_unknown_falls_back_to_str():

    class Custom:

        def __str__(self):
            return "custom-object"

    assert te.pretty_str(Custom()) == "custom-object"


# ----------------------------------------------------------------------------------
# printf on the host: direct values, {} slots, C-style conversions
# ----------------------------------------------------------------------------------
def test_printf_direct_values(capsys):
    te.printf("hello")
    assert capsys.readouterr().out == "hello\n"
    te.printf("block", 3, (2, 4))
    assert capsys.readouterr().out == "block 3 (2,4)\n"


def test_printf_generic_slots(capsys):
    te.printf("shape={} stride={}", (128, 64), (64, 1))
    assert capsys.readouterr().out == "shape=(128,64) stride=(64,1)\n"


def test_printf_c_style_conversions(capsys):
    te.printf("n=%d hex=%x", 255, 255)
    assert capsys.readouterr().out == "n=255 hex=ff\n"
    te.printf("pi=%.2f", 3.14159)
    assert capsys.readouterr().out == "pi=3.14\n"
    te.printf("name=%s", "kernel")
    assert capsys.readouterr().out == "name=kernel\n"


def test_printf_mixed_slots(capsys):
    layout = te.make_nd_ext_layout(8, 8)
    te.printf("layout={} n=%d", layout, 4)
    assert capsys.readouterr().out == "layout=((1,8),(1,8)):((0,8),(0,1)) n=4\n"


def test_printf_percent_escape(capsys):
    te.printf("100%%")
    assert capsys.readouterr().out == "100%\n"
    te.printf("progress: %d%%", 50)
    assert capsys.readouterr().out == "progress: 50%\n"


def test_printf_end(capsys):
    te.printf("no newline", end="")
    assert capsys.readouterr().out == "no newline"
    te.printf("two", end="\n\n")
    assert capsys.readouterr().out == "two\n\n"


def test_print_tensor_host_metadata_and_contents(capsys):
    import numpy as np

    buf = np.arange(6, dtype=np.float16).reshape(2, 3)
    tensor = te.from_dlpack(buf)
    te.print_tensor(tensor)
    out = capsys.readouterr().out
    assert "GM tensor<" in out
    assert "0." in out or "0," in out or "0 " in out
    assert "5." in out or "5," in out or " 5" in out


def test_print_tensor_host_verbose_and_cap(capsys):
    import numpy as np

    buf = np.arange(8, dtype=np.float16)
    tensor = te.from_dlpack(buf)
    te.print_tensor(tensor, verbose=True, dump_size=3)
    out = capsys.readouterr().out
    assert "(0,):" in out or "(0,)" in out
    assert "more" in out


def test_print_tensor_host_descriptor_has_no_contents(capsys):
    tensor = te.make_tensor(te.make_gm_mem_ptr("gm_a", dtype="f16"), te.make_nd_ext_layout(8, 8))
    te.print_tensor(tensor)
    out = capsys.readouterr().out
    assert "GM tensor<half>" in out
    assert out.count("\n") == 1


def test_print_tensor_rejects_non_tensor():
    with pytest.raises(TypeError, match="te tensor"):
        te.print_tensor(te.make_layout((4, 4)))
    with pytest.raises(TypeError, match="te tensor"):
        te.print_tensor((2, 3))
    tensor = te.make_tensor(te.make_gm_mem_ptr("gm_a", dtype="f16"), te.make_nd_ext_layout(8, 8))
    with pytest.raises(ValueError, match="dump_size"):
        te.print_tensor(tensor, dump_size=0)
    with pytest.raises(TypeError, match="desc"):
        te.print_tensor(tensor, desc=-1)


def test_printf_errors():
    with pytest.raises(ValueError, match="at least one argument"):
        te.printf()
    with pytest.raises(ValueError, match="not enough arguments"):
        te.printf("n=%d m=%d", 1)
    with pytest.raises(ValueError, match="too many arguments"):
        te.printf("n=%d", 1, 2)
    with pytest.raises(TypeError, match="cannot format"):
        te.printf("n=%d", "not-an-int")
    with pytest.raises(TypeError, match="end must be a string"):
        te.printf("x", end=None)


def test_print_tensor_print_type_controls_the_metadata_line():
    """CANN 9.3.0's flag for whether the pointer and layout precede the elements."""
    import numpy as np

    tensor = te.from_dlpack(np.arange(4, dtype=np.float16).reshape(2, 2))
    with_meta = io.StringIO()
    with contextlib.redirect_stdout(with_meta):
        te.print_tensor(tensor)
    assert "GM tensor" in with_meta.getvalue()

    without_meta = io.StringIO()
    with contextlib.redirect_stdout(without_meta):
        te.print_tensor(tensor, print_type=False)
    assert "GM tensor" not in without_meta.getvalue()
    # The elements are still printed.
    assert "0." in without_meta.getvalue()
