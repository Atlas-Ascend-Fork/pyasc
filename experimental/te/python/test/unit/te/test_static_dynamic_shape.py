# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side static vs dynamic shape / layout tests (CuTe-shaped).

No MLIR required. JIT emission is in te_mlir/test_te_emission.py.
"""
import pytest

import asc
from asc.experimental import te


def test_dyn_and_assume_host_placeholders():
    assert te.dyn == te.DynamicInt()
    assert te.dyn != te.DynamicInt(16)
    assert repr(te.dyn) == "?"
    assert repr(te.DynamicInt(16)) == "?{div=16}"
    assert te.pretty_str(te.dyn) == "?"
    assert te.pretty_str(te.assume(te.dyn, 8)) == "?{div=8}"
    assert te.assume(128, 16) == te.DynamicInt(16)
    with pytest.raises(ValueError, match="not divisible"):
        te.assume(15, 16)
    with pytest.raises(ValueError, match="positive"):
        te.DynamicInt(0)


def test_is_static_on_values_layouts_and_tensors():
    assert te.is_static(4) is True
    assert te.is_static(True) is False
    assert te.is_static((4, (2, 3))) is True
    assert te.is_static(te.dyn) is False
    assert te.is_static((4, te.dyn)) is False
    assert te.is_static(te.make_shape(te.dyn, 64)) is False
    layout = te.make_layout((4, 8))
    assert te.is_static(layout) is True
    assert te.is_static(te.mark_layout_dynamic(layout)) is False
    tensor = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 16))
    assert te.is_static(tensor) is True
    assert te.is_static(tensor.mark_layout_dynamic()) is False


def test_make_shape_and_layout_accept_dyn():
    assert te.make_shape(te.dyn, 64) == (te.dyn, 64)
    layout = te.make_layout((te.dyn, 64))
    assert layout.shape == (te.dyn, 64)
    assert layout.stride == (64, 1)
    assert te.pretty_str(layout) == "(?,64):(64,1)"
    assert te.size(layout) == te.dyn
    mixed = te.make_nd_ext_layout(te.dyn, 64)
    assert mixed.frame_args == (te.dyn, 64)
    assert te.is_static(mixed) is False
    assert te.pretty_str(mixed.shape) == "((1,?),(1,64))"


def test_mark_layout_dynamic_flat_and_leading_dim():
    # CuTe: (8,4,16,2):(2,16,64,1) → (?,?,?,?):(?,?,?,1)
    layout = te.make_layout((8, 4, 16, 2), stride=(2, 16, 64, 1))
    marked = te.mark_layout_dynamic(layout)
    assert marked.shape == (te.dyn, te.dyn, te.dyn, te.dyn)
    assert marked.stride == (te.dyn, te.dyn, te.dyn, 1)
    assert te.pretty_str(marked) == "(?,?,?,?):(?,?,?,1)"

    no_unit = te.make_layout((2, 2), stride=(8, 2))
    assert te.mark_layout_dynamic(no_unit).stride == (te.dyn, te.dyn)

    broadcast = te.make_layout((3, 1, 1, 5), stride=(5, 0, 0, 1))
    assert te.mark_layout_dynamic(broadcast).stride == (te.dyn, 0, 0, 1)

    with pytest.raises(ValueError, match="strides\\[leading_dim\\]"):
        te.mark_layout_dynamic(layout, leading_dim=1)


def test_mark_layout_dynamic_nd_ext_hierarchy():
    nd = te.make_nd_ext_layout(128, 64)
    marked = te.mark_layout_dynamic(nd)
    assert marked.shape == ((te.dyn, te.dyn), (te.dyn, te.dyn))
    assert marked.stride == ((0, te.dyn), (0, 1))
    assert marked.frame_args == (te.dyn, te.dyn)
    from_minus_one = te.mark_layout_dynamic(nd, leading_dim=-1)
    assert from_minus_one.stride == ((0, te.dyn), (0, 1))


def test_mark_layout_dynamic_on_tensor():
    tensor = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 16))
    marked = te.mark_layout_dynamic(tensor)
    assert isinstance(marked, te.GlobalTensor)
    assert te.is_static(marked) is False
    assert marked.layout.stride[-1][-1] == 1


def test_mark_compact_shape_dynamic_matches_cute_examples():
    layout = te.make_layout((8, 4, 16, 2), stride=(2, 16, 64, 1))
    t0 = te.mark_compact_shape_dynamic(layout, mode=0, divisibility=2)
    assert t0.shape == (te.DynamicInt(2), 4, 16, 2)
    assert t0.stride == (2, te.DynamicInt(4), te.DynamicInt(16), 1)
    assert te.pretty_str(t0) == "(?{div=2},4,16,2):(2,?{div=4},?{div=16},1)"

    t1 = te.mark_compact_shape_dynamic(layout, mode=1, divisibility=2)
    assert t1.shape == (8, te.DynamicInt(2), 16, 2)
    assert t1.stride == (2, 16, te.DynamicInt(32), 1)
    assert te.pretty_str(t1) == "(8,?{div=2},16,2):(2,16,?{div=32},1)"

    t2 = te.mark_compact_shape_dynamic(t1, mode=3, divisibility=2)
    assert t2.shape == (8, te.DynamicInt(2), 16, te.DynamicInt(2))
    assert t2.stride == (te.DynamicInt(2), te.DynamicInt(16), te.DynamicInt(32), 1)
    assert te.pretty_str(t2) == "(8,?{div=2},16,?{div=2}):(?{div=2},?{div=16},?{div=32},1)"


def test_mark_compact_shape_dynamic_errors():
    layout = te.make_layout((8, 4, 16, 2), stride=(2, 16, 64, 1))
    with pytest.raises(ValueError, match="not divisible"):
        te.mark_compact_shape_dynamic(layout, mode=0, divisibility=5)
    with pytest.raises(ValueError, match="range"):
        te.mark_compact_shape_dynamic(layout, mode=30, divisibility=1)
    with pytest.raises(ValueError, match="not consistent with the layout"):
        te.mark_compact_shape_dynamic(layout, mode=0, stride_order=(0, 1, 2, 3), divisibility=1)
    marked = te.mark_compact_shape_dynamic(layout, mode=1, divisibility=2)
    with pytest.raises(ValueError, match="last stride_order"):
        te.mark_compact_shape_dynamic(marked, mode=3, divisibility=2, stride_order=(0, 1, 2, 3))

    degenerate = te.make_layout((1, 4, 1), stride=(1, 1, 1))
    with pytest.raises(ValueError, match="could not be deduced"):
        te.mark_compact_shape_dynamic(degenerate, mode=1, divisibility=1)


def test_mark_compact_shape_dynamic_on_frame_layout():
    nd = te.make_nd_ext_layout(128, 64)
    marked = te.mark_compact_shape_dynamic(nd, mode=0, divisibility=16)
    assert marked.frame_args == (te.DynamicInt(16), 64)
    assert marked.shape == ((1, te.DynamicInt(16)), (1, 64))
    assert te.is_static(marked) is False


def test_mark_helpers_reject_non_layout():
    with pytest.raises(TypeError, match="Layout or tensor"):
        te.mark_layout_dynamic((8, 4))
    with pytest.raises(TypeError, match="Layout or tensor"):
        te.mark_compact_shape_dynamic((8, 4), mode=0)


def test_from_dlpack_numpy_is_gm_tensor():
    import numpy as np
    buf = np.zeros((8, 16), dtype=np.float16)
    tensor = te.from_dlpack(buf)
    assert isinstance(tensor, te.GlobalTensor)
    assert tensor._host_buffer is buf
    assert te.is_static(tensor)
    assert tensor.dtype == "half"
    assert tensor.layout.pattern is te.LayoutPattern.ND_EXT
    marked = te.mark_layout_dynamic(tensor)
    assert marked._host_buffer is buf
    assert not te.is_static(marked)


def test_from_dlpack_rejects_scalar_and_unknown():
    import numpy as np
    with pytest.raises(TypeError, match="non-scalar"):
        te.from_dlpack(np.array(np.float16(1.0)))
    with pytest.raises(TypeError, match="from_dlpack expects"):
        te.from_dlpack(object())


def test_from_dlpack_column_major_uses_dn_ext():
    import numpy as np
    buf = np.zeros((8, 16), dtype=np.float16, order="F")
    tensor = te.from_dlpack(buf)
    assert tensor.layout.pattern is te.LayoutPattern.DN_EXT


def test_from_dlpack_rank1_uses_compact_layout():
    import numpy as np
    buf = np.zeros((16, ), dtype=np.float16)
    tensor = te.from_dlpack(buf)
    assert tensor.shape == (16, )
    assert tensor.stride == (1, )


def test_from_dlpack_torch_tensor():
    torch = pytest.importorskip("torch")
    buf = torch.zeros((8, 16), dtype=torch.float16)
    tensor = te.from_dlpack(buf)
    assert isinstance(tensor, te.GlobalTensor)
    assert tensor._host_buffer is buf
    assert tensor.layout.pattern is te.LayoutPattern.ND_EXT


def test_implicit_tensor_inference_requires_global_tensor_annotation():
    import numpy as np
    from asc.codegen.specialization import PointerArgType
    from asc.experimental.te.runtime.tensor_args import TensorArgType
    from asc.experimental.te.runtime import TeJITFunction

    def k(a: te.GlobalTensor, b: asc.GlobalAddress):
        return a, b

    jf = TeJITFunction(k)
    arr = np.zeros((8, 16), dtype=np.float16)
    wrapped = te.from_dlpack(arr)
    types = jf.infer_runtime_arg_types({"a": arr, "b": arr}, {"a": te.GlobalTensor, "b": asc.GlobalAddress})
    assert isinstance(types["a"], TensorArgType)
    assert isinstance(types["b"], PointerArgType)
    assert types["a"].dynamic is False
    assert types["a"].frame_args == (8, 16)
    types_wrapped = jf.infer_runtime_arg_types({"a": wrapped, "b": wrapped},
                                               {"a": te.GlobalTensor, "b": asc.GlobalAddress})
    assert isinstance(types_wrapped["a"], TensorArgType)
    assert isinstance(types_wrapped["b"], PointerArgType)
    launched = jf.expand_launch_args({"a": wrapped, "b": wrapped}, types_wrapped)
    assert launched == (arr, arr)


def test_dynamic_implicit_tensor_expands_runtime_extents():
    import numpy as np
    from asc.experimental.te.runtime import TeJITFunction

    def k(a: te.GlobalTensor):
        return a

    jf = TeJITFunction(k)
    arr = np.zeros((8, 16), dtype=np.float16)
    marked = te.mark_layout_dynamic(te.from_dlpack(arr))
    types = jf.infer_runtime_arg_types({"a": marked}, {"a": te.GlobalTensor})
    assert types["a"].dynamic is True
    launched = jf.expand_launch_args({"a": marked}, types)
    assert launched[0] is arr
    assert launched[1:] == (8, 16)


def test_constexpr_is_language_constexpr_alias():
    assert te.Constexpr is asc.ConstExpr
    assert te.const_expr(7) == 7
    assert te.const_expr(te.Constexpr(True)) is True
    with pytest.raises(TypeError, match="compile-time value"):
        te.const_expr(te.dyn)


def test_constexpr_kernel_arg_changes_cache_key():
    import inspect

    from asc.codegen.function_visitor import CodegenOptions
    from asc.common.compat import get_annotations
    from asc.runtime.jit import CompilePrereqs, MockTensor
    from asc.experimental.te.runtime import TeCompileOptions, TeJITFunction
    from asc.language.core.dtype import half

    def k(a: te.GlobalTensor, tile: te.Constexpr):
        return a, tile

    jf = TeJITFunction(k)
    ann = get_annotations(k)
    mock = MockTensor(half)

    def factors(tile):
        bound = inspect.signature(k).bind(mock, tile).arguments
        runtime, cx = jf.split_args(bound, ann)
        types = jf.infer_runtime_arg_types(runtime, ann)
        return jf._gen_cache_factors(CompilePrereqs(types, cx, CodegenOptions(), TeCompileOptions()))

    assert factors(16) != factors(32)
    assert "16" in factors(16) and "32" in factors(32)


def test_nested_host_layout_keeps_hierarchy():
    nested = te.make_layout(((4, 2), 16))
    assert te.pretty_str(nested.shape) == "((4,2),16)"
    assert nested.stride == ((32, 16), 1)
    assert te.rank(nested.shape) == 2
    mixed = te.make_layout(((te.dyn, 2), 16))
    assert not te.is_static(mixed)
    assert te.pretty_str(mixed.shape) == "((?,2),16)"
    assert te.pretty_str(mixed.stride) == "((32,16),1)"


def test_size_pretty_str_and_capacity_with_dyn():
    layout = te.make_layout((te.dyn, 8), stride=(8, 1))
    assert te.size(layout) == te.dyn
    assert te.capacity(layout) == te.dyn
    assert te.cosize(layout) == te.dyn
    assert te.pretty_str((4, te.dyn)) == "(4,?)"
    tensor = te.make_tensor(te.make_l1_mem_ptr("l", "half"), te.make_nd_ext_layout(te.dyn, 16))
    assert "?" in te.pretty_str(tensor)
