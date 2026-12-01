# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Specialization metadata and runtime operands for implicit tensor arguments."""

from asc.codegen.specialization import BaseArgType
from asc.language.core.dtype import DataType

from ..core import DynamicInt, is_static
from ..dtype import as_dtype
from ..layout import Layout, make_frame_layout
from ..tensor import from_dlpack, host_tensor_buffer, inspect_host_tensor


def _map_tree(node, fn):
    if isinstance(node, (list, tuple)):
        return tuple(_map_tree(child, fn) for child in node)
    return fn(node)


def _layout_spec(node):
    return _map_tree(node, lambda leaf: None if isinstance(leaf, DynamicInt) else leaf)


def _layout_signature(node):
    return _map_tree(node, lambda leaf: ("dynamic", leaf.divisibility) if isinstance(leaf, DynamicInt) else leaf)


def _address_span(shape, stride):
    if isinstance(shape, (list, tuple)):
        if not isinstance(stride, (list, tuple)) or len(shape) != len(stride):
            raise ValueError("layout shape and stride must have the same structure")
        spans = [_address_span(dim, step) for dim, step in zip(shape, stride)]
        return sum(lo for lo, _ in spans), sum(hi for _, hi in spans)
    if not isinstance(shape, int) or isinstance(shape, bool) or shape <= 0:
        raise ValueError(f"native tensor layout extents must be positive integers, got {shape!r}")
    if not isinstance(stride, int) or isinstance(stride, bool):
        raise ValueError(f"tensor stride must be an integer, got {stride!r}")
    distance = (shape - 1) * stride
    return min(0, distance), max(0, distance)


def _bind_host_tree(template, actual, name):
    if is_static(template):
        return template
    if isinstance(template, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(template) != len(actual):
            raise ValueError(f"{name} structure does not match the host tensor; "
                             "mark a concrete layout dynamic to retain hierarchical metadata")
        return tuple(
            _bind_host_tree(item, value, f"{name}[{i}]") for i, (item, value) in enumerate(zip(template, actual)))
    if not isinstance(actual, int) or isinstance(actual, bool):
        raise ValueError(f"{name} requires a concrete integer, got {actual!r}")
    return actual


def _collect_runtime_values(template, actual, name):
    if isinstance(template, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(template) != len(actual):
            raise ValueError(f"{name} structure does not match its concrete layout")
        return tuple(value for i, (item, bound) in enumerate(zip(template, actual))
                     for value in _collect_runtime_values(item, bound, f"{name}[{i}]"))
    if not isinstance(actual, int) or isinstance(actual, bool):
        raise ValueError(f"{name} requires a concrete integer, got {actual!r}")
    if not -(1 << 31) <= actual < (1 << 31):
        raise ValueError(f"{name} must fit the signed i32 layout ABI, got {actual}")
    if isinstance(template, DynamicInt):
        if actual % template.divisibility:
            raise ValueError(f"{name} value {actual} violates divisibility {template.divisibility}")
        return (actual, )
    if actual != template:
        raise ValueError(f"{name} value {actual} does not match static extent {template}")
    return ()


class TensorArgType(BaseArgType):
    """An immutable-in-use layout description plus this launch's scalar values.

    Only the description participates in specialization. Dynamic values are
    packed in the same order as the trace ABI: frame dimensions, or all shape
    leaves followed by all stride leaves. Traits and static stride leaves are
    part of the key even when some dimensions are dynamic.
    """

    def __init__(self, dtype, layout, concrete):
        self.dtype = dtype
        self.shape = _layout_spec(layout.shape)
        self.stride = _layout_spec(layout.stride)
        self.dynamic = not is_static(layout)
        self.pattern = layout.pattern
        self.frame_args = None if layout.frame_args is None else _layout_spec(layout.frame_args)
        self.trait = layout.trait
        if layout.frame_args is not None:
            self.runtime_values = _collect_runtime_values(layout.frame_args, concrete.frame_args, "frame shape")
        else:
            self.runtime_values = (_collect_runtime_values(layout.shape, concrete.shape, "shape") +
                                   _collect_runtime_values(layout.stride, concrete.stride, "stride"))
        trait_key = None if self.trait is None else (str(self.trait.dtype), self.trait.c0_element)
        pattern_key = None if self.pattern is None else self.pattern.name
        self.cache_key = repr(("te.tensor.v2", str(dtype), pattern_key, trait_key, _layout_signature(layout.shape),
                               _layout_signature(layout.stride),
                               None if layout.frame_args is None else _layout_signature(layout.frame_args)))

    def to_ir(self):
        from asc._C import ir
        return ir.get_unranked_memref_type(self.dtype.to_ir(), ir.AddressSpace.gm)


def tensor_arg_type(value):
    tensor = value if getattr(value, "_host_buffer", None) is not None else from_dlpack(value)
    layout = tensor.layout
    _, shape, stride, dtype = inspect_host_tensor(host_tensor_buffer(tensor))
    view_dtype = as_dtype(tensor.dtype)
    if view_dtype.width_bits != as_dtype(dtype).width_bits:
        raise ValueError("tensor dtype and host storage must have the same element width")
    concrete = getattr(tensor, "_host_layout", None)
    if concrete is None:
        if layout.frame_args is not None:
            frame = _bind_host_tree(layout.frame_args, shape, "frame shape")
            concrete = make_frame_layout(layout.pattern, *frame, trait=layout.trait)
        else:
            concrete = Layout(_bind_host_tree(layout.shape, shape, "shape"),
                              _bind_host_tree(layout.stride, stride, "stride"), pattern=layout.pattern,
                              trait=layout.trait)
    host_low, host_high = _address_span(shape, stride)
    view_low, view_high = _address_span(concrete.shape, concrete.stride)
    if view_low < host_low or view_high > host_high:
        raise ValueError("tensor layout addresses outside the host view's storage span")
    return TensorArgType(DataType(str(view_dtype)), layout, concrete)
