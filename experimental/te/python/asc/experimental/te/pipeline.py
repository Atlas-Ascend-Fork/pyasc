# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Functional tile expressions for the Tensor API's mixed reduction protocol."""
from dataclasses import dataclass
from math import isfinite


def _trace():
    from .jit import _require_structured
    return _require_structured("tile_input")


def _node(name, *args, dtype="f32", **attrs):
    trace = _trace()
    result = trace._parse_type(f"tensor<128x128x{dtype}>")
    op = trace._create("te." + name, operands=list(args), types=[result], attributes=attrs)
    return _Window(trace._result(op))


@dataclass(frozen=True, eq=False)
class _Window:
    value: object
    transpose: bool = False

    def _plain(self):
        if self.transpose:
            raise ValueError("transposition is supported on the right of a contraction")
        return self.value

    def __bool__(self):
        raise TypeError("a TE tile cannot select a Python branch")

    @property
    def T(self):
        return _Window(self.value, not self.transpose)

    def __matmul__(self, rhs):
        if not isinstance(rhs, _Window):
            raise TypeError("a contraction needs two TE tiles")
        return _node("tile_contract", self._plain(), rhs.value,
                     transpose_rhs=_trace()._parse_attr(str(rhs.transpose).lower()))

    def __mul__(self, scale):
        if type(scale) not in (float, int) or not isfinite(scale) or abs(scale) > 1e6:
            raise ValueError("expected a finite constant tile scale")
        return _node("tile_scale", self._plain(), scale=_trace()._parse_attr(f"{scale:.16e} : f32"))

    def causal(self):
        return _node("tile_causal", self._plain())

    def softmax(self):
        return _node("tile_softmax", self._plain(), dtype="bf16")

    def silu(self):
        return _node("tile_silu", self._plain(), dtype="bf16")

    def divide_by_length(self):
        return _node("tile_divide_by_length", self._plain())


def tile_input(address, *, shared=False):
    """Read a BF16 window. A shared matrix is broadcast across all core groups."""
    if type(shared) is not bool:
        raise TypeError("shared must be a compile-time boolean")
    return _node("tile_input", _trace()._val(address), dtype="bf16",
                 shared=_trace()._parse_attr(str(shared).lower()))


def pipeline_store(dst, result, pages, groups, cube_lag, vector_lag):
    """Close a tiled reduction. The compiler owns storage, issue order and synchronization."""
    t = _trace()
    if not isinstance(result, _Window):
        raise TypeError("expected a TE contraction")
    t._create("te.pipeline_store", operands=[t._val(dst), result._plain()] +
              [t._val(x) for x in (pages, groups, cube_lag, vector_lag)])


def validate_launch(plan, args, blocks):
    """Check the native pass's legal-lag bitset before launching, including on cache hits."""
    import torch
    if blocks != 32 or len(args) != 8:
        raise ValueError("pipelined reductions require 32 groups and eight arguments")
    x, k, v, out, pages, groups, f, g = args
    if not all(type(i) is int for i in (pages, groups, f, g)):
        raise TypeError("expected integer sizes and lags")
    if not (0 <= f < 4 and 0 <= g < 4 and plan["legal"] & (1 << (4 * f + g))):
        raise ValueError("illegal issue lags for this pipeline")
    shared = plan["broadcast"]
    rows = groups if shared else groups * pages
    if not (2 <= pages <= 512 and 1 <= groups <= 64 and 2 <= rows < 4096):
        raise ValueError("unsupported page count or 32-bit address range")
    if (shared or plan["pair"]) and pages % 2 or plan["pair"] and rows % 2:
        raise ValueError("broadcast widths and paired rows require complete pairs")
    left = (32, rows * 128, 128)
    right = (1 if shared else 32, pages * 128, 128)
    device = torch.npu.current_device()
    for t, shape in zip((x, k, v, out), (left, right, right, left)):
        if (t.dtype != torch.bfloat16 or tuple(t.shape) != shape or not t.is_contiguous()
                or t.device.type != "npu" or t.device.index != device or t.data_ptr() % 32):
            raise ValueError(f"expected aligned contiguous BF16 NPU tensor {shape}")
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * 2) for t in (x, k, v, out))
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("pipelined reduction arguments must be disjoint")
