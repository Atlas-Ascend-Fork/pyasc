# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Trace tensor expressions. Scheduling decisions are deliberately absent here."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Tuple


@dataclass(frozen=True)
class Expr:
    kind: str
    args: Tuple[Expr, ...] = ()
    value: float = 1.0

    def __matmul__(self, right):
        return Expr("dot", (self, right))

    def __mul__(self, scale):
        if type(scale) not in (float, int) or not isfinite(scale) or abs(scale) > 1e6:
            raise ValueError("expected a bounded constant score scale")
        return Expr("scale", (self, ), float(scale))

    def __bool__(self):
        raise TypeError("a tensor cannot be used for Python control flow")

    @property
    def T(self):
        return Expr("transpose", (self, ))

    def broadcast(self):
        """Use a single matrix for all 32 core groups."""
        return Expr("broadcast", (self, ))

    def causal(self):
        """Exclude strictly future keys from the following reduction."""
        return Expr("causal", (self, ))

    def silu(self):
        return Expr("silu", (self, ))

    def softmax(self):
        return Expr("softmax", (self, ))

    def divide_by_length(self):
        return Expr("divide_by_length", (self, ))


def trace(fn: Callable) -> Expr:
    value = fn(Expr("arg0"), Expr("arg1"), Expr("arg2"))
    if not isinstance(value, Expr):
        raise TypeError("expected a tensor expression")
    return value


@dataclass(frozen=True)
class Reduction:
    scale: float
    causal: bool
    normalized: bool
    broadcast: bool
    divide_by_length: bool


def fuse(root: Expr) -> Reduction:
    """Recognize a tiled contraction, pointwise or online weights, and a second contraction."""
    divide = root.kind == "divide_by_length"
    result = root.args[0] if divide else root
    if result.kind != "dot":
        raise ValueError("expected a value product")
    weight, value = result.args
    if not isinstance(weight, Expr) or weight.kind not in ("silu", "softmax"):
        raise ValueError("expected SiLU or last-axis softmax")
    score, = weight.args
    causal = score.kind == "causal"
    if causal:
        score, = score.args
    scale = 1.0
    if score.kind == "scale":
        scale = score.value
        score, = score.args
    broadcast = value == Expr("arg2").broadcast()
    key = Expr("arg1")
    if score != Expr("arg0") @ (key.broadcast() if broadcast else key).T:
        raise ValueError("expected row by key-transpose product with matching batch dimensions")
    if broadcast == causal or (not broadcast and value != Expr("arg2")):
        raise ValueError("expected causal batched keys or broadcast weights")
    if weight.kind == "softmax" and (divide or broadcast):
        raise ValueError("online softmax supports causal attention only")
    return Reduction(scale, causal, weight.kind == "softmax", broadcast, divide)
