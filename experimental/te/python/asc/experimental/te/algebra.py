# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase F layout-algebra public API (``asc.experimental.te.composition`` / ``logical_divide`` / ...).

Additive CuTe/FlyDSL core layout algebra over structured ``te`` layouts, usable inside an
``@asc.jit`` Tensor API kernel on the structured TeTrace path. Each free function
routes onto the active structured trace and emits the matching ``te.*`` algebra op, returning a
``TeLayout`` whose ``!te.layout`` result type already carries the InferType-folded concrete
shape/stride; ``te-materialize-layout`` later lowers the algebra op to a materialized,
re-tagged (NZ/ZN/L0C) layout so the fractal pattern reaches C++ as ``make_frame_layout<...>``.

Operands may be a host :class:`~asc.experimental.te.layout.Layout` descriptor (auto-emitted to a
``te.make_layout``) or an already-emitted ``TeLayout``. These are an additive alternative for
expressing the fractal layouts; they do NOT replace the existing ``make_nz`` / ``make_zn`` /
``make_l0c`` builders.

Scope (Phase F): core algebra only -- NO TiledCopy/TiledMma (thread-value partitioning).
``logical_product`` is the unzipped CuTe / FlyDSL product and is a host fold
only; ``blocked_product`` remains the zip of that product and still emits.
``filter`` and ``right_inverse`` are also host folds (no dialect op).
"""
from __future__ import annotations

from ._dispatch import emit, has_backend


def _host_or_emit(name: str, host_fn, *args, **kwargs):
    if has_backend():
        return emit(name, *args, **kwargs)
    return host_fn(*args, **kwargs)


def composition(outer, inner):
    """``outer ∘ inner`` functional composition of two layouts (``te.composition``)."""
    from ._algebra_host import composition as host_composition
    return _host_or_emit("composition", host_composition, outer, inner)


def logical_divide(layout, divisor):
    """Tile each top mode of ``layout`` by the ``divisor`` layout's modes (``te.logical_divide``)."""
    from ._algebra_host import logical_divide as host_logical_divide
    return _host_or_emit("logical_divide", host_logical_divide, layout, divisor)


def logical_product(block, grid):
    """Layout product of ``block`` over ``grid`` (CuTe / FlyDSL ``logical_product``).

    This is the unzipped product: ``blocked_product(block, grid)`` is
    ``zip(logical_product(block, grid))``. There is no ``te.logical_product``
    dialect op yet, so this is a host fold. Host ``Layout`` values and JIT
    layouts with static tuple ``shape`` / ``stride`` are accepted.
    """
    from .layout import Layout, is_layout
    from ._algebra_host import logical_product as host_logical_product

    def _as_host(layout):
        if isinstance(layout, Layout):
            return layout
        if is_layout(layout) and isinstance(getattr(layout, "shape", None), (tuple, list)) \
                and isinstance(getattr(layout, "stride", None), (tuple, list)):
            return Layout(tuple(layout.shape), tuple(layout.stride), pattern=getattr(layout, "pattern", None),
                          trait=getattr(layout, "trait", None))
        raise TypeError("te.logical_product is a host fold (no te.logical_product op); "
                        f"got {type(layout).__name__}")

    return host_logical_product(_as_host(block), _as_host(grid))


def coalesce(layout):
    """Inner-first coalesce of ``layout`` (``te.coalesce``)."""
    from ._algebra_host import coalesce as host_coalesce
    return _host_or_emit("coalesce", host_coalesce, layout)


def complement(layout, codomain=None):
    """Complement of ``layout`` within an optional ``codomain`` (``te.complement``)."""
    from ._algebra_host import complement as host_complement
    if has_backend():
        return emit("complement", layout, codomain=codomain)
    return host_complement(layout, codomain)


def blocked_product(block, grid):
    """Blocked (tile-contiguous) product of ``block`` over ``grid`` (``te.blocked_product``)."""
    from ._algebra_host import blocked_product as host_blocked_product
    return _host_or_emit("blocked_product", host_blocked_product, block, grid)


def _as_host_layout(layout, name: str):
    from .layout import Layout, is_layout

    if isinstance(layout, Layout):
        return layout
    if is_layout(layout) and isinstance(getattr(layout, "shape", None), (tuple, list)) \
            and isinstance(getattr(layout, "stride", None), (tuple, list)):
        return Layout(tuple(layout.shape), tuple(layout.stride), pattern=getattr(layout, "pattern", None),
                      trait=getattr(layout, "trait", None))
    raise TypeError(f"te.{name} is a host fold (no te.{name} op); got {type(layout).__name__}")


def filter(layout):
    """Drop shape-1 and stride-0 modes (CuTe ``filter``). Host fold only."""
    from ._algebra_host import filter_layout as host_filter

    return host_filter(_as_host_layout(layout, "filter"))


def right_inverse(layout):
    """Right inverse of a layout (CuTe / FlyDSL ``right_inverse``). Host fold only."""
    from ._algebra_host import right_inverse as host_right_inverse

    return host_right_inverse(_as_host_layout(layout, "right_inverse"))


__all__ = [
    "blocked_product",
    "coalesce",
    "complement",
    "composition",
    "filter",
    "logical_divide",
    "logical_product",
    "right_inverse",
]
