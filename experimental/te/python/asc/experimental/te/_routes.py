# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side view of the te copy route table.

The rows come from ``_route_data``, generated from
``experimental/te/include/te/Dialect/Te/IR/TeRoutes.td`` — the same source the C++ verifiers
and ``te-to-emitasc`` read. This module only reshapes them into the lookups the
Python contract needs; it must not add or relax a route, because then the host
would accept programs the compiler rejects (or worse, the other way round).

Importing this module must not import MLIR: ``import asc.experimental.te`` is host-only.
"""

from __future__ import annotations

from typing import Any, Optional

from ._arch import arch_to_cpp
from ._route_data import COPY_ROUTES, MMAD_ROUTES
from .errors import AmbiguousRoutingError, UnsupportedFeatureError

# The Python contract names a route by its copy tag ("CopyGM2L1"), which is the
# spelling of the te.CopyGM2L1 arch class.
_TAG_TO_ROUTE = {route["cpp_class"]: route for route in COPY_ROUTES}

# (destination engine, source engine) -> the copy tags that move between them.
_ENGINE_ROUTES: dict[tuple[str, str], tuple[str, ...]] = {}
for _route in COPY_ROUTES:
    _key = (_route["dst_engine"], _route["src_engine"])
    _ENGINE_ROUTES[_key] = _ENGINE_ROUTES.get(_key, ()) + (_route["cpp_class"], )

# Copy tag -> the (destination pattern, source pattern) pairs it admits.
_LAYOUT_ROUTES = {route["cpp_class"]: frozenset(route["layouts"]) for route in COPY_ROUTES}

# Copy tag -> the copy trait kind its atom must carry.
_TRAIT_KINDS = {route["cpp_class"]: route["trait_kind"] for route in COPY_ROUTES}


def trait_kind_for_arch(arch: str) -> Optional[str]:
    """The copy trait kind an arch requires, or None for an unknown arch."""
    route = _TAG_TO_ROUTE.get(arch_to_cpp(arch))
    return route["trait_kind"] if route else None


def _enum_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    raw = getattr(value, "value", value)
    if isinstance(raw, int):
        return None
    return str(raw)


def _engine(tensor: Any) -> str:
    value = getattr(tensor, "engine_name", None)
    if value:
        return str(value)
    engine = getattr(tensor, "engine", None)
    if engine is None:
        return ""
    name = getattr(engine, "value", None)
    if name:
        return str(name)
    inner = getattr(engine, "engine", None)
    if inner is not None:
        return str(getattr(inner, "value", inner) or "")
    return _enum_value(engine) or ""


def _pattern(tensor: Any) -> Optional[str]:
    layout = getattr(tensor, "layout", None)
    pattern = getattr(layout, "pattern", None)
    return _enum_value(pattern)


def _named_pattern(tensor: Any) -> Optional[str]:
    """The tensor's pattern for *inference*, naming a traced tensor's index.

    Validation deliberately treats a traced tensor as pattern-unknown: a JIT
    handle's layout is the metadata in its ``!te.tensor`` type, which is the
    emitter's own model of the layout and not always the pattern the emitted
    C++ routes on, so ``check_copy_route`` skips the matrix and leaves legality
    to the compiler. Inference cannot skip it - it has to pick a route - so it
    reads that index and names it, which is enough to break the L0A / L0B
    ties that the engine pair alone leaves open.
    """
    layout = getattr(tensor, "layout", None)
    pattern = getattr(layout, "pattern", None)
    if isinstance(pattern, int) and not isinstance(pattern, bool):
        from ._te_values import layout_pattern_name

        return layout_pattern_name(pattern)
    return _enum_value(pattern)


def _copy_tag(atom: Any) -> str:
    if atom is None:
        return ""
    arch = getattr(atom, "arch", None)
    if isinstance(arch, str) and arch:
        return arch_to_cpp(arch)
    name = type(atom).__name__
    return name if name.startswith("Copy") else str(arch or name)


def is_copy_route_supported(operation: str, dst: Any, src: Any) -> bool:
    """Return whether static address-space and known pattern metadata admit a route."""
    allowed = _LAYOUT_ROUTES.get(operation)
    if allowed is None:
        return False
    pair = (_pattern(dst), _pattern(src))
    return None not in pair and pair in allowed


def infer_copy_operation(dst: Any, src: Any) -> str:
    """Infer the unique copy tag name from contract-visible tensor metadata."""
    dst_engine, src_engine = _engine(dst), _engine(src)
    dst_pattern, src_pattern = _named_pattern(dst), _named_pattern(src)
    candidates = tuple(
        op for op in _ENGINE_ROUTES.get((dst_engine, src_engine), ())
        if dst_pattern is not None and src_pattern is not None and (dst_pattern,
                                                                    src_pattern) in _LAYOUT_ROUTES.get(op, ()))
    if not candidates:
        raise UnsupportedFeatureError(
            "no Tensor API copy route for "
            f"{dst_engine or '?'}:{dst_pattern or '?'} <- {src_engine or '?'}:{src_pattern or '?'}")
    if len(candidates) != 1:
        raise AmbiguousRoutingError(f"copy route is ambiguous: {', '.join(candidates)}")
    return candidates[0]


def check_copy_route(atom: Any, dst: Any, src: Any) -> str:
    """Validate an explicit atom against host-visible tensor metadata.

    Returns the resolved copy tag. Incomplete JIT handles (no host pattern) skip
    the pattern matrix so the compiler remains the authority on the emit path.
    """
    tag = _copy_tag(atom)
    dst_engine, src_engine = _engine(dst), _engine(src)
    dst_pattern, src_pattern = _pattern(dst), _pattern(src)
    if dst_engine and src_engine:
        allowed = _ENGINE_ROUTES.get((dst_engine, src_engine))
        if allowed is None:
            raise UnsupportedFeatureError(f"no Tensor API copy route for {dst_engine} <- {src_engine}")
        if tag not in allowed:
            raise UnsupportedFeatureError(f"{tag} is not a Tensor API copy route for {dst_engine} <- {src_engine}")
    if tag in _LAYOUT_ROUTES and dst_pattern is not None and src_pattern is not None:
        if (dst_pattern, src_pattern) not in _LAYOUT_ROUTES[tag]:
            raise UnsupportedFeatureError(f"{tag} does not admit layout {dst_pattern} <- {src_pattern}")
    return tag


def check_mmad_route(atom: Any, c: Any, a: Any, b: Any, *, bias: Any = None) -> str:
    """Validate mmad operands against the host-visible route table."""
    c_engine, a_engine, b_engine = _engine(c), _engine(a), _engine(b)
    c_pattern, a_pattern, b_pattern = _pattern(c), _pattern(a), _pattern(b)
    tag = getattr(atom, "arch", None) or "MmadOperation"
    tag = arch_to_cpp(tag) if isinstance(tag, str) else "MmadOperation"
    for route in MMAD_ROUTES:
        if route["c_engine"] != c_engine or route["a_engine"] != a_engine or route["b_engine"] != b_engine:
            continue
        if c_pattern and a_pattern and b_pattern:
            if c_pattern not in route["c_patterns"]:
                continue
            if a_pattern not in route["a_patterns"]:
                continue
            if b_pattern not in route["b_patterns"]:
                continue
        return route["cpp_class"]
    raise UnsupportedFeatureError(f"no mmad route for {c_engine or '?'}, {a_engine or '?'}, {b_engine or '?'}")


__all__ = [
    "check_copy_route",
    "check_mmad_route",
    "infer_copy_operation",
    "is_copy_route_supported",
    "trait_kind_for_arch",
]
