# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Trace-local target profiles and Tensor API capability queries."""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal, Optional, Union

from ._arch import npu_arch_id
from ._route_data import COPY_ROUTES, MMAD_ROUTES
from .errors import UnsupportedFeatureError

# Route-table cpp_class tags. Types such as CopyAtom / MmadParams stay
# name-set only: they are not rows.
_COPY_BY_CLASS = {row["cpp_class"]: row for row in COPY_ROUTES}
_MMAD_BY_CLASS: dict[str, tuple[dict[str, Any], ...]] = {}
for _row in MMAD_ROUTES:
    _MMAD_BY_CLASS[_row["cpp_class"]] = _MMAD_BY_CLASS.get(_row["cpp_class"], ()) + (_row, )

# Canonical names only. Callers may prefix with te. / asc.experimental.te. / deferred.
_DEFERRED_APIS = frozenset({
    "CopyMode",
    "Img2ColParams",
    "make_ssbuf_mem_ptr",
    "make_nchw_layout",
    "make_nhwc_layout",
    "make_nc1hwc0_layout",
    "make_ncdhw_layout",
    "make_ndc1hwc0_layout",
})

_PUBLIC_MODULE_NAMES = (
    "advanced",
    "algebra",
    "algorithm",
    "atom",
    "capability",
    "core",
    "errors",
    "deferred",
    "layout",
    "memory",
    "tensor",
    "typing",
)


@dataclass(frozen=True, init=False)
class TargetProfile:
    """Immutable target metadata used for specialization and route gates."""

    __slots__ = (
        "soc",
        "cann_version",
        "devkit_revision",
        "execution_domain",
        "compile_mode",
        "test_level",
    )

    soc: str
    cann_version: Optional[str]
    devkit_revision: Optional[str]
    execution_domain: Literal["tensor"]
    compile_mode: Literal["aicore"]
    test_level: Optional[str]

    def __init__(
        self,
        soc: str,
        *,
        cann_version: Optional[str] = None,
        devkit_revision: Optional[str] = None,
        execution_domain: Literal["tensor"] = "tensor",
        compile_mode: Literal["aicore"] = "aicore",
        test_level: Optional[str] = None,
    ) -> None:
        object.__setattr__(self, "soc", soc)
        object.__setattr__(self, "cann_version", cann_version)
        object.__setattr__(self, "devkit_revision", devkit_revision)
        object.__setattr__(self, "execution_domain", execution_domain)
        object.__setattr__(self, "compile_mode", compile_mode)
        object.__setattr__(self, "test_level", test_level)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.soc, str) or not self.soc:
            raise ValueError("TargetProfile.soc must be a non-empty string")
        for field_name in ("cann_version", "devkit_revision", "test_level"):
            field_value = getattr(self, field_name)
            if field_value is not None and not isinstance(field_value, str):
                raise TypeError(f"TargetProfile.{field_name} must be a string or None")
        if self.execution_domain != "tensor":
            raise ValueError("the Tensor API execution_domain must be 'tensor'")
        if self.compile_mode != "aicore":
            raise ValueError("the Tensor API compile_mode must be 'aicore'")


_DEFAULT_PROFILE = TargetProfile("generic")
_ACTIVE_PROFILE = ContextVar("asc_te_target_profile", default=_DEFAULT_PROFILE)


@functools.lru_cache(maxsize=1)
def _public_api_names() -> frozenset[str]:
    import asc.experimental.te as package

    names: set[str] = set()
    for symbol in package.__all__:
        names.update((symbol, f"te.{symbol}", f"asc.experimental.te.{symbol}"))
    for module_name in _PUBLIC_MODULE_NAMES:
        module = getattr(package, module_name)
        for symbol in getattr(module, "__all__", ()):
            names.update((f"te.{module_name}.{symbol}", f"asc.experimental.te.{module_name}.{symbol}"))
    return frozenset(names)


def get_target_profile() -> TargetProfile:
    """Return the profile active in the current context."""
    return _ACTIVE_PROFILE.get()


@contextmanager
def use_target_profile(profile: TargetProfile) -> Iterator[TargetProfile]:
    """Install ``profile`` for the lexical extent of a query or trace."""
    if not isinstance(profile, TargetProfile):
        raise TypeError("profile must be a TargetProfile")
    token = _ACTIVE_PROFILE.set(profile)
    try:
        yield profile
    finally:
        _ACTIVE_PROFILE.reset(token)


def _canonical_api_name(name: str) -> str:
    if name.startswith("asc.experimental.te."):
        name = name[len("asc.experimental.te."):]
    elif name.startswith("te."):
        name = name[len("te."):]
    if name.startswith("deferred."):
        name = name[len("deferred."):]
    return name


def _api_name(api: Union[str, Callable[..., Any], property]) -> str:
    if isinstance(api, str):
        return api
    qual = getattr(api, "__qualname__", None) or getattr(api, "__name__", None)
    if qual is None:
        raise TypeError("api must be a public Tensor API name or object")
    module = getattr(api, "__module__", "") or ""
    if module.startswith("asc.experimental.te"):
        suffix = module.split("asc.experimental.te.", 1)[-1] if module != "asc.experimental.te" else ""
        if suffix:
            return f"asc.experimental.te.{suffix}.{qual}"
        return f"asc.experimental.te.{qual}"
    return str(qual)


def _leaf_name(canonical: str) -> str:
    return canonical.rsplit(".", 1)[-1]


def _row_available(row: dict[str, Any], arch_id: str) -> bool:
    """Whether a route row exists on ``arch_id``, matching ``routeAvailableOnTarget``.

    Empty ``targets`` means the row is available on every known SOC. ``dtype_targets``
    is not an existence gate: the compiler skips dtype validation when the target
    is absent from that list and still accepts the route. An empty ``arch_id`` is
    the ``te-to-emitasc`` unknown-target case and is handled by the caller.
    """
    targets = row.get("targets") or ()
    return (not targets) or (arch_id in targets)


def _route_rows_for(leaf: str) -> Optional[tuple[dict[str, Any], ...]]:
    if leaf == "copy":
        return COPY_ROUTES
    if leaf == "mmad":
        return MMAD_ROUTES
    if leaf == "load_data":
        return tuple(row for row in COPY_ROUTES if row["trait_kind"] == "LoadData")
    if leaf == "fixpipe":
        return tuple(row for row in COPY_ROUTES if row["trait_kind"] == "Fixpipe")
    if leaf == "data_copy_gm2l1":
        row = _COPY_BY_CLASS.get("CopyGM2L1")
        return (row, ) if row else ()
    if leaf == "data_copy_from_l1":
        return tuple(_COPY_BY_CLASS[name] for name in ("CopyL12BT", "CopyL12FB") if name in _COPY_BY_CLASS)
    if leaf in _COPY_BY_CLASS:
        return (_COPY_BY_CLASS[leaf], )
    if leaf in _MMAD_BY_CLASS:
        return _MMAD_BY_CLASS[leaf]
    return None


def is_supported(api: Union[str, Callable[..., Any], property]) -> bool:
    """Return whether ``api`` is supported under the active ``TargetProfile``.

    Public, non-deferred names pass a name-set check. Route-gated names
    (``copy``, ``mmad``, ``load_data``, ``fixpipe``, ``data_copy_gm2l1``,
    ``data_copy_from_l1``, and route-table ``Copy*`` / ``Mmad*`` tags) consult
    ``_route_data.targets`` when ``soc`` maps to an ``__NPU_ARCH__`` id
    (``dav-3510`` → ``3510``), matching ``te-to-emitasc``. Unknown soc is
    name-set only, like an empty target.
    """
    name = _api_name(api)
    canonical = _canonical_api_name(name)
    leaf = _leaf_name(canonical)
    if canonical in _DEFERRED_APIS or leaf in _DEFERRED_APIS:
        return False
    names = _public_api_names()
    if name not in names and canonical not in names:
        return False
    rows = _route_rows_for(leaf)
    if rows is None:
        return True
    arch_id = npu_arch_id(get_target_profile().soc)
    if not arch_id:
        return True
    return any(_row_available(row, arch_id) for row in rows)


def require_supported(api: Union[str, Callable[..., Any], property]) -> None:
    """Raise :class:`UnsupportedFeatureError` when ``api`` is not supported."""
    if not is_supported(api):
        raise UnsupportedFeatureError(f"{_api_name(api)} is not supported by the current Tensor API contract")


__all__ = [
    "TargetProfile",
    "get_target_profile",
    "is_supported",
    "require_supported",
    "use_target_profile",
]
