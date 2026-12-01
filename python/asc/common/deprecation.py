# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Python-side counterpart of asc-devkit ``ASC_DEPRECATED`` / ``[[deprecated]]``.

Use :func:`deprecated` on a Python wrapper so callers see the same version,
removal date, and replacement that the upstream header records. Catalogs such
as the TE tensor API deprecation table supply those fields.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

F = TypeVar("F", bound=Callable)


class AscCApiDeprecationWarning(DeprecationWarning):
    """A deprecated Ascend C C API symbol is used from Python."""


@dataclass(frozen=True)
class DeprecationInfo:
    """Structured deprecation metadata aligned with ``ASC_DEPRECATED``."""

    name: str
    version: Optional[str] = None
    removal_date: Optional[str] = None
    replacement: Optional[str] = None
    message: Optional[str] = None

    def warning_text(self) -> str:
        if self.message:
            return self.message
        head = f"{self.name} is deprecated"
        if self.version:
            head = f"{self.name} is deprecated since {self.version}"
        extras = []
        if self.removal_date:
            extras.append(f"will be removed after {self.removal_date}")
        if self.replacement:
            extras.append(f"use {self.replacement} instead")
        if extras:
            return f"{head}; {'; '.join(extras)}."
        return f"{head}."


def format_deprecation_message(
    name: str,
    *,
    version: Optional[str] = None,
    removal_date: Optional[str] = None,
    replacement: Optional[str] = None,
    message: Optional[str] = None,
) -> str:
    """Build the warning text used by :func:`warn_deprecated`."""
    return DeprecationInfo(name, version, removal_date, replacement, message).warning_text()


def warn_deprecated(
    info: DeprecationInfo,
    *,
    stacklevel: int = 2,
    category: type[Warning] = AscCApiDeprecationWarning,
) -> None:
    """Emit a deprecation warning that is visible even from imported modules."""
    with warnings.catch_warnings():
        warnings.simplefilter("always", category)
        warnings.warn(info.warning_text(), category, stacklevel=stacklevel + 1)


def deprecated(
    *,
    version: Optional[str] = None,
    removal_date: Optional[str] = None,
    replacement: Optional[str] = None,
    message: Optional[str] = None,
    name: Optional[str] = None,
) -> Callable[[F], F]:
    """Mark a Python callable with the same fields as ``ASC_DEPRECATED``.

    Example::

        @deprecated(version="9.2.0", removal_date="2028/09/03", replacement="asc_add and asc_sync")
        def asc_add_sync(...):
            ...
    """

    def decorator(fn: F) -> F:
        info = DeprecationInfo(name or getattr(fn, "__name__", "API"), version, removal_date, replacement, message)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            warn_deprecated(info, stacklevel=2)
            return fn(*args, **kwargs)

        wrapper.__deprecated__ = True  # type: ignore[attr-defined]
        wrapper.__deprecated_info__ = info  # type: ignore[attr-defined]
        note = info.warning_text()
        doc = fn.__doc__ or ""
        wrapper.__doc__ = f".. deprecated::\n    {note}\n\n{doc}" if doc else f".. deprecated::\n    {note}"
        return wrapper  # type: ignore[return-value]

    return decorator
