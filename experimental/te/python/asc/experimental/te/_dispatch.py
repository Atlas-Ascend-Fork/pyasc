# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single compiler seam for the Tensor API Python contract.

Descriptors validate and normalize on the host. Only the active backend emits.
Host-side static folds never call this module. Dynamic actions and JIT-only
queries call :func:`emit` and fail loudly when no backend is installed.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional, Protocol

from .errors import TraceError, UnsupportedFeatureError


class Backend(Protocol):
    """Operation sink supplied by a tracing or compiler integration."""

    def emit(self, operation: str, /, *args: Any, **kwargs: Any) -> Any:
        """Emit one normalized Tensor API operation."""


_ACTIVE_BACKEND: ContextVar[Optional[Backend]] = ContextVar("asc_te_backend", default=None)


def get_backend() -> Optional[Backend]:
    """Return the backend active in the current context, if any."""
    return _ACTIVE_BACKEND.get()


def has_backend() -> bool:
    """Return whether the current context has a Tensor API backend."""
    return get_backend() is not None


def set_backend(backend: Optional[Backend]) -> None:
    """Install or clear the process-context backend (used by ``@asc.jit``)."""
    if backend is not None and not callable(getattr(backend, "emit", None)):
        raise TypeError("backend must provide emit(operation, *args, **kwargs)")
    _ACTIVE_BACKEND.set(backend)


@contextmanager
def use_backend(backend: Backend) -> Iterator[Backend]:
    """Install ``backend`` for the lexical extent of a trace or unit test."""
    if backend is None or not callable(getattr(backend, "emit", None)):
        raise TypeError("backend must provide emit(operation, *args, **kwargs)")
    token = _ACTIVE_BACKEND.set(backend)
    try:
        yield backend
    finally:
        _ACTIVE_BACKEND.reset(token)


def emit(operation: str, /, *args: Any, **kwargs: Any) -> Any:
    """Send a normalized operation to the active backend.

    Static descriptor APIs never need this function. Dynamic queries and actions
    call it explicitly and fail loudly when no compiler integration is installed;
    the contract never pretends that a trace-only operation succeeded.
    """
    backend = get_backend()
    if backend is None:
        raise UnsupportedFeatureError(
            f"asc.experimental.te.{operation} requires an installed Tensor API tracing backend; "
            "host-side descriptors and static folds are available, but compiler "
            "lowering is not active")
    try:
        return backend.emit(operation, *args, **kwargs)
    except (TypeError, ValueError, UnsupportedFeatureError, TraceError):
        raise
    except Exception as exc:
        raise TraceError(f"failed to emit asc.experimental.te.{operation}: {exc}") from exc


__all__ = [
    "Backend",
    "emit",
    "get_backend",
    "has_backend",
    "set_backend",
    "use_backend",
]
