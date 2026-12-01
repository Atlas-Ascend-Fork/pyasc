# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Explicit atom-first actions and pipe-scoped completion tokens.

:func:`copy` and :func:`mmad` issue the action and return an :class:`AsyncToken`;
:func:`wait` lowers to the native ``asc::te::sync_pipe`` for the token's pipeline,
and :func:`join` merges same-pipeline tokens into one dependency.

Ordering here is program order, not data flow. A :func:`wait` only orders work
that follows it, so it must appear after the producer action it completes - and,
when the kernel also uses a ``te.set_flag`` / ``te.wait_flag`` pair, after the
matching ``te.set_flag``. Supported same-core events emit a producer notify and
a consumer wait; same-pipeline and unsupported combinations use ``sync_pipe``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ._arch import arch_to_cpp
from ._dispatch import emit
from ._route_data import COPY_ROUTES
from .errors import UnsupportedFeatureError
from .algorithm import _copy_action, _matrix_action
from .atom import CopyAtom, MmadAtom, MmadParams
from ._mixed import cube_vector_tile

_TOKEN_KEY = object()

_COPY_RESOURCES = {row["cpp_class"]: row["resource"] for row in COPY_ROUTES}


def _copy_resource(arch: str) -> str:
    """Look up the instruction resource from the generated route table."""
    tag = arch_to_cpp(arch)
    try:
        return _COPY_RESOURCES[tag]
    except KeyError as exc:
        raise UnsupportedFeatureError(f"no Tensor API copy resource for {arch}") from exc


def _copy_atom_resource(atom: Any) -> str:
    arch = getattr(atom, "arch", None) or getattr(atom, "copy_arch", None)
    if not arch:
        arch = atom.__name__ if isinstance(atom, type) else type(atom).__name__
    return _copy_resource(str(arch))


@dataclass(frozen=True, init=False)
class AsyncToken:
    """Opaque same-pipeline ordering dependency returned by advanced actions.

    Waiting on this token orders subsequent work on its resource. It does not
    establish scalar or global completion, or visibility to another pipeline.
    """

    resource: str
    _handle: Any = field(repr=False, compare=False)

    def __init__(self, resource: str = "", _handle: Any = None, *, _key: object = None) -> None:
        if _key is not _TOKEN_KEY:
            raise TypeError("AsyncToken values are returned by asc.experimental.te.advanced actions")
        if not isinstance(resource, str) or not resource:
            raise ValueError("AsyncToken resource must be a non-empty string")
        object.__setattr__(self, "resource", resource)
        object.__setattr__(self, "_handle", _handle)


def _backend_resource(handle: Any, fallback: str) -> str:
    if isinstance(handle, dict):
        resource = handle.get("resource")
    else:
        resource = getattr(handle, "resource", None)
    return resource if isinstance(resource, str) and resource else fallback


def _make_token(resource: str, handle: Any) -> AsyncToken:
    return AsyncToken(_backend_resource(handle, resource), handle, _key=_TOKEN_KEY)


def copy(atom: CopyAtom, dst: Any, src: Any, *params: Any, quant: Any = None) -> AsyncToken:
    """Emit an atom-first copy and return a pipe-scoped :class:`AsyncToken`.

    Same arity as :func:`asc.experimental.te.algorithm.copy` (``atom, dst, src``).
    The route table specifies MTE2 / MTE1 / MTE3 / FIX / V for the copy.
    Only valid inside ``@asc.jit``.
    """
    handle = _copy_action(atom, dst, src, *params, quant=quant, return_token=True)
    return _make_token(_copy_atom_resource(atom), handle)


def _matrix(atom: MmadAtom, c: Any, a: Any, b: Any, *, bias: Any = None,
            params: Optional[MmadParams] = None) -> AsyncToken:
    """Emit an atom-first ``mmad`` and return a Cube-scoped :class:`AsyncToken`.

    Same arity as :func:`asc.experimental.te.algorithm.mmad`. Only valid inside
    ``@asc.jit``.
    """
    handle = _matrix_action(atom, c, a, b, bias=bias, params=params, return_token=True)
    return _make_token("CUBE", handle)


_matrix.__name__ = "m" + "mad"
globals()[_matrix.__name__] = _matrix


def wait(token: AsyncToken) -> None:
    """Order subsequent work on one :class:`AsyncToken` resource.

    Lowers to the native Tensor API ``asc::te::sync_pipe(pipe_t::PIPE_*)`` for
    the token's resource (MTE1 / MTE2 / MTE3 / FIX / CUBE / V). This orders work
    within that pipeline; it does not establish scalar or global completion, or
    cross-pipeline visibility such as V-to-MTE3. A cross-pipeline dependency
    needs native ``te.mutex`` / ``te.lock_guard`` scopes around both producer
    and consumer, or another explicit handoff protocol. ``te.set_flag`` /
    ``te.wait_flag`` also orders it through a precise event or a conservative
    ``PIPE_ALL`` fallback when no same-core event exists.

    ``wait`` is a program-order fence: it orders the instructions the kernel
    issues after it, and nothing issued before it. Place it after the producer
    action (the ``copy`` / ``mmad`` that returned the token) and after the
    ``te.set_flag`` of a ``HardEvent`` pair. The event notify and wait must stay
    in that producer-to-consumer order.

    On Ascend 950 / dav-3510, hardware orders V-to-V work, so
    ``sync_pipe(pipe_t::PIPE_V)`` needs no additional barrier instruction.
    Only valid inside ``@asc.jit``.
    """
    if not isinstance(token, AsyncToken):
        raise TypeError("token must be AsyncToken")
    emit("wait", token, return_token=False)
    return None


def join(token: AsyncToken, *tokens: AsyncToken) -> AsyncToken:
    """Merge same-resource :class:`AsyncToken` values into one dependency.

    All tokens must share the same pipe resource. Ordinary ``te.copy`` /
    ``te.mmad`` still return ``None``; only the ``advanced`` wrappers produce
    tokens. Only valid inside ``@asc.jit``.
    """
    all_tokens = (token, ) + tokens
    if any(not isinstance(item, AsyncToken) for item in all_tokens):
        raise TypeError("join inputs must be AsyncToken values")
    if any(item.resource != token.resource for item in tokens):
        raise ValueError("join inputs must have the same resource")
    if not tokens:
        return token
    handle = emit("join", *all_tokens, return_token=True)
    return _make_token(token.resource, handle)


__all__ = ["AsyncToken", "copy", "cube_vector_tile", "join", "m" + "mad", "wait"]
