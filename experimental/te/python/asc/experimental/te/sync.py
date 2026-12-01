# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Native pipeline synchronization for Ascend 950 Tensor API kernels."""

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum

from ._dispatch import emit
from .core import _is_trace_int


class Pipe(Enum):
    S = "PIPE_S"
    V = "PIPE_V"
    M = "PIPE_M"
    MTE1 = "PIPE_MTE1"
    MTE2 = "PIPE_MTE2"
    MTE3 = "PIPE_MTE3"
    FIX = "PIPE_FIX"
    ALL = "PIPE_ALL"


def sync_pipe(pipe):
    """Order instructions on one native pipeline, or explicitly fence ALL."""
    if not isinstance(pipe, Pipe):
        raise TypeError("sync_pipe expects a te.Pipe selector")
    if pipe is Pipe.S:
        raise ValueError("native sync_pipe does not support PIPE_S; scalar instructions are hardware ordered")
    emit("sync_pipe", pipe)


# -- Cross-core / cross-sub-block synchronization (tensor_api/arch/sync/block_sync.h)
# Four families, each an arrive/wait pair. The hardware validates the pairing
# rules; te only rejects selectors and IDs the headers document as out of range
# so a mistake names the argument instead of becoming an undefined-behaviour
# flag collision on device.

# ``pipe`` values each family accepts, unioned over AIC and AIV. The header
# restricts them per core (for example ``sync_subblock_*`` is AIV-only), which a
# trace cannot see: the same Python body is emitted for either core. Keep the
# union here and let the compiler enforce the per-core half.
_BLOCK_SYNC_PIPES = (Pipe.M, Pipe.MTE1, Pipe.MTE2, Pipe.MTE3, Pipe.FIX, Pipe.V)
_BLOCK_WAIT_PIPES = _BLOCK_SYNC_PIPES + (Pipe.S, )
_INTRA_PIPES = (Pipe.S, Pipe.M, Pipe.MTE1, Pipe.MTE2, Pipe.MTE3, Pipe.FIX, Pipe.V)
_SUBBLOCK_ARRIVE_PIPES = (Pipe.MTE2, Pipe.MTE3, Pipe.V)
_SUBBLOCK_WAIT_PIPES = (Pipe.S, Pipe.MTE2, Pipe.MTE3, Pipe.V)

# ``flag_id`` occupies 4 bits on every family; ``sync_id`` is 5 bits on AIC and
# 4 bits on AIV, so the wider AIC range is the one a static value may use.
_FLAG_ID_MAX = 15
_SYNC_ID_MAX = 31


def _check_block_sync(api, pipe, allowed, ident, ident_name, ident_max):
    if not isinstance(pipe, Pipe):
        raise TypeError(f"{api} expects a te.Pipe selector")
    if pipe not in allowed:
        names = ", ".join(sorted(item.value for item in allowed))
        raise ValueError(f"{api} does not support {pipe.value}; supported pipelines are {names}")
    if _is_trace_int(ident):
        return
    if not isinstance(ident, int) or isinstance(ident, bool):
        raise TypeError(f"{api} expects a runtime integer or an integer {ident_name}")
    if not 0 <= ident <= ident_max:
        raise ValueError(f"{api} {ident_name} must be in [0, {ident_max}], got {ident!r}")


def _block_sync(api, pipe, ident, allowed, ident_name, ident_max):
    _check_block_sync(api, pipe, allowed, ident, ident_name, ident_max)
    emit(api, pipe, ident)


def sync_block_arrive(pipe, flag_id):
    """Notify every AIV in this AI Core that synchronization may begin.

    ``asc::te::sync_block_arrive``. Pairs with :func:`sync_block_wait` on the
    same ``flag_id``; block synchronization is AIC <-> all AIVs of one AI Core.
    ``flag_id`` is a 4-bit counter in [0, 15], or a runtime integer. Legal only
    in a ``__mix__(1, 1)`` / ``__mix__(1, 2)`` entry.
    """
    _block_sync("sync_block_arrive", pipe, flag_id, _BLOCK_SYNC_PIPES, "flag_id", _FLAG_ID_MAX)


def sync_block_wait(pipe, flag_id):
    """Wait for the paired :func:`sync_block_arrive` on ``pipe``."""
    _block_sync("sync_block_wait", pipe, flag_id, _BLOCK_WAIT_PIPES, "flag_id", _FLAG_ID_MAX)


def sync_intra_arrive(pipe, sync_id):
    """Notify one AIV of this AI Core that synchronization may begin.

    ``asc::te::sync_intra_arrive``. The arrive/wait IDs are *not* equal across
    cores: AIV0 ids 0-15 map to AIC ids 0-15 and AIV1 ids 0-15 map to AIC ids
    16-31, and the reverse. ``sync_id`` is a runtime integer or 0-31 on AIC and
    0-15 on AIV. Legal only in a ``__mix__(1, 2)`` entry.
    """
    _block_sync("sync_intra_arrive", pipe, sync_id, _INTRA_PIPES, "sync_id", _SYNC_ID_MAX)


def sync_intra_wait(pipe, sync_id):
    """Wait for the paired :func:`sync_intra_arrive` through the cross-core id map."""
    _block_sync("sync_intra_wait", pipe, sync_id, _INTRA_PIPES, "sync_id", _SYNC_ID_MAX)


def sync_inter_arrive(pipe, flag_id):
    """Notify other AI Cores that inter-core synchronization may begin.

    ``asc::te::sync_inter_arrive``. Pairs with :func:`sync_inter_wait` on the
    same ``flag_id``; ``flag_id`` is 0-15 or a runtime integer.
    """
    _block_sync("sync_inter_arrive", pipe, flag_id, _BLOCK_SYNC_PIPES, "flag_id", _FLAG_ID_MAX)


def sync_inter_wait(pipe, flag_id):
    """Wait for the paired :func:`sync_inter_arrive` on ``pipe``."""
    _block_sync("sync_inter_wait", pipe, flag_id, _BLOCK_WAIT_PIPES, "flag_id", _FLAG_ID_MAX)


def sync_subblock_arrive(pipe, flag_id):
    """Notify the AIV sub-blocks of this AI Core that synchronization may begin.

    ``asc::te::sync_subblock_arrive``. AIV-only, and only ``PIPE_MTE2`` /
    ``PIPE_MTE3`` / ``PIPE_V``. ``flag_id`` is 0-15 or a runtime integer.
    """
    _block_sync("sync_subblock_arrive", pipe, flag_id, _SUBBLOCK_ARRIVE_PIPES, "flag_id", _FLAG_ID_MAX)


def sync_subblock_wait(pipe, flag_id):
    """Wait for the paired :func:`sync_subblock_arrive` on ``pipe``.

    AIV-only. Unlike the arrive side, ``PIPE_S`` is also accepted.
    """
    _block_sync("sync_subblock_wait", pipe, flag_id, _SUBBLOCK_WAIT_PIPES, "flag_id", _FLAG_ID_MAX)


class SyncScope(Enum):
    """Memory scope waited by :func:`sync_data_barrier` (``mem_dsb_t``)."""

    ALL = "DSB_ALL"
    DDR = "DSB_DDR"
    UB = "DSB_UB"
    SEQ = "DSB_SEQ"


def sync_data_barrier(scope=SyncScope.ALL):
    """Block subsequent instructions until earlier memory accesses complete.

    ``asc::te::sync_data_barrier(mem_dsb_t)``. This is a scalar memory barrier,
    not a pipeline fence: ``DSB_ALL`` waits for all accesses (in practice GM and
    UB), ``DSB_DDR`` for Global Memory, ``DSB_UB`` for Unified Buffer, and
    ``DSB_SEQ`` for the sequential-consistency scope.
    """
    if not isinstance(scope, SyncScope):
        raise TypeError("sync_data_barrier expects a te.SyncScope")
    emit("sync_data_barrier", scope)


@dataclass(frozen=True, eq=False)
class mutex:
    """Native pipeline mutex; use the same ID for a resource's producer and consumer.

    Lock before issuing work and unlock afterwards. The ID is a uint8 value;
    a runtime ID must be in [0, 255]. Prefer ``with te.lock_guard(handle)``.
    This coordinates pipelines within one core, not different cores. Repeated
    pairs on the same pipeline need ``sync_pipe`` for instruction ordering.
    """

    pipe: Pipe
    id: object

    def __post_init__(self):
        if not isinstance(self.pipe, Pipe) or self.pipe is Pipe.ALL:
            raise ValueError("mutex requires one te.Pipe other than ALL")
        if not _is_trace_int(self.id) and (not isinstance(self.id, int) or isinstance(self.id, bool)
                                           or not 0 <= self.id <= 255):
            raise ValueError("mutex ID must be a runtime integer or an integer in [0, 255]")

    def lock(self):
        emit("mutex_lock", self)

    def unlock(self):
        emit("mutex_unlock", self)


@contextmanager
def lock_guard(handle):
    """Acquire and release a mutex around the emitted body, in the same IR block."""
    if not isinstance(handle, mutex):
        raise TypeError("lock_guard expects a te.mutex")
    handle.lock()
    try:
        yield handle
    finally:
        handle.unlock()


# Each C++ handle stores only its hardware ID; native pairing is by Pipe/ID,
# so the two helpers need not copy or move the non-copyable native object.
_EVENT_HELPERS = r"""
// The Tensor API has no public precise-event surface yet. Keep the two
// asc-devkit C API event calls scoped to these helpers; all tensor actions
// remain native Tensor API operations.
template <pipe_t Source, pipe_t Destination>
__aicore__ inline void PyAscTeEventNotify(uint32_t id)
{
    asc_sync_notify(Source, Destination, static_cast<event_t>(id));
}
template <pipe_t Source, pipe_t Destination>
__aicore__ inline void PyAscTeEventWait(uint32_t id)
{
    asc_sync_wait(Source, Destination, static_cast<event_t>(id));
}
"""

_HELPERS = r"""
#include "tensor_api/arch/sync/mutex.h"
template <pipe_t Pipe>
__aicore__ inline void PyAscTeMutexLock(uint8_t id)
{
    asc::te::mutex<Pipe> handle(id);
    handle.lock();
}
template <pipe_t Pipe>
__aicore__ inline void PyAscTeMutexUnlock(uint8_t id)
{
    asc::te::mutex<Pipe> handle(id);
    handle.unlock();
}
"""

__all__ = [
    "Pipe",
    "SyncScope",
    "mutex",
    "lock_guard",
    "sync_pipe",
    "sync_block_arrive",
    "sync_block_wait",
    "sync_intra_arrive",
    "sync_intra_wait",
    "sync_inter_arrive",
    "sync_inter_wait",
    "sync_subblock_arrive",
    "sync_subblock_wait",
    "sync_data_barrier",
]
