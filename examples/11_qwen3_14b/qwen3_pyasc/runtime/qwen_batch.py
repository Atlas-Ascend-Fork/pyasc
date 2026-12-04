# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side submission of Qwen kernel batches through the sample's CANN wrapper."""
import ctypes
from functools import lru_cache
import hashlib
import operator
from pathlib import Path
import struct
import sysconfig
import tempfile
import threading
from typing import Optional

from asc.lib import runtime as rt
from asc.lib.runtime import state
from asc.lib.runtime.build_utils import build_npu_ext
from asc.lib.utils import get_ascend_path
from asc.runtime.cache import get_cache_manager


@lru_cache(maxsize=1)
def _load_submit():
    source = Path(__file__).with_name('qwen_batch.cpp')
    version = get_ascend_path() / 'version.cfg'
    key = hashlib.sha256(source.read_bytes() + (version.read_bytes() if version.exists() else b'')).hexdigest()
    cache = get_cache_manager(key)
    name = 'libqwen_batch' + sysconfig.get_config_var('EXT_SUFFIX')
    library = cache.get_file(name)
    if library is None:
        with tempfile.TemporaryDirectory() as tmp:
            output = build_npu_ext('qwen_batch', False, rt.get_soc_version(), str(source), tmp)
            library = cache.put(Path(output).read_bytes(), name, binary=True)
    submit = ctypes.CDLL(library).submitPreparedKernelBatch
    submit.argtypes = (ctypes.POINTER(_PreparedKernelLaunch), ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_uint32))
    submit.restype = ctypes.c_int
    return submit


class _PreparedKernelLaunch(ctypes.Structure):
    """Match PreparedKernelLaunch in qwen_batch.cpp, including native padding."""

    _fields_ = [
        ("function", ctypes.c_void_p),
        ("block_num", ctypes.c_uint32),
        ("args", ctypes.c_void_p),
        ("args_size", ctypes.c_uint32),
        ("sm_desc", ctypes.c_void_p),
    ]


# Failed batches cannot silently lose their host argument storage during GC.
# The owner must also retain every device tensor/metadata buffer until close()
# has successfully drained the stream. No device memory is owned by this set.
_failed_prepared_batches = set()


class PreparedKernelBatch:
    """Replay prepacked kernel commands with one native call and one final wait.

    Each command is ``(function_handle, block_num, uint64_argument_words)``.
    Argument words already follow the kernel ABI, as accepted by launch_kernel;
    this class never derives types, rebinds signatures or changes that layout.

    Construction does not submit work. The caller owns compiled kernels and all
    device memory, and must keep them alive until run() or close() succeeds.
    A failed run poisons the batch. close() then retries synchronization before
    releasing the host payloads; if that wait fails, ownership is retained.
    """

    def __init__(self, commands, stream_handle: Optional[rt.Stream] = None):
        self._submit = _load_submit()
        self._device = rt.current_device()
        self._runtime = state.lib
        self._stream_owner = rt.current_stream()
        self._stream_value = self._pointer(self._stream_owner)
        selected_stream = self._stream_owner if stream_handle is None else stream_handle
        if self._pointer(selected_stream) != self._stream_value:
            raise ValueError("Prepared kernels must use the current PyAsc runtime stream")
        self._stream = ctypes.c_void_p(self._stream_value)
        self._lock = threading.Lock()
        self._closed = False
        self._pending = False
        self._poisoned = False
        self._failed_index = None
        self._functions = []
        self._payloads = []
        descriptors = []
        for function, block_num, words in commands:
            pointer = self._pointer(function)
            if not pointer:
                raise ValueError("Prepared kernel function handle must be non-null")
            block_num = operator.index(block_num)
            if not 1 <= block_num <= 0xffffffff:
                raise ValueError("Prepared kernel block count must fit a positive uint32")
            words = tuple(self._word(word) for word in words)
            if len(words) > 0xffffffff // 8:
                raise ValueError("Prepared kernel argument payload exceeds the native uint32 size")
            payload = (ctypes.c_uint64 * len(words))(*words)
            self._functions.append(function)
            self._payloads.append(payload)
            descriptors.append(
                _PreparedKernelLaunch(pointer, block_num, ctypes.addressof(payload), ctypes.sizeof(payload), None))
        if len(descriptors) > 0xffffffff:
            raise ValueError("Prepared command count exceeds the native uint32 size")
        self._command_count = len(descriptors)
        self._commands = (_PreparedKernelLaunch * self._command_count)(*descriptors)

    @staticmethod
    def _pointer(value):
        return value.value if isinstance(value, ctypes.c_void_p) else operator.index(value)

    @staticmethod
    def _word(value):
        value = value.value or 0 if isinstance(value, ctypes.c_void_p) else operator.index(value)
        if not 0 <= value <= 0xffffffffffffffff:
            raise ValueError("Prepared ABI words must fit uint64")
        return value

    @property
    def command_count(self):
        return self._command_count

    @property
    def pending(self):
        return self._pending

    @property
    def closed(self):
        return self._closed

    @property
    def failed_index(self):
        return self._failed_index

    def _acquire(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Prepared kernel batch is already running or being modified")

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Prepared kernel batch is closed")
        if self._poisoned:
            raise RuntimeError("Prepared kernel batch failed; close it before releasing its resources")

    def _check_context(self):
        # Checking the stream owner's identity also rejects a reset followed by
        # a newly allocated stream that happens to have the same pointer value.
        if (state.lib is not self._runtime or state.device_id != self._device
                or state.streams.get(self._device) is not self._stream_owner
                or self._pointer(self._stream_owner) != self._stream_value):
            raise RuntimeError("Prepared kernel batch device, runtime or stream changed")

    def _payload(self, command_index, byte_offset, size):
        command_index = operator.index(command_index)
        byte_offset = operator.index(byte_offset)
        if not 0 <= command_index < self._command_count:
            raise IndexError("Prepared kernel command index is out of range")
        payload = self._payloads[command_index]
        if byte_offset < 0 or byte_offset + size > ctypes.sizeof(payload):
            raise IndexError("Prepared kernel argument patch is outside its payload")
        return payload, byte_offset

    def patch_word(self, command_index, word_index, value):
        """Replace one existing uint64 argument word, including a pointer."""
        word_index = operator.index(word_index)
        value = self._word(value)
        self._acquire()
        try:
            self._check_open()
            payload, _ = self._payload(command_index, word_index * 8, 8)
            payload[word_index] = value
        finally:
            self._lock.release()

    def _patch_scalar(self, command_index, byte_offset, value, format_code):
        self._acquire()
        try:
            self._check_open()
            payload, byte_offset = self._payload(command_index, byte_offset, 4)
            if byte_offset % 4:
                raise ValueError("Prepared scalar patches must be aligned to four bytes")
            # A scalar may occupy either half of an ABI word. Writing only four
            # bytes preserves the other scalar sharing that uint64 payload.
            struct.pack_into(format_code, payload, byte_offset, value)
        finally:
            self._lock.release()

    def patch_i32(self, command_index, byte_offset, value):
        self._patch_scalar(command_index, byte_offset, operator.index(value), '<i')

    def patch_f32(self, command_index, byte_offset, value):
        self._patch_scalar(command_index, byte_offset, float(value), '<f')

    def run(self):
        """Submit in stream order and return only after the sequence completes."""
        self._acquire()
        try:
            self._check_open()
            self._check_context()
            failed_index = ctypes.c_uint32(self._command_count)
            self._pending = True
            try:
                result = self._submit(self._commands, self._command_count, self._stream, ctypes.byref(failed_index))
                self._runtime.check_error(result, "submitPreparedKernelBatch")
            except BaseException as error:
                self._poisoned = True
                self._failed_index = failed_index.value
                _failed_prepared_batches.add(self)
                if isinstance(error, Exception):
                    raise RuntimeError("Prepared kernel batch failed at command %d of %d; resources remain retained" %
                                       (failed_index.value, self._command_count)) from error
                raise
            self._pending = False
        finally:
            self._lock.release()

    def close(self):
        """Release only host descriptors; never unregister kernels or free device storage."""
        self._acquire()
        try:
            if self._closed:
                return
            if self._pending:
                self._check_context()
                # Failure leaves all references intact. The owner must do the
                # same for tensors and copied metadata reachable by commands.
                self._runtime.call("StreamSynchronizeWrapper", self._stream)
                self._pending = False
            self._closed = True
            self._commands = None
            self._payloads.clear()
            self._functions.clear()
            _failed_prepared_batches.discard(self)
        finally:
            self._lock.release()
