# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Owned, explicitly recorded launch sequences for resident NPU workloads.

Recording compiles with the PyAsc JIT and submits one synchronous launch at a time. Replay never consults a
JIT signature or borrows an argument from an expired launch scope: it uses a
sealed ABI and owns every tensor, kernel and private metadata allocation until
the sequence has finished. Callers remain responsible for ordering Torch input
updates before :meth:`PreparedLaunchSequence.run`.
"""

import ctypes
import struct
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from asc._C import ir
from asc.language.core.struct import Struct
from asc.lib import runtime as rt
from asc.lib.runtime import state
from asc.runtime.kernel_meta import LaunchedKernel
from asc.runtime.launcher import LaunchOptions, Launcher, dry_run_requested
from qwen3_pyasc.runtime.qwen_launch_args import _argument_scope
from qwen3_pyasc.runtime.qwen_batch import PreparedKernelBatch

_capture = ContextVar("pyasc_prepared_launch_capture", default=None)
# A failed stream synchronization cannot prove that Tensor storage is unused.
# Keep the complete owner reachable until an explicit close succeeds.
_quarantined_sequences = []


def current_capture():
    """Return the explicit recorder active in the current context, if any."""
    return _capture.get()


def _pointer(value) -> int:
    return int(getattr(value, "value", value) or 0)


@dataclass
class _Argument:
    offset: int
    kind: str
    value: Any


@dataclass
class _Command:
    function: Any
    blocks: int
    name: str
    payload: bytearray
    arguments: Dict[str, _Argument]


class PreparedLaunchSequence:
    """A same-device, same-stream command list with explicit resource ownership.

    Construct through :func:`capture_prepared_launches`. The first invocation
    runs normally and records the exact argument representation. Successful
    context exit seals the list and builds its native batch. Scalars can then
    be patched by argument name and tensors can be rebound without rebuilding
    JIT metadata. Tensor rebinding requires identical dtype, shape and strides.

    ``close`` must be called before resetting the device or unloading runtime
    handles. It synchronizes first and deliberately retains resources if that
    synchronization fails.
    """

    def __init__(self):
        self.device = rt.current_device()
        self.stream = rt.current_stream()
        self._runtime = state.lib
        self._thread = threading.get_ident()
        self._commands: List[_Command] = []
        self._owners: List[Any] = []
        self._metadata: Dict[Tuple[Any, bytes], Any] = {}
        self._batch = None
        self._ffts = None
        self._sealed = False
        self._closed = False
        self._poisoned = False
        self._running = False
        self._lock = threading.RLock()

    @property
    def command_count(self) -> int:
        return len(self._commands)

    @property
    def command_names(self) -> Tuple[str, ...]:
        return tuple(command.name for command in self._commands)

    @property
    def commands(self):
        """Snapshot ``(function, blocks, ABI uint64 words)`` for each command."""
        return tuple(
            (command.function, command.blocks, struct.unpack("<%dQ" % (len(command.payload) // 8), command.payload))
            for command in self._commands)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def _check_owner(self):
        if self._closed:
            raise RuntimeError("Prepared launch sequence is closed")
        if threading.get_ident() != self._thread:
            raise RuntimeError("Prepared launch sequences require their recording thread")
        if state.lib is not self._runtime or rt.current_device() != self.device:
            raise RuntimeError("Prepared launch sequence runtime or device changed")
        if _pointer(rt.current_stream()) != _pointer(self.stream):
            raise RuntimeError("Prepared launch sequence stream changed")
        if self._running:
            raise RuntimeError("Prepared launch sequence is already running")

    def _metadata_pointer(self, owner_type, packed: bytes) -> int:
        if not packed:
            raise ValueError("Prepared metadata must not be empty")
        key = (owner_type, packed)
        pointer = self._metadata.get(key)
        if pointer is None:
            host = ctypes.create_string_buffer(packed, len(packed))
            pointer = rt.copy_data_to_device(ctypes.c_void_p(ctypes.addressof(host)), len(packed))
            # The copy is synchronous. A private device allocation is owned by
            # this sequence, independently of the source launch argument scope.
            self._metadata[key] = pointer
        return _pointer(pointer)

    @staticmethod
    def _append_pointer(payload: bytearray, pointer: int) -> int:
        payload.extend(b"\0" * (-len(payload) % 8))
        offset = len(payload)
        payload.extend(struct.pack("<Q", pointer))
        return offset

    def record(self, *, jit, kernel, launch_options, runtime_args, runtime_names):
        """Seal arguments and retain their owners before submitting the first launch."""
        from asc.runtime.jit import JITFunction

        with self._lock:
            self._check_owner()
            if self._sealed:
                raise RuntimeError("Prepared launch sequence is already sealed")
            if (type(jit) is not JITFunction or jit.launcher is not Launcher
                    or type(launch_options) is not LaunchOptions):
                raise TypeError("Prepared recording requires the standard JIT and launcher")
            if not isinstance(kernel, LaunchedKernel):
                raise RuntimeError("Prepared recording requires a retained, loaded kernel")
            if kernel.meta.enable_debug or dry_run_requested() or rt.is_model():
                raise RuntimeError("Prepared recording requires ordinary non-debug NPU execution")
            stream = launch_options.stream or rt.current_stream()
            if _pointer(stream) != _pointer(self.stream):
                raise RuntimeError("One prepared sequence cannot contain different streams")
            if len(runtime_names) != len(runtime_args) or len(set(runtime_names)) != len(runtime_names):
                raise ValueError("Prepared runtime argument names are inconsistent")

            import torch

            scope = _argument_scope.get()
            payload = bytearray()
            arguments = {}
            values = iter(zip(runtime_names, runtime_args))
            explicit_count = 0
            for kind in kernel.meta.kernel_args or ():
                if kind == ir.KernelArgument.Explicit:
                    try:
                        name, value = next(values)
                    except StopIteration as error:
                        raise ValueError("Kernel ABI has more explicit arguments than the JIT") from error
                    explicit_count += 1
                    if (type(value) is torch.Tensor and value.device.type == "npu" and value.ndim > 0
                            and value.is_contiguous()):
                        offset = self._append_pointer(payload, value.data_ptr())
                        argument_kind = "tensor"
                    elif type(value) in (bool, int):
                        if not -(1 << 31) <= int(value) < (1 << 31):
                            raise ValueError("Prepared integer argument exceeds signed int32")
                        offset = len(payload)
                        payload.extend(struct.pack("<i", int(value)))
                        argument_kind = "int"
                    elif type(value) is float:
                        offset = len(payload)
                        payload.extend(struct.pack("<f", value))
                        argument_kind = "float"
                    elif isinstance(value, Struct):
                        entry = scope.readonly_structs.get(id(value)) if scope is not None else None
                        if entry is None or entry[0] is not value:
                            raise TypeError("Prepared Struct arguments must be explicitly read-only")
                        packed = entry[1]
                        if value.pack() != packed:
                            raise RuntimeError("Read-only Struct was mutated while recording")
                        offset = self._append_pointer(payload, self._metadata_pointer(type(value), packed))
                        argument_kind = "struct"
                    else:
                        raise TypeError("Prepared argument %s has unsupported type %s" % (name, type(value).__name__))
                    arguments[name] = _Argument(offset, argument_kind, value)
                elif kind == ir.KernelArgument.FftsAddr:
                    if self._ffts is None:
                        self._ffts = struct.pack("<Q", rt.c2c_ctrl_addr())
                    packed = self._ffts
                    self._append_pointer(payload, self._metadata_pointer("ffts", packed))
                elif kind == ir.KernelArgument.DumpAddr:
                    # Debug launches are rejected above. The standard launcher
                    # omits this hidden argument for non-debug execution.
                    continue
                else:
                    raise TypeError("Unsupported prepared kernel ABI argument %s" % kind)
            if explicit_count != len(runtime_args):
                raise ValueError("Kernel ABI has fewer explicit arguments than the JIT")
            payload.extend(b"\0" * (-len(payload) % 8))
            blocks = launch_options.core_num or Launcher.get_core_num()
            self._commands.append(_Command(kernel.handle, blocks, jit.fn.__name__, payload, arguments))
            # Keep the JIT/loaded handle and every original Tensor view alive.
            # Model-specific arenas may alias these views only when same-stream
            # order proves that the previous consumer has finished.
            self._owners.extend((jit, kernel, tuple(runtime_args)))

    def launch(self, jit, options, args):
        """Compile using the stock JIT, then issue the first launch from owned ABI storage."""
        import inspect
        from asc.common.compat import get_annotations
        from asc.runtime.jit import CompilePrereqs

        kwargs = dict(jit.default_options)
        codegen = jit.extract_kwargs(jit.codegen.options_cls, kwargs)
        compiler = jit.extract_kwargs(jit.compiler.options_cls, kwargs)
        bound = inspect.signature(jit.fn).bind(*args, **kwargs)
        bound.apply_defaults()
        runtime_args, constants = jit.split_args(bound.arguments, get_annotations(jit.fn))
        types = {name: jit.get_arg_type(value) for name, value in runtime_args.items()}
        kernel, key = jit._compile_and_cache(CompilePrereqs(types, constants, codegen, compiler))
        if key is None or kernel.meta.enable_debug or dry_run_requested() or rt.is_model():
            raise RuntimeError("Qwen replay requires cached non-debug NPU kernels")
        if not isinstance(kernel, LaunchedKernel):
            if kernel.meta.memory_consumed is not None:
                Launcher.check_memory_overflow(kernel.meta.memory_consumed)
            binary = rt.register_device_binary_kernel(kernel.binary, rt.magic_elf_value(kernel.meta.core_type))
            try:
                function = rt.register_function(binary, jit.fn.__name__, mode=0)
            except BaseException:
                rt.unregister_device_binary_kernel(binary)
                raise
            kernel = LaunchedKernel.from_compiled(kernel, function)
            jit.kernel_cache[key] = kernel
        self.record(jit=jit, kernel=kernel, launch_options=options, runtime_args=tuple(runtime_args.values()),
                    runtime_names=tuple(runtime_args))
        command = self._commands[-1]
        words = struct.unpack("<%dQ" % (len(command.payload) // 8), command.payload)
        rt.launch_kernel(command.function, command.blocks, words, stream_handle=self.stream)

    def bind_batch(self):
        with self._lock:
            self._check_owner()
            if not self._commands:
                raise RuntimeError("Cannot seal an empty prepared launch sequence")
            if self._poisoned:
                raise RuntimeError("Prepared launch sequence is poisoned")
            if self._batch is None:
                self._batch = PreparedKernelBatch(self.commands, stream_handle=self.stream)
                self._sealed = True
            return self

    def argument_bindings(self, name: str):
        """Return ``[(command_index, current_value), ...]`` matching a name."""
        return [(index, command.arguments[name].value)
                for index, command in enumerate(self._commands)
                if name in command.arguments]

    def tensor_arguments(self, name: str):
        """Return the tensor subset of :meth:`argument_bindings`."""
        return [(index, command.arguments[name].value)
                for index, command in enumerate(self._commands)
                if name in command.arguments and command.arguments[name].kind == "tensor"]

    def _bindings(self, name: str, command_index: Optional[int]):
        if command_index is None:
            matches = [(index, command.arguments[name])
                       for index, command in enumerate(self._commands)
                       if name in command.arguments]
        else:
            if type(command_index) is not int or not 0 <= command_index < len(self._commands):
                raise IndexError("Prepared command index is out of range")
            argument = self._commands[command_index].arguments.get(name)
            matches = [] if argument is None else [(command_index, argument)]
        if not matches:
            raise KeyError("Prepared argument %r was not recorded" % name)
        return matches

    def patch_scalar(self, name: str, value, command_index: Optional[int] = None):
        """Update an existing runtime scalar; constexprs cannot be patched."""
        with self._lock:
            self._check_owner()
            if not self._sealed or self._poisoned:
                raise RuntimeError("Scalar patch requires a sealed, healthy sequence")
            matches = self._bindings(name, command_index)
            for _, argument in matches:
                if argument.kind == "int":
                    if type(value) is not type(argument.value) or not -(1 << 31) <= int(value) < (1 << 31):
                        raise TypeError("Prepared integer patch must preserve type and int32 range")
                elif argument.kind == "float":
                    if type(value) is not float:
                        raise TypeError("Prepared float patch must preserve float type")
                    struct.pack("<f", value)
                else:
                    raise TypeError("Prepared argument %r is not a runtime scalar" % name)
            for index, argument in matches:
                if argument.kind == "int":
                    self._batch.patch_i32(index, argument.offset, int(value))
                    struct.pack_into("<i", self._commands[index].payload, argument.offset, int(value))
                else:
                    self._batch.patch_f32(index, argument.offset, value)
                    struct.pack_into("<f", self._commands[index].payload, argument.offset, value)
                argument.value = value

    def update_scalars(self, command_index: int, values: Dict[str, Any]):
        for name, value in values.items():
            self.patch_scalar(name, value, command_index)

    def patch_tensor(self, name: str, value, command_index: Optional[int] = None):
        """Rebind a resident pointer while preserving its recorded descriptor."""
        import torch

        with self._lock:
            self._check_owner()
            if not self._sealed or self._poisoned:
                raise RuntimeError("Tensor patch requires a sealed, healthy sequence")
            if type(value) is not torch.Tensor or value.device.type != "npu" or not value.is_contiguous():
                raise TypeError("Prepared tensor patch requires a contiguous NPU Tensor")
            matches = self._bindings(name, command_index)
            for _, argument in matches:
                original = argument.value
                if argument.kind != "tensor" or (value.dtype, value.device, tuple(
                        value.shape), value.stride()) != (original.dtype, original.device, tuple(
                            original.shape), original.stride()):
                    raise ValueError("Prepared tensor patch must preserve dtype/device/shape/stride")
            pointer = value.data_ptr()
            for index, argument in matches:
                self._batch.patch_word(index, argument.offset // 8, pointer)
                struct.pack_into("<Q", self._commands[index].payload, argument.offset, pointer)
                argument.value = value

    def run(self):
        """Submit the complete native command sequence and wait for completion."""
        with self._lock:
            self._check_owner()
            if not self._sealed or self._poisoned:
                raise RuntimeError("Replay requires a sealed, healthy prepared sequence")
            self._running = True
            try:
                self._batch.run()
            except BaseException:
                self._poisoned = True
                if not any(sequence is self for sequence in _quarantined_sequences):
                    _quarantined_sequences.append(self)
                raise
            finally:
                self._running = False

    def close(self):
        """Synchronize before freeing private metadata or releasing owners."""
        with self._lock:
            if self._closed:
                return
            try:
                self._check_owner()
                rt.synchronize(self.stream)
                if self._batch is not None:
                    self._batch.close()
            except BaseException:
                self._poisoned = True
                if not any(sequence is self for sequence in _quarantined_sequences):
                    _quarantined_sequences.append(self)
                raise
            # The runtime owns the allocation accounting used by rt.free.
            # Remove one entry at a time so a failed free remains retryable.
            for key in tuple(self._metadata):
                rt.free(self._metadata[key])
                del self._metadata[key]
            self._batch = None
            self._commands.clear()
            self._owners.clear()
            self._closed = True
            _quarantined_sequences[:] = [sequence for sequence in _quarantined_sequences if sequence is not self]


@contextmanager
def capture_prepared_launches():
    """Execute ordinary launches while recording one explicitly owned plan."""
    if _capture.get() is not None:
        raise RuntimeError("Prepared launch recording cannot be nested")
    sequence = PreparedLaunchSequence()
    token = _capture.set(sequence)
    try:
        yield sequence
        sequence.bind_batch()
    except BaseException as original:
        try:
            sequence.close()
        except BaseException as cleanup:
            raise original from cleanup
        raise
    finally:
        _capture.reset(token)
