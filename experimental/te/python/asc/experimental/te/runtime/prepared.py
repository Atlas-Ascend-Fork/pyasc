# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Opt-in eager dispatch for warmed TE kernels with a pointer-only NPU ABI."""

import ctypes
import os
import platform
import threading
from functools import lru_cache
from pathlib import Path

from asc._C import ir
from asc.codegen.specialization import PointerArgType
from asc.lib import runtime as rt
from asc.runtime import launcher
from asc.runtime.cache import get_mem_cache_key
from asc.runtime.kernel_meta import LaunchedKernel


@lru_cache(maxsize=1)
def _load_guard():
    """Build the optional ATen launcher only on explicit request."""
    import torch_npu
    from torch.utils.cpp_extension import load

    from asc.lib.runtime.build_utils import get_ascend_path

    npu = Path(torch_npu.__file__).resolve().parent
    inc = npu / "include"
    # Use the same CANN headers as the runtime wrapper for its launch ABI.
    cann = get_ascend_path()
    pkg = cann / f"{platform.machine()}-linux" / "pkg_inc"
    headers = [inc, inc / "third_party/acl/inc", cann / "include"]
    if (pkg / "runtime/runtime/rt.h").is_file():
        headers.extend([pkg, pkg / "runtime", pkg / "profiling"])
    else:
        headers.extend([cann / "include/experiment", cann / "include/experiment/msprof"])
    return load(name="pyasc_te_prepared_guard", sources=[str(Path(__file__).with_name("prepared_guard.cpp"))],
                extra_include_paths=[str(path) for path in headers], extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu"],
                extra_cflags=["-O2"], with_cuda=False)


def _current_stream_check(torch, device, stream):
    # The generic API avoids constructing an NPU Stream wrapper for each call.
    # Retain the vendor API when the generic backend is absent or differs.
    current = getattr(getattr(torch, "accelerator", None), "current_stream", None)
    if current is not None and hasattr(stream, "stream_id"):
        expected = current(device.index)
        if expected.device == device and expected.stream_id == stream.stream_id:
            return lambda: current(device.index) == expected
    return lambda: torch.npu.current_stream().npu_stream == stream.npu_stream


def _python_guard(torch, torch_npu, device, stream, tensors):
    same_stream = _current_stream_check(torch, device, stream)

    def signature(t):
        if (type(t) is not torch.Tensor or t.device != device or t.layout != torch.strided or not t.ndim
                or not t.numel() or not t.is_contiguous() or t.storage_offset() or t.is_conj() or t.is_neg()):
            raise TypeError("Expected a dense, nonempty, zero-offset tensor on the bound NPU")
        return t.dtype, t.shape, t.stride(), torch_npu.get_npu_format(t)

    expected = tuple(signature(t) for t in tensors)

    def validate(args):
        if not same_stream():
            raise RuntimeError("The current NPU stream changed")
        addresses = []
        for tensor, wanted in zip(args, expected):
            if signature(tensor) != wanted:
                raise ValueError("Tensor metadata changed, prepare the matching specialization")
            addresses.append(tensor.data_ptr())
        for tensor in args:
            tensor.record_stream(stream)
        return addresses

    return validate


def prepare_torch_launch(jit, core_num, /, *example_args, native_checks=False, **example_kwargs):
    """Bind a warmed TE specialization and the current NPU stream without launching.

    First warm with the normal indexed API on this device and stream. Pass the
    same arguments here, including all compile-time constants. Inside
    torch_npu_launch_batch call the result with *only* runtime tensors in
    declaration order. Each call validates replacement tensors and rereads
    their pointers. The caller owns the kernel's size, alignment, alias and
    cross-stream contracts, as for the normal launch. Rebind after changing
    constants, device, stream or runtime context. Use normal launches for
    dynamic layouts, debug, hidden arguments, capture and unsupported ABIs.
    Set native_checks=True to fuse ATen validation, packing and submission
    (requires Ninja, a C++ compiler and matching CANN and torch/torch_npu
    headers). Do not race resets, unloads or tensor mutation against a launch.
    """
    from . import TeJITFunction

    import torch
    import torch_npu

    if type(jit) is not TeJITFunction or jit.launcher is not launcher.Launcher:
        raise TypeError("Expected a TE JIT function with the standard launcher")
    if type(core_num) is not int or not 0 < core_num < 2**32:
        raise ValueError("Expected a positive uint32 block count")

    def check_mode():
        if rt.is_model() or launcher.dry_run_requested():
            raise RuntimeError("Prepared dispatch requires real NPU execution")
        if launcher._capture_stream.get() is not None or torch.npu.is_current_stream_capturing():
            raise RuntimeError("Use the regular TE path for graph capture")

    check_mode()
    spec, tensors = jit.create_compile_prereqs(*example_args, **example_kwargs)
    count = len(tensors)
    if (not count or len(spec.arg_types) != count
            or any(type(arg) is not PointerArgType for arg in spec.arg_types.values())):
        raise TypeError("Only explicit pointer arguments are supported")
    if spec.compile_options.always_compile:
        raise ValueError("A reusable specialization is required")
    key = get_mem_cache_key(jit._gen_cache_factors(spec))
    live = jit.kernel_cache.get(key)
    if not isinstance(live, LaunchedKernel):
        raise RuntimeError("Warm this specialization on the target device first")
    if live.meta.enable_debug or tuple(live.meta.kernel_args or ()) != (ir.KernelArgument.Explicit, ) * count:
        raise ValueError("Expected a non-debug explicit pointer ABI")
    if not rt.is_function_live(live.handle, live.binary):
        raise RuntimeError("The warmed function is no longer registered on this device")
    owner = os.getpid(), threading.current_thread()
    device = torch.device("npu", torch.npu.current_device())
    if rt.current_device() != device.index:
        raise RuntimeError("PyAsc and PyTorch must use the same device")
    soc = rt.get_soc_version()
    generation = rt.current_stream()
    stream = torch.npu.current_stream()
    handle = ctypes.c_void_p(stream.npu_stream)

    if native_checks:
        from asc.lib.runtime import state

        dispatch = _load_guard().PreparedLaunch(torch.Tensor, device.index, handle.value, tensors, state.lib.lib,
                                                live.handle, core_num).submit
    else:
        validate = _python_guard(torch, torch_npu, device, stream, tensors)

    def submit(*args):
        if len(args) != count:
            raise TypeError("Pass only runtime tensors in declaration order")
        if owner != (os.getpid(), threading.current_thread()):
            raise RuntimeError("Prepared dispatch is process and thread local")
        check_mode()
        batch = launcher._batch_stream.get()
        if (batch is None or batch.npu_stream != handle.value or torch.npu.current_device() != device.index):
            raise RuntimeError("Enter torch_npu_launch_batch on the bound stream")
        if (jit.kernel_cache.get(key) is not live or not rt.is_function_live(live.handle, live.binary)
                or rt.get_soc_version() != soc or rt.current_device() != device.index
                or rt.current_stream() is not generation):
            raise RuntimeError("The prepared specialization or runtime context expired")
        if native_checks:
            dispatch(args)
        else:
            addresses = validate(args)
            rt.launch_kernel(live.handle, core_num, addresses, stream_handle=handle)

    return submit
