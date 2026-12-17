# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Launch warmed Qwen4 kernels on the caller's PyTorch NPU stream."""

import ctypes
import logging
import os
import platform
from functools import lru_cache
from pathlib import Path

import torch

from asc._C import ir
from asc.lib import runtime as rt
from asc.runtime.kernel_meta import LaunchedKernel

_warmed = {}
_mix_compiled = {}
_ffts_storage = {}
_submit = None
_submit_with_ints = None
_submit_mix = None
_stream_id = None


@lru_cache(maxsize=1)
def prepare_submission():
    """Build the optional PyTorch stream adapter in the torch extension cache."""
    import torch_npu

    global _submit, _submit_with_ints, _submit_mix, _stream_id
    root = os.environ.get("ASCEND_HOME_PATH")
    if not root:
        return
    cann = Path(root).resolve()
    npu = Path(torch_npu.__file__).resolve().parent
    pkg = cann / (platform.machine() + "-linux") / "pkg_inc"
    includes = (npu / "include", npu / "include/third_party", cann / "include", pkg, pkg / "runtime", pkg / "profiling")
    try:
        from torch.utils.cpp_extension import load

        module = load("pyasc_qwen4_stream", [str(Path(__file__).with_name("stream_submit.cpp"))],
                      extra_include_paths=[str(p) for p in includes if p.is_dir()], extra_cflags=["-O2", "-g0"],
                      extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", f"-L{cann / 'lib64'}", "-lruntime"])
    except (ImportError, OSError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("Using the Python PyAsc stream launcher: %s", exc)
        return
    _submit = module.submit
    _submit_with_ints = module.submit_with_ints
    _submit_mix = getattr(module, "submit_mix", None)
    _stream_id = module.stream_id


def stream_id(device):
    """Return the id of the current stream on ``device`` for per-stream caches."""
    if _stream_id is not None:
        return _stream_id(-1 if device.index is None else device.index)
    return torch.npu.current_stream(device).stream_id


def submit_pointers(compiled, blocks, tensors, stream=None, dimensions=()):
    if _submit is not None:
        if dimensions:
            _submit_with_ints(compiled.handle.value, blocks, tensors, dimensions)
        else:
            _submit(compiled.handle.value, blocks, tensors)
        return
    if stream is None:
        stream = torch.npu.current_stream(tensors[0].device)
    for tensor in tensors:
        tensor.record_stream(stream)
    args = [t.data_ptr() for t in tensors]
    # The runtime accepts 64-bit argument slots. Pack adjacent PyAsc int32 values into each slot.
    for i in range(0, len(dimensions), 2):
        word = dimensions[i] & 0xFFFFFFFF
        if i + 1 < len(dimensions):
            word |= (dimensions[i + 1] & 0xFFFFFFFF) << 32
        args.append(word)
    rt.launch_kernel(compiled.handle, blocks, args, stream_handle=ctypes.c_void_p(stream.npu_stream))


def launch(kernel, blocks, tensors, constants, dimensions=()):
    device = tensors[0].device
    key = (kernel, device, tuple(t.dtype for t in tensors), constants)
    compiled = _warmed.get(key)
    if compiled is None:
        stream = torch.npu.current_stream(device)
        stream_handle = ctypes.c_void_p(stream.npu_stream)
        args = (*tensors, *dimensions, *constants)
        kernel[blocks, stream_handle](*args)
        for tensor in tensors:
            tensor.record_stream(stream)
        prereqs, _ = kernel.create_compile_prereqs(*args)
        if prereqs.compile_options.always_compile:
            return
        compiled, _ = kernel._compile_and_cache(prereqs)
        if (isinstance(compiled, LaunchedKernel) and not compiled.meta.enable_debug
                and tuple(compiled.meta.kernel_args) == (ir.KernelArgument.Explicit, ) *
            (len(tensors) + len(dimensions))):
            _warmed[key] = compiled
        return
    submit_pointers(compiled, blocks, tensors, dimensions=dimensions)


def _ffts_buf(dev):
    buf = _ffts_storage.get(dev)
    if buf is None:
        try:
            addr = rt.c2c_ctrl_addr()
        except RuntimeError:
            # Ascend 950PR (C310) executes hardware cross-core sync directly; SetSyncBaseAddr is a no-op.
            addr = 0
        buf = torch.tensor([addr], dtype=torch.int64, device=dev)
        _ffts_storage[dev] = buf
    return buf


def launch_mix(kernel, blocks, tensors, constants, dimensions=()):
    """Launch a MIX_AIC_1_2 kernel on the current PyTorch NPU stream."""
    dev = tensors[0].device
    key = (kernel, dev, tuple(t.dtype for t in tensors), constants)
    entry = _mix_compiled.get(key)
    if entry is None:
        args = (*tensors, *dimensions, *constants)
        prereqs, _ = kernel.create_compile_prereqs(*args)
        compiled, _ = kernel._compile_and_cache(prereqs)
        k_handle = rt.register_device_binary_kernel(compiled.binary, rt.magic_elf_value(compiled.meta.core_type))
        fn_handle = rt.register_function(k_handle, kernel.fn.__name__, mode=0)
        has_ffts = ir.KernelArgument.FftsAddr in compiled.meta.kernel_args
        entry = (k_handle, fn_handle, has_ffts)
        _mix_compiled[key] = entry
    _, fn_handle, has_ffts = entry
    # Buffers belong to the launching stream; deferring reuse with record_stream() would pin GBs of activations.
    if _submit_mix is not None:
        ffts_ptr = _ffts_buf(dev).data_ptr() if has_ffts else 0
        _submit_mix(fn_handle.value, blocks, tensors, dimensions, has_ffts, ffts_ptr)
        return
    stream = torch.npu.current_stream(dev)
    raw = [t.data_ptr() for t in tensors]
    for i in range(0, len(dimensions), 2):
        word = dimensions[i] & 0xFFFFFFFF
        if i + 1 < len(dimensions):
            word |= (dimensions[i + 1] & 0xFFFFFFFF) << 32
        raw.append(word)
    if has_ffts:
        raw.append(_ffts_buf(dev).data_ptr())
    rt.launch_kernel(fn_handle, blocks, raw, stream_handle=ctypes.c_void_p(stream.npu_stream))
