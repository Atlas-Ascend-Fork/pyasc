# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile stream IR with the PyAsc mixed-core backend and launch on the current torch_npu stream."""

import ctypes
import os
from pathlib import Path

from .codegen import emit
from .passes import Options, lower
from .graph import trace


def compile_kernel(fn, options=Options()):
    from asc._C import ir
    from asc.runtime.compiler import Compiler, CompileOptions
    from asc.runtime.config import KernelType

    schedule = lower(trace(fn), options)
    devkit = Path(os.environ["ASC_DEVKIT_PATH"])
    includes = ("-I", str(devkit / "include"), "-I", str(devkit),
                "-I", str(Path(os.environ["ASCEND_HOME_PATH"]) / "include"))
    compiler = Compiler(CompileOptions(kernel_type=KernelType.MIX_AIC_1_2, auto_sync=False,
                                       bisheng_options=includes))
    if not compiler.soc_version.value.startswith("Ascend950DT_95"):
        raise ValueError("this experimental backend requires Ascend 950DT")
    source = emit(schedule)
    kernel = compiler.run_compilation(source, (ir.KernelArgument.Explicit,) * 8)
    return Kernel(schedule, kernel)


class Kernel:
    def __init__(self, schedule, binary):
        self.schedule = schedule
        self.compiled = binary
        self._device = None

    def __call__(self, q, k, v, out, *, pages, groups, lags):
        import torch
        from asc.runtime.launcher import Launcher, LaunchOptions
        from asc.runtime.kernel_meta import LaunchedKernel

        f, g = lags
        self.schedule.check(pages, groups, f, g)
        grouped = not self.schedule.reduction.broadcast
        qshape = (32, (pages if grouped else 1) * 128 * groups, 128)
        kshape = (32 if grouped else 1, pages * 128, 128)
        device = torch.npu.current_device()
        if self._device is not None and self._device != device:
            raise ValueError("use a new kernel instance after changing devices")
        for t, shape in zip((q, k, v, out), (qshape, kshape, kshape, qshape)):
            if (t.device.type != "npu" or t.device.index != device or t.dtype != torch.bfloat16
                    or tuple(t.shape) != shape or not t.is_contiguous() or t.data_ptr() % 32):
                raise ValueError(f"expected aligned contiguous BF16 NPU tensor of shape {shape}")
            if t is not out and (t.data_ptr() < out.data_ptr() + out.numel() * 2
                                 and out.data_ptr() < t.data_ptr() + t.numel() * 2):
                raise ValueError("output cannot overlap an input")
        if any(t is out for t in (q, k, v)):
            raise ValueError("in-place output unsupported")

        def cache(handle):
            self._device = device
            self.compiled = LaunchedKernel.from_compiled(self.compiled, handle)

        options = LaunchOptions(32, ctypes.c_void_p(torch.npu.current_stream().npu_stream))
        Launcher(options).run(self.compiled, "stream_reduce", (q, k, v, out, pages, groups, f, g),
                              discard_handles=False, kernel_callback=cache)
        return out
