# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Serialize PyTorch tensor preparation with PyAsc's independent ACL stream.

PyAsc creates its own stream in ``asc.lib.runtime.interface``. A PyTorch NPU
copy or allocation is not ordered with a kernel launched on that stream. The
simple synchronization here prioritizes correct ownership and buffer lifetime
for this functional model example.
"""

from __future__ import annotations

import torch
from contextvars import ContextVar

service_stream = ContextVar('qwen_service_stream', default=None)


def launch(kernel, blocks: int, device: torch.device, *args) -> None:
    service = service_stream.get()
    if service is not None:
        service.launch(kernel, blocks, args)
        return
    import asc.lib.runtime as rt

    if device.type == "npu":
        torch.npu.synchronize(device)
    from qwen3_pyasc.runtime.qwen_replay import current_capture

    capture = current_capture()
    stream = rt.current_stream()
    if capture is None:
        kernel[blocks, stream](*args)
    else:
        capture.launch(kernel, kernel.launcher.options_cls(blocks, stream), args)
    rt.synchronize()
