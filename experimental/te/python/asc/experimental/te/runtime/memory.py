# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU staging that preserves the strides carried by an implicit tensor argument."""

import ctypes

import numpy as np

from asc.lib import runtime as rt
from asc.runtime.memory_handle import MemoryHandle


class StridedArrayHandle(MemoryHandle):
    """Stage only a view's address span; copy results back only to its elements.

    Gaps are initialized locally rather than read from unrelated host storage.
    A negative-stride view points inside the device allocation, so freeing and
    copying always use the retained allocation base, never the shifted pointer.
    """

    def __init__(self, array):
        self.array = array

    def copy_to_device(self):
        low = high = 0
        for extent, stride in zip(self.array.shape, self.array.strides):
            distance = (extent - 1) * stride
            low += min(0, distance)
            high += max(0, distance)
        self.storage = np.zeros(high - low + self.array.dtype.itemsize, dtype=np.uint8)
        self.view = np.ndarray(self.array.shape, dtype=self.array.dtype, buffer=self.storage, offset=-low,
                               strides=self.array.strides)
        self.view[...] = self.array
        self.handle = rt.copy_data_to_device(self.storage.ctypes.data_as(ctypes.c_void_p), self.storage.nbytes)
        return int(self.handle.value) - low

    def copy_from_device(self):
        if self.array.flags.writeable:
            rt.copy_data_from_device(self.storage.ctypes.data_as(ctypes.c_void_p), self.handle, self.storage.nbytes)
            self.array[...] = self.view

    def release_memory(self):
        rt.free(self.handle)


def tensor_launch_buffer(buffer):
    """Keep contiguous CPU and NPU tensors on the existing launcher fast path."""
    if isinstance(buffer, np.ndarray):
        if not buffer.flags.c_contiguous or not buffer.flags.writeable:
            return StridedArrayHandle(buffer)
        return buffer
    try:
        import torch
        if isinstance(buffer, torch.Tensor) and buffer.is_cpu and not buffer.is_contiguous():
            # Reinterpret equal-width elements so bfloat16 needs no NumPy dtype
            # support and copying never rounds or converts the tensor's values.
            storage_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[buffer.element_size()]
            return StridedArrayHandle(buffer.detach().view(storage_dtype).numpy())
    except ModuleNotFoundError:
        pass
    return buffer
