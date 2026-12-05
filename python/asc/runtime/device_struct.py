# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Typed device storage for immutable packed JIT struct arguments."""

from ..language.core.struct import Struct


class DeviceStruct:
    """Pack a host Struct once and keep its typed data on the NPU for repeated launches.

    Graph capture records the device pointer. Keep this snapshot alive through the last replay.
    """

    def __init__(self, value: Struct, device):
        import torch

        if not isinstance(value, Struct):
            raise TypeError("Expected a PyAsc struct")
        if torch.device(device).type != "npu":
            raise ValueError("DeviceStruct requires an NPU")
        self.struct_type = type(value)
        host = torch.frombuffer(bytearray(value.pack()), dtype=torch.uint8)
        self.storage = host.to(device)
