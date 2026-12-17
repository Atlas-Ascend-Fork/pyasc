# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pack token-major BF16 rows into 64-channel panels for GM-to-L0 loads."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def rows_to_panels(x: asc.GlobalAddress, y: asc.GlobalAddress, rows: int, width: asc.ConstExpr[int],
                   span: asc.ConstExpr[int], first: int):
    job = asc.get_block_idx() + first
    row = job // (width // span) * 16
    col = job % (width // span) * span
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + row * width + col)
    dst.set_global_buffer(y + col * rows + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16 * span * 4)
    tile = buf.get(asc.bfloat16)
    panels = tile[16 * span:]
    asc.data_copy(tile, src, asc.DataCopyParams(16, span // 16, (width - span) // 16, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # Copy 16-bit lanes without changing any BF16 bits.
    src_bits = tile.reinterpret_cast(asc.float16)
    dst_bits = panels.reinterpret_cast(asc.float16)
    order = asc.CopyRepeatParams(dst_stride=16, src_stride=1, dst_repeat_size=1, src_repeat_size=span // 16)
    for stripe in asc.static_range(span // 128):
        asc.copy(dst_bits[stripe * 2048:], src_bits[stripe * 128:], 128, 16, order)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, panels, asc.DataCopyParams(span // 64, 64, 0, (rows - 16) * 4))


def pack_activation_panels(x):
    rows, width = x.shape
    span = 512
    if rows % 16 or width % span or rows > 16384 or not x.is_contiguous():
        raise ValueError("Expected contiguous complete row and channel tiles")
    out = torch.empty_like(x)
    jobs = rows // 16 * (width // span)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    for first in range(0, jobs, 65535):
        rows_to_panels[min(65535, jobs - first), stream](x, out, rows, width, span, first)
    return out
