# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    # Panel output [K/64, M/16, 4, 16, 16]: 16 rows x 64 bf16 = 1024 elems (row * 64 for 16-aligned row).
    dst.set_global_buffer(y + col * rows + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB (16*span*4 B): tile bf16 [0, 32*span) B, panels bf16 [32*span, 64*span) B.
    pipe.init_buffer(buf, 16 * span * 4)
    tile = buf.get(asc.bfloat16)
    panels = tile[16 * span:]
    # 16 rows, span/16 blocks (32 B = 16 bf16) each, src_stride=(width-span)/16 blocks.
    asc.data_copy(tile, src, asc.DataCopyParams(16, span // 16, (width - span) // 16, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # Copy 16-bit lanes without changing any BF16 bits.
    src_bits = tile.reinterpret_cast(asc.float16)
    dst_bits = panels.reinterpret_cast(asc.float16)
    # CopyRepeatParams (32-B blocks): dst_stride=16 (one 16x16 fractal), src_repeat_size=span/16 (one row).
    # Per stripe (128 cols = two K64 panels = 2048 elems): mask=128 fp16, repeat_time=16 rows.
    order = asc.CopyRepeatParams(dst_stride=16, src_stride=1, dst_repeat_size=1, src_repeat_size=span // 16)
    for stripe in asc.static_range(span // 128):
        asc.copy(dst_bits[stripe * 2048:], src_bits[stripe * 128:], 128, 16, order)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    # span/64 K64 panels of 64 32-B blocks (16x64 bf16); dst_stride=(rows-16)*4 blocks between panels.
    asc.data_copy(dst, panels, asc.DataCopyParams(span // 64, 64, 0, (rows - 16) * 4))


def pack_activation_panels(x):
    rows, width = x.shape
    span = 512
    # rows <= 16384 keeps uint16 dst_stride = (rows - 16) * 4 <= 65472 (<= 65535).
    if rows % 16 or width % span or rows > 16384 or not x.is_contiguous():
        raise ValueError("Expected contiguous complete row and channel tiles")
    out = torch.empty_like(x)
    jobs = rows // 16 * (width // span)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Cap each launch at the 65535-block (uint16) grid limit.
    for first in range(0, jobs, 65535):
        rows_to_panels[min(65535, jobs - first), stream](x, out, rows, width, span, first)
    return out
