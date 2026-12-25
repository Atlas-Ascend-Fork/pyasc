# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Convert aligned activations into contiguous 16-row tiles consumed by L0A."""

import ctypes
import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_zz_kernel(x: asc.GlobalAddress, y: asc.GlobalAddress, m: int, k: int, nz: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row = job // (k // 256) * 16
    col = job % (k // 256) * 256
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x)
    # ZZ output [M/16, K/16, 16, 16]: (row/16)*16*k + (col/16)*256 = row*k + col*16.
    dst.set_global_buffer(y + row * k + col * 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB: 8192 B = 16 * 256 = 4096 bf16 (sixteen 16x16 fractals).
    pipe.init_buffer(buf, 8192)
    raw = buf.get(asc.bfloat16)
    if nz:
        # Full-NZ [K/16, M, 16]: 16 K16 stripes, 16 blocks (16 rows x 32 B) each, src_stride=m-16.
        asc.data_copy(raw, src[col * m + row * 16:], asc.DataCopyParams(16, 16, m - 16, 0))
    else:
        # ND: 16 stripes of 16 rows x 1 block (32 B = 16 bf16), src_stride=(k-16)/16; 256 bf16/fractal.
        for stripe in asc.static_range(16):
            asc.data_copy(raw[stripe * 256:], src[row * k + col + stripe * 16:],
                          asc.DataCopyParams(16, 1, (k - 16) // 16, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(dst, raw, count=4096)


def pack_zz(x, nz):
    m, k = x.shape
    if m % 16 or k % 256:
        raise ValueError("Cube packing requires 16-row and 256-channel alignment")
    y = torch.empty_like(x)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    pack_zz_kernel[(m // 16) * (k // 256), stream](x, y, m, k, nz)
    return y
