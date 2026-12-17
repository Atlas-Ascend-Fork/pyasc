# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Device-side packed token gather and scatter for speculative batches."""

import asc
from asc.runtime import config
import torch

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _move(src: asc.GlobalAddress, mapping: asc.GlobalAddress, dst: asc.GlobalAddress, src_pitch: int, dst_pitch: int,
          limit: int, width: asc.ConstExpr[int], scatter: asc.ConstExpr[bool], fp32: asc.ConstExpr[bool],
          integer: asc.ConstExpr[bool]):
    row = asc.get_block_idx()
    ids = asc.GlobalTensor()
    ids.set_global_buffer(mapping)
    index = ids.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # 32B-aligned UB buffer holding one row up to 4 B/elem (max width 8192 = 4-stream HC hidden).
    pipe.init_buffer(buf, (width * 4 + 31) // 32 * 32)
    if index >= 0 and index < limit:
        s, d = asc.GlobalTensor(), asc.GlobalTensor()
        s.set_global_buffer(src + (row if scatter else index) * src_pitch)
        d.set_global_buffer(dst + (index if scatter else row) * dst_pitch)
        dtype = asc.int32 if integer else (asc.float32 if fp32 else asc.bfloat16)
        tmp = buf.get(dtype)
        size = width * (4 if integer or fp32 else 2)
        asc.data_copy_pad(tmp, s, asc.DataCopyExtParams(1, size, 0, 0, 0), asc.DataCopyPadExtParams(dtype=dtype))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy_pad(d, tmp, asc.DataCopyExtParams(1, size, 0, 0, 0))


def map_rows(src, indices, dst=None):
    scatter = dst is not None
    if not scatter:
        dst = src.new_empty((len(indices), *src.shape[1:]))
    if not src[0:1].is_contiguous() or not dst[0:1].is_contiguous():
        raise ValueError("Expected dense inner rows")
    if (src.dtype not in (torch.int32, torch.bfloat16, torch.float32) or src.dtype != dst.dtype
            or src.shape[1:] != dst.shape[1:] or indices.ndim != 1 or not indices.is_contiguous()
            or indices.dtype not in (torch.int32, torch.int64) or src.shape[1:].numel() > 8192
            or (scatter and len(src) != len(indices))):
        raise ValueError("Invalid packed token map")
    width = src.shape[1:].numel()
    limit = len(dst) if scatter else len(src)
    for start in range(0, len(indices), 65535):
        launch(_move, min(len(indices) - start,
                          65535), (src[start:] if scatter else src, indices[start:], dst if scatter else dst[start:]),
               (width, scatter, src.dtype == torch.float32, src.dtype == torch.int32),
               dimensions=(src.stride(0), dst.stride(0), limit))
    return dst
