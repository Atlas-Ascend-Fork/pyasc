# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pack an [output, input] BF16 checkpoint into output panels using DMA."""

import ctypes
import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_weight_kernel(source: asc.GlobalAddress, target: asc.GlobalAddress, n: int, k: int, panel: int):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source)
    dst.set_global_buffer(target)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB: 8192 B = 16 * 256 = 4096 bf16 (one 16-row x 256-col tile).
    pipe.init_buffer(buf, 8192)
    block = buf.get(asc.bfloat16)
    for job in asc.range(asc.get_block_idx(), (n // 16) * (k // 256), asc.get_block_num()):
        row = job // (k // 256) * 16
        col = job % (k // 256) * 256
        # Load 16 rows x 16 blocks (256 bf16 = 512 B), src_stride=(k-256)/16 32-B blocks.
        asc.data_copy(block, src[row * k + col:], asc.DataCopyParams(16, 16, (k - 256) // 16, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        # Panel layout [N/panel, K/16, panel, 16]: each stripe stores 16 rows x 1 block, src_stride=15 (16-1).
        offset = row // panel * panel * k + col * panel + row % panel * 16
        for stripe in asc.static_range(16):
            asc.data_copy(dst[offset + stripe * 16 * panel:], block[stripe * 16:], asc.DataCopyParams(16, 1, 15, 0))
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def pack_weight(weight, panel):
    n, k = weight.shape
    panel = panel or n
    if n % panel or panel % 16 or k % 256 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("Expected aligned contiguous Qwen3-8B BF16 weights")
    packed = torch.empty_like(weight)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Cap grid at 400 AIV blocks (persistent loop over 16x256 tiles).
    pack_weight_kernel[min(400, n // 16 * (k // 256)), stream](weight, packed, n, k, panel)
    return packed
