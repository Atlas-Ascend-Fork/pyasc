# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Dense additive BF16 attention mask from the QSA indexer's selected KV slots."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def selected_keys(indices: asc.GlobalAddress, dest: asc.GlobalAddress, choices: int, tiles: int, start: int,
                  width: asc.ConstExpr[int]):
    job = start + asc.get_block_idx()
    row = job // tiles
    base = job % tiles * width
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(indices + row * choices)
    out.set_global_buffer(dest + job * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 2)
    mask = buf.get(asc.int16)
    # BF16 bit pattern of torch.finfo(torch.bfloat16).min is 0xff7f.
    asc.duplicate(mask, -129, count=width)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(choices):
        col = src.get_value(i) - base
        if col >= 0 and col < width:
            mask.set_value(col, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(out, mask, count=width)


def additive_mask(indices, length):
    indices = indices.contiguous()
    *shape, choices = indices.shape
    width = min(4096, max(16, (length + 15) // 16 * 16))
    tiles = (length + width - 1) // width
    mask = indices.new_empty((*shape, tiles * width), dtype=torch.bfloat16)
    jobs = mask.numel() // width
    stream = ctypes.c_void_p(torch.npu.current_stream(indices.device).npu_stream)
    for start in range(0, jobs, 65535):
        selected_keys[min(jobs - start, 65535), stream](indices, mask.view(torch.int16), choices, tiles, start, width)
    mask = mask[..., :length]
    return mask.unsqueeze(1) if mask.ndim == 3 else mask
