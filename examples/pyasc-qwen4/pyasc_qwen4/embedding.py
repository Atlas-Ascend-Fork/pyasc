# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 embedding lookup shared by the independent and vLLM forwards."""

import ctypes

import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F

# Keep every element index within the device's 32-bit GlobalTensor offset.
MAX_SLAB_ELEMENTS = 1 << 29


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def lookup(table: asc.GlobalAddress, ids: asc.GlobalAddress, output: asc.GlobalAddress, first: int, limit: int,
           width: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    tokens, src, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    tokens.set_global_buffer(ids)
    src.set_global_buffer(table)
    dst.set_global_buffer(output + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 2 + 64)
    local_ids = buf.get(asc.int64)
    data = buf.get(asc.int16)[32:]
    asc.data_copy(local_ids, tokens[row // 8 * 8:], count=8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    token = local_ids.get_value(row % 8)
    if token >= first and token < limit:
        asc.data_copy(data, src[(token - first) * width:], count=width)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dst, data, count=width)


def embedding(weight, ids):
    """Gather token or n-gram rows. IDs outside the table map to zero."""
    if weight.ndim != 2 or weight.size(1) not in (128, 2048) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 embedding table of width 128 or 2048")
    if weight.device.type != "npu" or ids.device != weight.device or not weight.is_contiguous():
        raise ValueError("Expected contiguous weights and token IDs on the same NPU")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32 or int64 token IDs")
    count = ids.numel()
    flat = F.pad(ids.reshape(-1).long(), (0, -count % 8)).contiguous()
    vocab, width = weight.shape
    out = weight.new_zeros((count, width))
    slab_rows = MAX_SLAB_ELEMENTS // width
    # The same immutable IDs and output storage are used by every slab.
    # Each valid token is written exactly once, directly to its final row.
    producer = torch.npu.current_stream(weight.device)
    producer.synchronize()
    stream = ctypes.c_void_p(producer.npu_stream)
    for first in range(0, vocab, slab_rows):
        limit = min(first + slab_rows, vocab)
        slab = weight[first:limit].view(torch.int16)
        for start in range(0, count, 65528):
            rows = min(count - start, 65528)
            lookup[rows, stream](slab, flat[start:], out[start:].view(torch.int16), first, limit, width)
    return out.view(*ids.shape, width)
