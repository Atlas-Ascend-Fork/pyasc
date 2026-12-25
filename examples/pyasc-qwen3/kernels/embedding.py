# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Token embedding lookup adapted from the Qwen3.5 PyAsc example."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def lookup(table: asc.GlobalAddress, ids: asc.GlobalAddress, output: asc.GlobalAddress, vocab: int,
           width: asc.ConstExpr[int] = 4096):
    row = asc.get_block_idx()
    tokens = asc.GlobalTensor()
    tokens.set_global_buffer(ids)
    token = tokens.get_value(row)
    src = asc.GlobalTensor()
    dst = asc.GlobalTensor()
    src.set_global_buffer(table)
    dst.set_global_buffer(output + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2 * width B): one BF16 row copied via raw int16 (2 B/elem; width=4096 -> 8192 B).
    pipe.init_buffer(buf, 2 * width)
    data = buf.get(asc.int16)
    if token >= 0 and token < vocab:
        asc.data_copy(data, src[token * width:], count=width)
        # Sync MTE2 -> V on HardEvent ID 0.
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    else:
        asc.duplicate(data, 0, count=width)
    # Sync V -> MTE3 on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, data, count=width)


def embedding(weight, ids):
    """Gather packed or batched IDs. Padding IDs outside the table map to zero."""
    # Supported hidden_size: 1024 (Qwen3-0.6B draft), 4096 (Qwen3-8B target).
    if weight.ndim != 2 or weight.size(1) not in (1024, 4096) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 embedding weights with width 1024 or 4096")
    if weight.device.type != "npu" or ids.device != weight.device or not weight.is_contiguous():
        raise ValueError("Expected contiguous weights and token IDs on the same NPU")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32 or int64 token IDs")
    width = weight.size(1)
    flat = ids.reshape(-1).contiguous()
    out = weight.new_empty((flat.numel(), width))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Chunk launches to Ascend's 16-bit max grid blockDim (65535).
    for start in range(0, flat.numel(), 65535):
        batch = flat[start:start + 65535]
        lookup[batch.numel(), stream](weight.view(torch.int16), batch, out[start:].view(torch.int16), weight.size(0),
                                      width)
    return out.view(*ids.shape, width)
