# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 SwiGLU on packed gate/up rows produced by the Qwen3 MLP."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def swiglu_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, width: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                  packed: asc.ConstExpr[bool] = False, half_length: int = 0, first_block: int = 0):
    block = asc.get_block_idx() + first_block
    row = block // (width // tile)
    col = block % (width // tile) * tile
    gate = asc.GlobalTensor()
    up = asc.GlobalTensor()
    result = asc.GlobalTensor()
    if packed:
        gate.set_global_buffer(src + block * tile)
        up.set_global_buffer(src + half_length + block * tile)
        result.set_global_buffer(dst + block * tile)
    else:
        gate.set_global_buffer(src + row * 2 * width + col)
        up.set_global_buffer(src + row * 2 * width + width + col)
        result.set_global_buffer(dst + row * width + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 16)
    x = buf.get(asc.float32)
    y = x[tile:]
    work = x[tile * 2:]
    raw = buf.get(gate.dtype)[tile * 6:]
    asc.data_copy(raw, gate, count=tile)
    asc.data_copy(raw[tile:], up, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.cast(y, raw[tile:], asc.RoundMode.CAST_NONE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(work, x, -1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(work, work, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(work, work, 1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, work, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, y, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(result, raw, count=tile)


def fused_swiglu(x, *, packed=False):
    width = 12288
    if x.dtype != torch.bfloat16 or x.device.type != "npu" or x.shape[-1] != 2 * width:
        raise ValueError("Expected packed BF16 Qwen3-8B gate/up activations on NPU")
    rows = x.contiguous().view(-1, 2 * width)
    output = x.new_empty((*x.shape[:-1], width))
    # With 32 or more rows there are enough blocks for full-row vector tiles.
    tile = 6144 if rows.shape[0] < 32 else width
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if packed:
        # Physical NZ order stores the complete gate matrix before the up matrix.
        # Applying the elementwise function in storage order preserves NZ.
        elements = rows.shape[0] * width
        blocks = elements // tile
        for start in range(0, blocks, 65535):
            swiglu_kernel[min(65535, blocks - start), stream](rows, output, width, tile, True, elements, start)
        return output
    rows_per_launch = 65535 // (width // tile)
    for src, dst in zip(rows.split(rows_per_launch), output.view(-1, width).split(rows_per_launch)):
        if src.shape[0]:
            swiglu_kernel[src.shape[0] * (width // tile), stream](src, dst, width, tile)
    return output
