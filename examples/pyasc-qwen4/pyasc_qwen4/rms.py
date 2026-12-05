# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 second moment and compensated reciprocal square root for Qwen4 RMS layers."""
import ctypes

import asc
import asc.runtime.config as config
import torch
from .mean_rows import row_sums


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def inverse_rows(hidden: asc.GlobalAddress, dest: asc.GlobalAddress, factor: float, eps: float, start: int,
                 width: asc.ConstExpr[int], bf16: asc.ConstExpr[bool], precomputed: asc.ConstExpr[bool]):
    row = start + asc.get_block_idx()
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    if precomputed:
        src.set_global_buffer(hidden + row * 8)
    else:
        src.set_global_buffer(hidden + row * width)
    out.set_global_buffer(dest + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 10 + 512)
    x = buf.get(asc.float32)
    scratch, scalar, temp = x[width:], x[2 * width:], x[2 * width + 8:]
    raw = buf.get(asc.bfloat16)[4 * width + 32:]
    if precomputed:
        asc.duplicate(temp, src.get_value(0) * factor + eps, count=8)
    else:
        if bf16:
            asc.data_copy(raw, src, count=width)
        else:
            asc.data_copy(x, src, count=width)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        if bf16:
            asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, x, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(scalar, x, shared_tmp_buffer=scratch, count=width)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.duplicate(temp, scalar.get_value(0) * factor + eps, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Rsqrt on 950PR evaluates vector sqrt, then a high-precision division.
    # Correct the hardware quotient using its fused remainder.
    root, one, remainder, minus = scratch, scratch[8:], scratch[16:], scratch[24:]
    asc.sqrt(root, temp, count=8)
    asc.duplicate(one, 1.0, count=8)
    asc.duplicate(remainder, 1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(scalar, one, root, count=8)
    asc.muls(minus, root, -1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(remainder, minus, scalar, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(remainder, remainder, root, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(scalar, scalar, remainder, count=8)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, scalar, count=8)


def inverse_rms(hidden, factor, eps, *, logical_rows=None):
    width = hidden.shape[-1]
    if hidden.dtype not in (torch.float32, torch.bfloat16) or width % 64 or width < 64:
        raise ValueError("Expected aligned FP32 or BF16 RMS rows")
    hidden = hidden.contiguous()
    rows = hidden.numel() // width
    precomputed = width != 128
    if precomputed:
        hidden = row_sums(hidden, logical_rows)
        width = 128
    result = hidden.new_empty((rows, 8), dtype=torch.float32)
    stream = ctypes.c_void_p(torch.npu.current_stream(hidden.device).npu_stream)
    for start in range(0, rows, 65535):
        inverse_rows[min(rows - start, 65535), stream](hidden, result, factor, eps, start, width,
                                                       hidden.dtype == torch.bfloat16, precomputed)
    return result[:, 0].contiguous()


def norm_fp32(self, x):
    grouped = x if self.group_size is None else x.unflatten(-1, (-1, self.group_size))
    inverse = inverse_rms(grouped, 1.0 / grouped.size(-1), self.eps)
    return (grouped * inverse.view(*grouped.shape[:-1], 1)).view_as(x)
