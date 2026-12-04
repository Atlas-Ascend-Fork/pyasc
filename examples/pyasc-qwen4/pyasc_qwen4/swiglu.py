# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 SwiGLU for Qwen4's 512-wide shared and routed experts."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _swiglu(gate: asc.GlobalAddress, up: asc.GlobalAddress, output: asc.GlobalAddress, row_stride: asc.ConstExpr[int],
            width: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    g, u, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    g.set_global_buffer(gate + row * row_stride)
    u.set_global_buffer(up + row * row_stride)
    out.set_global_buffer(output + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 16)
    x = buf.get(asc.float32)
    y = x[width:]
    tmp = x[2 * width:]
    raw = buf.get(asc.bfloat16)[6 * width:]
    asc.data_copy(raw, g, count=width)
    asc.data_copy(raw[width:], u, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.cast(y, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(tmp, x, -1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(tmp, tmp, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(tmp, tmp, 1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, tmp, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Match the two BF16 rounding points in F.silu(gate) * up.
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, y, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=width)


def swiglu(gate, up):
    if gate.dtype != torch.bfloat16 or gate.device.type != "npu" or gate.ndim != 2 or gate.size(1) != 512:
        raise ValueError("Expected a BF16 NPU matrix with 512 columns")
    if up.device != gate.device or up.dtype != gate.dtype or up.shape != gate.shape:
        raise ValueError("gate and up must have the same shape, device and dtype")
    # Projections may be separate matrices or two column slices of a packed matrix.
    if gate.stride() != up.stride() or gate.stride(1) != 1 or gate.stride(0) not in (512, 1024):
        gate, up = gate.contiguous(), up.contiguous()
    output = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    stream = ctypes.c_void_p(torch.npu.current_stream(gate.device).npu_stream)
    for start in range(0, len(gate), 65535):
        end = min(start + 65535, len(gate))
        _swiglu[end - start, stream](gate[start:end], up[start:end], output[start:end], gate.stride(0), 512)
    return output
