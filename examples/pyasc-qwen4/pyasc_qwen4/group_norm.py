# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Group-wise RMSNorm for Qwen4's four residual streams."""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .rms import inverse_rms


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _norm(src: asc.GlobalAddress, scale: asc.GlobalAddress, inverse_rms: asc.GlobalAddress, dst: asc.GlobalAddress,
          width: asc.ConstExpr[int], groups: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    inp, weight, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + row * width)
    weight.set_global_buffer(scale + (row % groups) * width)
    inv = asc.GlobalTensor()
    inv.set_global_buffer(inverse_rms)
    out.set_global_buffer(dst + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 10)
    x = buf.get(asc.float32)
    w = x[width:]
    raw = buf.get(asc.bfloat16)[4 * width:]
    asc.data_copy(raw, inp, count=width)
    asc.data_copy(w, weight, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, inv.get_value(row), count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, w, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=width)


def rms_forward(self, x):
    if x.dtype != torch.bfloat16:
        return type(self).forward(self, x)
    width = self.group_size or x.size(-1)
    groups = self.weight.numel() // width
    rows = x.contiguous().view(-1, width)
    inv = inverse_rms(rows, 1.0 / width, self.eps)
    out = torch.empty_like(rows)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    step = 65535 // groups * groups
    for start in range(0, len(rows), step):
        _norm[min(step,
                  len(rows) - start), stream](rows[start:], self.pyasc_scale, inv[start:], out[start:], width, groups)
    return out.view_as(x)


def group_norm(x, scale, eps, *, row_offset=0, logical_rows=None):
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != 8192:
        raise ValueError("Expected four 2048-wide BF16 residual streams on NPU")
    if scale.shape != (8192, ) or scale.device != x.device or scale.dtype != torch.float32:
        raise ValueError("Expected 8192 FP32 scales on the input device")
    rows = x.contiguous().view(-1, 8192)
    inverse = inverse_rms(rows.view(-1, 2048), 1.0 / 2048, eps,
                          logical_rows=4 * logical_rows if logical_rows is not None else None)
    scale = scale.contiguous()
    output = torch.empty_like(rows)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    # Chunk on token boundaries so block zero always sees the first group's scale.
    for start in range(0, len(rows), 16383):
        inp = rows[start:start + 16383]
        _norm[len(inp) * 4, stream](inp, scale, inverse[start * 4:], output[start:], 2048, 4)
    return output.view_as(x)
