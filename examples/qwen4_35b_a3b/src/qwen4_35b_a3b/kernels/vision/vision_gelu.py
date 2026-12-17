# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 GELU for the two Qwen4 vision activation modes."""

import asc
import torch
from asc.runtime import config
from torch.nn import functional as F

from ..runtime.launch import launch


def gelu_table(weight, approximate):
    # Calibrate all BF16 bit patterns once at model installation. The 27 MLPs
    # share one table. No activation from a request enters the native GELU.
    codes = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return F.gelu(codes.to(weight.device), approximate=approximate).view(torch.int16)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _vision_gelu(src: asc.GlobalAddress, table: asc.GlobalAddress, dst: asc.GlobalAddress, size: int):
    inp, weights, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    weights.set_global_buffer(table)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (155648 B = 152 KiB; full 65536-entry BF16 LUT = 131072 B):
    #   i16 lut[0..65536) + raw(2048) + result(2048); fp32 values[34816:] (2048); i32 offsets[36864:] (2048).
    # +32768 maps signed int16 [-32768..32767] to LUT index [0..65535]; *2 converts index to 2-byte gather offset.
    pipe.init_buffer(buf, 155648)
    lut = buf.get(asc.int16)
    raw, result = lut[65536:], lut[67584:]
    values = buf.get(asc.float32)[34816:]
    offsets = buf.get(asc.int32)[36864:]
    asc.data_copy(lut, weights, count=65536)
    for tile in asc.range(asc.get_block_idx(), size.ceildiv(2048), asc.get_block_num()):
        start = tile * 2048
        count = (size - start).min(2048)
        asc.data_copy(raw, inp[start:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(values, values, 32768.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(values, values, 2.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(offsets, values, asc.RoundMode.CAST_RINT, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(result, lut, offsets.reinterpret_cast(asc.uint32), 0, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out[start:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def vision_gelu(self, x):
    x = x.contiguous()
    if x.dtype != torch.bfloat16 or x.numel() % 16:
        return type(self).forward(self, x)
    output = torch.empty_like(x)
    flat = x.view(torch.int16).view(-1)
    out = output.view(torch.int16).view(-1)
    # PyAsc device pointers take signed int32 element offsets.
    for start in range(0, flat.numel(), 1 << 30):
        part = flat[start:start + (1 << 30)]
        launch(_vision_gelu, min(56, (part.numel() + 2047) // 2048), (part, self.pyasc_table, out[start:]), (),
               dimensions=(part.numel(), ))
    return output
