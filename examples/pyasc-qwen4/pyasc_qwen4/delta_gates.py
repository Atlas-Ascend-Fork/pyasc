# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 log-decay and BF16 update gate for Qwen4's 32 DeltaNet value heads."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def delta_gates32(a: asc.GlobalAddress, b: asc.GlobalAddress, bias: asc.GlobalAddress, rate: asc.GlobalAddress,
                  decay: asc.GlobalAddress, beta: asc.GlobalAddress, first: int):
    offset = (first + asc.get_block_idx()) * 32
    aa, bb, bias_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    rate_gm, gg, update = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    aa.set_global_buffer(a + offset)
    bb.set_global_buffer(b + offset)
    bias_gm.set_global_buffer(bias)
    rate_gm.set_global_buffer(rate)
    gg.set_global_buffer(decay + offset)
    update.set_global_buffer(beta + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1536)
    x = buf.get(asc.float32)
    exp_x, u, ratio, soft, bias_ub, rate_ub, z, ones = (x[32:], x[64:], x[96:], x[128:], x[160:], x[192:], x[224:],
                                                        x[256:])
    raw = buf.get(asc.bfloat16)[640:]
    asc.data_copy(raw, aa, count=32)
    asc.data_copy(raw[32:], bb, count=32)
    asc.data_copy(bias_ub, bias_gm, count=32)
    asc.data_copy(rate_ub, rate_gm, count=32)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=32)
    asc.cast(z, raw[32:], asc.RoundMode.CAST_NONE, count=32)
    asc.duplicate(ones, 1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(x, x, bias_ub, count=32)
    asc.muls(z, z, -1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mins(exp_x, x, 20.0, count=32)
    asc.exp(z, z, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(exp_x, exp_x, count=32)
    asc.adds(z, z, 1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(z, ones, z, count=32)
    asc.adds(u, exp_x, 1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, z, asc.RoundMode.CAST_RINT, count=32)
    asc.adds(ratio, u, -1.0, count=32)
    asc.ln(soft, u, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # log1p(e) compensates the rounding of 1 + e, with e itself as the
    # small-value limit. Above the default softplus threshold the result is x.
    asc.div(ratio, exp_x, ratio, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(soft, soft, ratio, count=32)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for head in asc.range(32):
        if x.get_value(head) > 20.0:
            soft.set_value(head, x.get_value(head))
        elif u.get_value(head) == 1.0:
            soft.set_value(head, exp_x.get_value(head))
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.mul(soft, soft, rate_ub, count=32)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(gg, soft, count=32)
    asc.data_copy(update, raw, count=32)


def delta_gates(a, b, bias, negative_rate):
    if (a.shape != b.shape or a.shape[-1] != 32 or bias.shape != (32, ) or negative_rate.shape != (32, )
            or a.device.type != "npu" or a.dtype != torch.bfloat16 or b.dtype != a.dtype or bias.dtype != torch.float32
            or negative_rate.dtype != torch.float32 or any(t.device != a.device for t in (b, bias, negative_rate))):
        raise ValueError("Expected 32-head BF16 projections and FP32 parameters on the same NPU")
    a, b = a.contiguous(), b.contiguous()
    bias, negative_rate = bias.contiguous(), negative_rate.contiguous()
    g, beta = torch.empty_like(a, dtype=torch.float32), torch.empty_like(b)
    rows = a.numel() // 32
    stream = ctypes.c_void_p(torch.npu.current_stream(a.device).npu_stream)
    for first in range(0, rows, 65535):
        delta_gates32[min(rows - first, 65535), stream](a, b, bias, negative_rate, g, beta, first)
    return g, beta
