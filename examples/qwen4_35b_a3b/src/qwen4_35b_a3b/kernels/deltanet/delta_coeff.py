# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 decay and BF16 update gates for the 32 Gated DeltaNet value heads."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _coefficients(a: asc.GlobalAddress, b: asc.GlobalAddress, bias: asc.GlobalAddress, rate: asc.GlobalAddress,
                  decay: asc.GlobalAddress, beta: asc.GlobalAddress, stride: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    ga, gb, dt, rates = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    out, update = asc.GlobalTensor(), asc.GlobalTensor()
    ga.set_global_buffer(a + row * stride)
    gb.set_global_buffer(b + row * stride)
    dt.set_global_buffer(bias)
    rates.set_global_buffer(rate)
    out.set_global_buffer(decay + row * 32)
    update.set_global_buffer(beta + row * 32)

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 3072)
    x = buf.get(asc.float32)
    exponent, u, compensation, scale = x[64:], x[128:], x[192:], x[256:]
    bias32, sigmoid, one = x[320:], x[384:], x[448:]
    a16 = buf.get(asc.bfloat16)[1024:]
    b16, bias16 = a16[32:], a16[64:]
    linear = buf.get(asc.uint8)[2560:]
    tiny = linear[32:]

    asc.data_copy(a16, ga, count=32)
    asc.data_copy(b16, gb, count=32)
    asc.data_copy(bias16, dt, count=32)
    asc.data_copy(scale, rates, count=32)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # The vector comparisons consume 64 lanes. Only the first 32 are written out.
    asc.duplicate(x, 0.0, count=64)
    asc.duplicate(bias32, 0.0, count=64)
    asc.cast(sigmoid, b16, asc.RoundMode.CAST_NONE, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, a16, asc.RoundMode.CAST_NONE, count=32)
    asc.cast(bias32, bias16, asc.RoundMode.CAST_NONE, count=32)
    asc.duplicate(compensation, 20.0, count=64)
    asc.duplicate(one, 1.0, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(x, x, bias32, count=64)
    asc.muls(sigmoid, sigmoid, -1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(linear, x, compensation, asc.CMPMODE.GT, count=64)
    asc.exp(sigmoid, sigmoid, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(compensation, 0.0, count=64)
    asc.adds(sigmoid, sigmoid, 1.0, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(exponent, linear, compensation, x, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=64)
    asc.div(sigmoid, one, sigmoid, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(exponent, exponent, count=64)
    asc.cast(b16, sigmoid, asc.RoundMode.CAST_RINT, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    # Match the device softplus: log1p(e) compensates the rounding in u = 1 + e.
    asc.adds(u, exponent, 1.0, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(tiny, u, one, asc.CMPMODE.EQ, count=64)
    asc.adds(compensation, u, -1.0, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.ln(u, u, count=64)
    asc.div(compensation, exponent, compensation, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(u, u, compensation, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(u, tiny, exponent, u, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(u, linear, x, u, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(u, u, scale, count=32)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, u, count=32)
    asc.data_copy(update, b16, count=32)


def coefficients(a, b, bias, rate):
    """Read either separate prefill projections or adjacent packed decode views."""
    if a.size(1) == 1 and a.size(0) <= 65535:
        decay = rate.new_empty(a.shape)
        beta = b.new_empty(b.shape)
        launch(_coefficients, a.size(0), (a, b, bias, rate, decay, beta), (a.stride(0), ))
        return decay, beta
    a_rows, b_rows = a.view(-1, 32), b.view(-1, 32)
    decay = rate.new_empty(a_rows.shape)
    beta = b.new_empty(b_rows.shape)
    for start in range(0, len(a_rows), 65535):
        stop = min(start + 65535, len(a_rows))
        launch(_coefficients, stop - start,
               (a_rows[start:stop], b_rows[start:stop], bias, rate, decay[start:stop], beta[start:stop]),
               (a_rows.stride(0), ))
    return decay.view_as(a), beta.view_as(b)
