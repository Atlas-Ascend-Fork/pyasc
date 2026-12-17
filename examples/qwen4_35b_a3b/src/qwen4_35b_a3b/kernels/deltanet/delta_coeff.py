# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    # UB layout (3072 B; 32 heads padded to 64 lanes for vector compare):
    #   fp32 x/exponent/u/compensation/scale/bias32/sigmoid/one (8x64 = 2048 B), bf16[1024:] a16/b16/bias16,
    #   u8[2560:] linear/tiny bitmasks (2x32 B).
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


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _coefficients_batched(a: asc.GlobalAddress, b: asc.GlobalAddress, bias: asc.GlobalAddress, rate: asc.GlobalAddress,
                          decay: asc.GlobalAddress, beta: asc.GlobalAddress, rows: int, stride: asc.ConstExpr[int]):
    ga, gb, dt, rates = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    out, update = asc.GlobalTensor(), asc.GlobalTensor()
    dt.set_global_buffer(bias)
    rates.set_global_buffer(rate)

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (61440 B = 60 KiB; 32-token tile x 32 heads = 1024 elems):
    #   [0..41216 B)     fp32 (10304 elems): x/exp_v/u/comp/sig/one/twenty/zero (8x1024), scale(32), bias32(32),
    #                                        ping-pong out_u(2x1024)
    #   [41216..53568 B) bf16[20608..]: ping-pong a16/b16/out_b (3x2048), bias16(32)
    #   [53568..53824 B) u8[(20608+6176)*2..]: linear(128 B = 1024b softplus threshold>20 mask), tiny(128 B).
    pipe.init_buffer(buf, 61440)
    x = buf.get(asc.float32)
    exp_v = x[1024:]
    u = exp_v[1024:]
    comp = u[1024:]
    sig = comp[1024:]
    one = sig[1024:]
    twenty = one[1024:]
    zero = twenty[1024:]
    scale = zero[1024:]
    bias32 = scale[32:]
    out_u = bias32[32:]
    a16 = buf.get(asc.bfloat16)[20608:]
    b16 = a16[2048:]
    out_b = b16[2048:]
    bias16 = out_b[2048:]
    linear = buf.get(asc.uint8)[(20608 + 6176) * 2:]
    tiny = linear[128:]

    asc.data_copy(bias16, dt, count=32)
    asc.data_copy(scale, rates, count=32)
    asc.duplicate(one, 1.0, count=1024)
    asc.duplicate(twenty, 20.0, count=1024)
    asc.duplicate(zero, 0.0, count=1024)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)
    asc.cast(bias32, bias16, asc.RoundMode.CAST_NONE, count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    jobs = rows.ceildiv(32)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (jobs - bid).ceildiv(bnum) if jobs > bid else bid * 0
    for it in asc.range(n_it):
        job = bid + it * bnum
        bank = it % 2
        bo = bank * 1024
        r0 = job * 32
        nr = (rows - r0).min(32)
        cnt = nr * 32
        cnt64 = cnt.ceildiv(64) * 64
        ga.set_global_buffer(a + r0 * stride)
        gb.set_global_buffer(b + r0 * stride)
        out.set_global_buffer(decay + r0 * 32)
        update.set_global_buffer(beta + r0 * 32)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        if stride == 32:
            asc.data_copy(a16[bo:], ga, count=cnt)
            asc.data_copy(b16[bo:], gb, count=cnt)
        else:
            params = asc.DataCopyParams(nr.cast(asc.uint16), 2, (stride - 32) // 16, 0)
            asc.data_copy(a16[bo:], ga, params)
            asc.data_copy(b16[bo:], gb, params)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        if cnt < cnt64:
            asc.duplicate(x[cnt:], 0.0, count=cnt64 - cnt)
        asc.cast(x, a16[bo:], asc.RoundMode.CAST_NONE, count=cnt)
        asc.cast(sig, b16[bo:], asc.RoundMode.CAST_NONE, count=cnt)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, bias32, mask=32, repeat_times=nr, repeat_params=asc.BinaryRepeatParams(1, 1, 1, 4, 4, 0))
        asc.muls(sig, sig, -1.0, count=cnt)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.compare(linear, x, twenty, asc.CMPMODE.GT, count=cnt64)
        asc.exp(sig, sig, count=cnt)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(sig, sig, 1.0, count=cnt)
        asc.select(exp_v, linear, zero, x, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(sig, one, sig, count=cnt)
        asc.exp(exp_v, exp_v, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(u, exp_v, 1.0, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.compare(tiny, u, one, asc.CMPMODE.EQ, count=cnt64)
        asc.adds(comp, u, -1.0, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.ln(u, u, count=cnt64)
        asc.div(comp, exp_v, comp, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(u, u, comp, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(u, tiny, exp_v, u, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(u, linear, x, u, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=cnt64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.mul(out_u[bo:], u, scale, mask=32, repeat_times=nr, repeat_params=asc.BinaryRepeatParams(1, 1, 1, 4, 4, 0))
        asc.cast(out_b[bo:], sig, asc.RoundMode.CAST_RINT, count=cnt)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(out, out_u[bo:], count=cnt)
        asc.data_copy(update, out_b[bo:], count=cnt)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def coefficients(a, b, bias, rate):
    """Read either separate prefill projections or adjacent packed decode views."""
    if a.size(1) == 1 and a.size(0) <= 65535:
        decay = rate.new_empty(a.shape)
        beta = b.new_empty(b.shape)
        stride = a.stride(0)
        if (a.size(0) >= 2 and a.stride(-1) == 1 and b.stride(-1) == 1 and b.stride(0) == stride and stride >= 32
                and stride % 16 == 0 and (stride - 32) // 16 <= 65535 and a.size(0) * stride < (1 << 31)):
            jobs = (a.size(0) + 31) // 32
            launch(_coefficients_batched, min(56, jobs), (a, b, bias, rate, decay, beta), (stride, ),
                   dimensions=(a.size(0), ))
        else:
            launch(_coefficients, a.size(0), (a, b, bias, rate, decay, beta), (stride, ))
        return decay, beta
    a_rows, b_rows = a.view(-1, 32), b.view(-1, 32)
    decay = rate.new_empty(a_rows.shape)
    beta = b.new_empty(b_rows.shape)
    stride = a_rows.stride(0)
    if (len(a_rows) >= 2 and a_rows.stride(1) == 1 and b_rows.stride(1) == 1 and b_rows.stride(0) == stride
            and stride >= 32 and stride % 16 == 0 and (stride - 32) // 16 <= 65535
            and len(a_rows) * stride < (1 << 31)):
        jobs = (len(a_rows) + 31) // 32
        launch(_coefficients_batched, min(56, jobs), (a_rows, b_rows, bias, rate, decay, beta), (stride, ),
               dimensions=(len(a_rows), ))
        return decay.view_as(a), beta.view_as(b)
    for start in range(0, len(a_rows), 65535):
        stop = min(start + 65535, len(a_rows))
        launch(_coefficients, stop - start,
               (a_rows[start:stop], b_rows[start:stop], bias, rate, decay[start:stop], beta[start:stop]), (stride, ))
    return decay.view_as(a), beta.view_as(b)
