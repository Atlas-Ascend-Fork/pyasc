# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 visual LayerNorm with an optional BF16 residual addition."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_POSITIVE_INFINITY = float("inf")


@asc.jit
def _mean1152(work, partials, result):
    # Fold the last 128 values into the first 128, then reduce 16 registers.
    # Power-of-two prescaling and a final correction match 950PR LayerNormV4.
    asc.muls(work, work, 1.0 / 1024.0, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(work, work, work[1024:], count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(partials, work, mask=64, repeat_time=16, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(result, partials, partials[32:], count=16)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(result, result, 1024.0 / 1152.0, count=1)


@asc.jit
def _reciprocal_std(variance, inv, scratch, eps: asc.ConstExpr[float]):
    # Correct sqrt(1 / variance) using FP32 fused multiply-add residuals.
    reciprocal, root, term = scratch, scratch[8:], scratch[16:]
    one, half, correction = scratch[24:], scratch[32:], scratch[40:]
    error, negative = scratch[48:], scratch[56:]
    asc.duplicate(one, 1.0, count=8)
    asc.duplicate(half, 0.5, count=8)
    asc.duplicate(correction, 1.5, count=8)
    asc.duplicate(error, 1.0, count=8)
    asc.adds(variance, variance, eps, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(reciprocal, one, variance, count=1)
    asc.muls(negative, variance, -1.0, count=1)
    asc.muls(term, variance, -0.5, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(root, reciprocal, count=1)
    asc.mul_add_dst(error, negative, reciprocal, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(term, term, root, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(correction, term, root, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(inv, root, correction, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(negative, inv, -1.0, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(reciprocal, negative, inv, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(error, variance, reciprocal, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(error, error, inv, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(inv, error, half, count=1)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _vision_norm(src: asc.GlobalAddress, delta: asc.GlobalAddress, weight: asc.GlobalAddress, bias: asc.GlobalAddress,
                 dst: asc.GlobalAddress, residual: asc.GlobalAddress, eps: asc.ConstExpr[float],
                 add_residual: asc.ConstExpr[bool]):
    offset = asc.get_block_idx() * 1152
    x, branch, w, b, out, skip = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                  asc.GlobalTensor(), asc.GlobalTensor())
    x.set_global_buffer(src + offset)
    w.set_global_buffer(weight)
    b.set_global_buffer(bias)
    out.set_global_buffer(dst + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (24064 B; vision hidden_size=1152 = 16 heads x 72): fp32 values/work/gamma/beta(4x1152=4608),
    # partials/mean/inv/variance(4608..4864), bf16 raw/other[9728:] (2x1152 = 4608 B).
    pipe.init_buffer(buf, 24064)
    values = buf.get(asc.float32)
    work, gamma, beta = values[1152:], values[2304:], values[3456:]
    partials, mean, inv, variance = values[4608:], values[4672:], values[4680:], values[4688:]
    raw = buf.get(asc.bfloat16)[9728:]
    other = raw[1152:]
    asc.data_copy(raw, x, count=1152)
    asc.data_copy(gamma, w, count=1152)
    asc.data_copy(beta, b, count=1152)
    if add_residual:
        branch.set_global_buffer(delta + offset)
        skip.set_global_buffer(residual + offset)
        asc.data_copy(other, branch, count=1152)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if add_residual:
        asc.add(raw, raw, other, count=1152)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(skip, raw, count=1152)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=1152)
    asc.cast(work, raw, asc.RoundMode.CAST_NONE, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _mean1152(work, partials, mean)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.adds(values, values, 0.0 - mean.get_value(0), count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, values, values, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _mean1152(work, partials, variance)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _reciprocal_std(variance, inv, partials, eps)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    if variance.get_value(0) == _POSITIVE_INFINITY:
        inv.set_value(0, 0.0)
    asc.muls(values, values, inv.get_value(0), count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(beta, values, gamma, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if add_residual:
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
    asc.cast(raw, beta, asc.RoundMode.CAST_RINT, count=1152)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=1152)


def normalize(module, x, delta=None):
    rows = x.reshape(-1, 1152).contiguous()
    branch = delta.reshape_as(rows).contiguous() if delta is not None else rows
    output = torch.empty_like(rows)
    residual = torch.empty_like(rows) if delta is not None else rows
    for start in range(0, len(rows), 65535):
        part = rows[start:start + 65535]
        launch(_vision_norm, len(part),
               (part, branch[start:], module.pyasc_gamma, module.pyasc_beta, output[start:], residual[start:]),
               (module.eps, delta is not None))
    return residual.view_as(x), output.view_as(x)


def norm_forward(self, x):
    return normalize(self, x)[1]
