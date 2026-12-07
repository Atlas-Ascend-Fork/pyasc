# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fuse gated RMS normalization over each 128-wide DeltaNet value head."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _normalize_gate(
    x: asc.GlobalAddress,
    gate: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    dst: asc.GlobalAddress,
    gate_stride: asc.ConstExpr[int],
    eps: asc.ConstExpr[float],
):
    row = asc.get_block_idx()
    src, z, wgt, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + row * 128)
    z.set_global_buffer(gate + (row // 32) * gate_stride + (row % 32) * 128)
    wgt.set_global_buffer(weight)
    out.set_global_buffer(dst + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 4096)
    val = buf.get(asc.float32)
    g = val[128:]
    w = val[256:]
    work = val[384:]
    total = val[512:]
    tmp = val[544:]
    raw = buf.get(asc.bfloat16)[1344:]
    asc.data_copy(raw, src, count=128)
    asc.data_copy(raw[128:], z, count=128)
    asc.data_copy(raw[256:], wgt, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(g, raw[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(w, raw[256:], asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, val, val, count=128)
    asc.muls(g, g, -1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(total, work, tmp, count=128)
    asc.exp(g, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(total, total, 1.0 / 128.0, count=1)
    asc.adds(g, g, 1.0, count=128)
    asc.duplicate(work, 1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(total, total, eps, count=1)
    asc.div(g, work, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(total, total, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.muls(val, val, 1.0 / total.get_value(0), count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Round the normalized values and the subsequent learned scaling separately.
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(val, val, w, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(val, val, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=128)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _normalize_heads(x: asc.GlobalAddress, gate: asc.GlobalAddress, weight: asc.GlobalAddress, dst: asc.GlobalAddress,
                     stride: int, first: int, eps: asc.ConstExpr[float]):
    job = first + asc.get_block_idx()
    src, z, wgt, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + job * 2048)
    z.set_global_buffer(gate + job // 2 * stride + job % 2 * 2048)
    wgt.set_global_buffer(weight)
    out.set_global_buffer(dst + job * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 36352)
    val = buf.get(asc.float32)
    g, work, w = val[2048:], val[4096:], val[6144:]
    total, temp = val[6272:], val[6400:]
    raw = buf.get(asc.bfloat16)[13824:]
    asc.data_copy(raw, src, count=2048)
    asc.data_copy(raw[2048:], z, count=2048)
    asc.data_copy(raw[4096:], wgt, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=2048)
    asc.cast(g, raw[2048:], asc.RoundMode.CAST_NONE, count=2048)
    asc.cast(w, raw[4096:], asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, val, val, count=2048)
    asc.muls(g, g, -1., count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for head in asc.static_range(16):
        asc.reduce_sum(total[head * 8:], work[head * 128:], temp[head * 32:], count=128)
    asc.exp(g, g, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(total, total, 1. / 128., count=128)
    asc.adds(g, g, 1., count=2048)
    asc.duplicate(work, 1., count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(total, total, eps, count=128)
    asc.div(g, work, g, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(total, total, count=128)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for head in asc.static_range(16):
        asc.muls(val[head * 128:], val[head * 128:], 1. / total.get_value(head * 8), count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for half in asc.static_range(2):
        asc.mul(val[half * 64:], val[half * 64:], w[half * 64:], mask=64, repeat_times=16,
                repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(val, val, g, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=2048)


def gated_norm(x, gate, weight, eps):
    x = x.view(-1, 4096)
    gate = gate.view(-1, 4096)
    output = torch.empty_like(x)
    if len(x) >= 64:
        for first in range(0, len(x) * 2, 65535):
            launch(_normalize_heads, min(65535,
                                         len(x) * 2 - first), (x, gate, weight, output), (eps, ),
                   dimensions=(gate.stride(0), first))
        return output
    if 0 < len(x) <= 2047:
        launch(_normalize_gate, len(x) * 32, (x, gate, weight, output), (gate.stride(0), eps))
        return output
    for start in range(0, len(x), 2047):
        stop = min(start + 2047, len(x))
        launch(_normalize_gate, (stop - start) * 32, (x[start:stop], gate[start:stop], weight, output[start:stop]),
               (gate.stride(0), eps))
    return output
