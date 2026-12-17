# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Whole-vector Gemma RMSNorm and embedding residual for the Qwen4 draft."""

import asc
from asc.runtime import config
import torch

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _norm(src: asc.GlobalAddress, weight: asc.GlobalAddress, dst: asc.GlobalAddress, width: asc.ConstExpr[int],
          eps: asc.ConstExpr[float]):
    row = asc.get_block_idx()
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src + row * width)
    w.set_global_buffer(weight)
    y.set_global_buffer(dst + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (width*14 + 4096 B): values/scale/work (3*width fp32 = 12*width B),
    # sums (1024 fp32 = 4096 B reduction scratch), raw at bf16[6*width+2048..] (width bf16 = 2*width B).
    pipe.init_buffer(buf, width * 14 + 4096)
    values = buf.get(asc.float32)
    scale, work, sums = values[width:], values[2 * width:], values[3 * width:]
    raw = buf.get(asc.bfloat16)[6 * width + 2048:]
    asc.data_copy(raw, x, count=width)
    asc.data_copy(scale, w, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(work, values, values, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(sums, work, sums[8:], count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(sums, sums, 1.0 / width, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(sums, sums, eps, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(sums, sums, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.muls(values, values, 1.0 / sums.get_value(0), count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(values, values, scale, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, values, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(y, raw, count=width)


def gemma_norm(x, scale, eps):
    width = x.size(-1)
    if (width not in (2048, 8192) or scale.shape != (width, ) or scale.dtype != torch.float32
            or x.dtype != torch.bfloat16 or not scale.is_contiguous()):
        raise ValueError("Expected a Qwen4 draft RMSNorm vector and its FP32 scale")
    rows = x.reshape(-1, width).contiguous()
    out = torch.empty_like(rows)
    for start in range(0, len(rows), 65535):
        launch(_norm, min(65535, len(rows) - start), (rows[start:], scale, out[start:]), (width, eps))
    return out.view_as(x)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _residual(hidden: asc.GlobalAddress, embedding: asc.GlobalAddress, result: asc.GlobalAddress):
    # 4-stream HC hidden (8192 = 4 * 2048) shares each token's 2048-dim embedding across 4 blocks (row // 4).
    row = asc.get_block_idx()
    h, e, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    h.set_global_buffer(hidden + row * 2048)
    e.set_global_buffer(embedding + row // 4 * 2048)
    y.set_global_buffer(result + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B): hidden slice [0..2048) + embedding [2048..4096) in BF16.
    pipe.init_buffer(buf, 8192)
    x = buf.get(asc.bfloat16)
    asc.data_copy(x, h, count=2048)
    asc.data_copy(x[2048:], e, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.add(x, x, x[2048:], count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(y, x, count=2048)


def add_embedding(hidden, embedding):
    rows = hidden.view(-1, 8192)
    if embedding.shape != (len(rows), 2048) or not embedding.is_contiguous() or not rows.is_contiguous():
        raise ValueError("Expected contiguous outputs of both MTP projections")
    out = torch.empty_like(rows)
    # 16383 * 4 = 65532 blocks per launch (within hardware 65535 grid limit).
    for start in range(0, len(rows), 16383):
        launch(_residual, min(16383, len(rows) - start) * 4, (rows[start:], embedding[start:], out[start:]), ())
    return out
