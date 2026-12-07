# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 expert selection from 256 BF16 logits per token."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _select(logits: asc.GlobalAddress, labels: asc.GlobalAddress, scores: asc.GlobalAddress, ids: asc.GlobalAddress,
            stride: asc.ConstExpr[int], normalize: asc.ConstExpr[bool]):
    row = asc.get_block_idx()
    src, order, prob, selected = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(logits + row * stride)
    order.set_global_buffer(labels)
    prob.set_global_buffer(scores + row * 8)
    selected.set_global_buffer(ids + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16384)
    x = buf.get(asc.float32)
    pairs, tmp, total, top = x[256:], x[768:], x[2048:], x[2112:]
    expert = buf.get(asc.uint32)[2304:]
    result = buf.get(asc.int64)[1280:]
    raw = buf.get(asc.bfloat16)[5376:]
    asc.data_copy(raw, src, count=256)
    asc.data_copy(expert, order, count=256)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_max(total, x, tmp, count=256, cal_index=False)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.adds(x, x, 0.0 - total.get_value(0), count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(x, x, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Preserve both FP32 divisions and the reference reduction before the BF16 cast.
    asc.add(tmp, x, x[128:], count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(total, tmp, tmp[128:], count=64)
    asc.reduce_sum(total[8:], tmp[64:], tmp[192:], count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(total, total, total[8:], count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(tmp, total.get_value(0), count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, tmp, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sort(pairs, x, expert, tmp, repeat_time=8, is_full_sort=True)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for slot in asc.static_range(8):
        top.set_value(slot, pairs.get_value(2 * slot))
        result.set_value(slot, pairs.reinterpret_cast(asc.uint32).get_value(2 * slot + 1).cast(asc.int64))
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    if normalize:
        asc.reduce_sum(total, top, tmp, count=8)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        denominator = total.get_value(0)
        for slot in asc.static_range(8):
            top.set_value(slot, top.get_value(slot) / denominator)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.cast(raw, top, asc.RoundMode.CAST_RINT, count=8)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(prob, raw, asc.DataCopyExtParams(1, 16, 0, 0, 0))
    asc.data_copy(selected, result, count=8)


@lru_cache(maxsize=16)
def _expert_ids(device, stream_id):
    return torch.arange(256, dtype=torch.int32).view(torch.uint32).to(device)


def select_experts(logits, normalize):
    rows = logits.size(0)
    weights = logits.new_empty((rows, 8))
    ids = torch.empty((rows, 8), device=logits.device, dtype=torch.int64)
    order = _expert_ids(logits.device, stream_id(logits.device))
    constants = (logits.stride(0), normalize)
    if 0 < rows <= 65535:
        launch(_select, rows, (logits, order, weights, ids), constants)
    else:
        for start in range(0, rows, 65535):
            part = logits[start:start + 65535]
            launch(_select, len(part), (part, order, weights[start:], ids[start:]), constants)
    return weights, ids
