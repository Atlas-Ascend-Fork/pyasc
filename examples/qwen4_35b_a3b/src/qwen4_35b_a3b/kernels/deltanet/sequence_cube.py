# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four-tap depthwise DeltaNet prefill convolution with BF16 Cube accumulation."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from ..linear.vision_projection import product


def diagonal_taps(weight):
    # A tap occupies its own K block, preserving Cube accumulation across the four products.
    blocks = torch.diag_embed(weight.reshape(128, 64, 4).transpose(1, 2))
    return blocks.permute(0, 2, 1, 3).contiguous().view(128, 64, 256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_taps(x: asc.GlobalAddress, packed: asc.GlobalAddress, batches: int, length: int, keep: int, first: int):
    job = first + asc.get_block_idx()
    group = job % 128
    row = job // 128 % keep.ceildiv(128) * 128
    batch = job // 128 // keep.ceildiv(128)
    valid = (keep - row).min(128)
    begin = length - keep + row - 3
    skip = (0 - begin).max(0)
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + (batch * length + begin.max(0)) * 8192 + group * 64)
    out.set_global_buffer(packed + ((group * batches + batch) * keep + row) * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, (131 + 512) * 128)
    raw = buf.get(asc.bfloat16)
    operands = raw[131 * 64:]
    if skip:
        asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=skip * 32)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.data_copy(raw[skip * 64:], src, asc.DataCopyParams((valid + 3 - skip).cast(asc.uint16), 4, 508, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for tap in asc.static_range(4):
        asc.data_copy(operands[tap * 64:], raw[tap * 64:], asc.DataCopyParams(valid.cast(asc.uint16), 4, 0, 12))
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, operands, count=valid * 256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _activate_taps(x: asc.GlobalAddress, y: asc.GlobalAddress, rows: int, first: int):
    job = first + asc.get_block_idx()
    group, row = job % 128, job // 128 * 128
    count = (rows - row).min(128)
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(x + (group * rows + row) * 64)
    out.set_global_buffer(y + row * 8192 + group * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 81920)
    val = buf.get(asc.float32)
    den = val[8192:]
    raw = buf.get(asc.bfloat16)[32768:]
    asc.data_copy(raw, inp, count=count * 64)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(den, val, -1., count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(den, den, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(den, den, 1., count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(val, val, den, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=count * 64)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, asc.DataCopyParams(count.cast(asc.uint16), 4, 0, 508))


def _project(x, weight, output):
    batch, length = x.shape[:2]
    keep = output.size(1)
    operands = x.new_empty((128, batch * keep, 256))
    jobs = batch * ((keep + 127) // 128) * 128
    for first in range(0, jobs, 65535):
        launch(_pack_taps, min(65535, jobs - first), (x, operands), (), dimensions=(batch, length, keep, first))
    result = product(operands, weight)
    jobs = ((batch * keep + 127) // 128) * 128
    for first in range(0, jobs, 65535):
        launch(_activate_taps, min(65535, jobs - first), (result, output), (), dimensions=(batch * keep, first))


def prefill_conv(values, weight, keep):
    x = values.transpose(1, 2).contiguous()
    batch, length, width = x.shape
    output = x.new_empty((batch, keep, width))
    if batch * keep <= 4096:
        _project(x, weight, output)
    else:
        # Bound the four-tap workspace to 256 MiB while retaining the preceding three inputs.
        for b in range(batch):
            for start in range(0, keep, 4096):
                end = min(keep, start + 4096)
                source = length - keep + start
                _project(x[b:b + 1, max(0, source - 3):length - keep + end], weight, output[b:b + 1, start:end])
    return output.transpose(1, 2)
