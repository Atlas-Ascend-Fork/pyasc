# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply the QSA output gate directly from the interleaved query/gate projection.

`_output_gate_rows` gives each block several whole tokens (4 old work items of one token each): the
context and gate heads are copied with two pipelined gathers, the old per-group sigmoid arithmetic runs
unchanged (`_gate_math`), and the token leaves in one contiguous copy. `_output_gate_one` is the original
block-per-item version, kept for decode-size inputs.
"""

import asc
from asc.runtime import config

from ..runtime.launch import launch

# Up to this many tokens the block-per-item kernels are as fast (decode is latency-bound).
_ROW_KERNEL_MAX_TOKENS = 8


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _output_gate_one(context: asc.GlobalAddress, gate: asc.GlobalAddress, dest: asc.GlobalAddress, first: int,
                     token_stride: int, head_stride: int, length: int, batch_pitch: int, token_pitch: int,
                     head_pitch: int, gate_batch: int, dest_batch: int):
    job = first + asc.get_block_idx()
    row, group = job // 4, job % 4
    source, weights, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    source.set_global_buffer(context + row // length * batch_pitch + row % length * token_pitch +
                             group * 4 * head_pitch)
    weights.set_global_buffer(gate + row // length * gate_batch + row % length * token_stride + group * 4 * head_stride)
    output.set_global_buffer(dest + row // length * dest_batch + row % length * 4096 + group * 1024)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B; 4 heads x 256 = 1024 elems): fp32 x/ones (8192 B), bf16 raw/data (4096 B).
    pipe.init_buffer(buf, 12288)
    x = buf.get(asc.float32)
    ones = x[1024:]
    raw = buf.get(asc.bfloat16)[4096:]
    data = raw[1024:]
    asc.data_copy(raw, weights, asc.DataCopyParams(4, 16, ((head_stride - 256) // 16).cast(asc.uint16), 0))
    if head_pitch <= 65535 * 16 + 256:
        asc.data_copy(data, source, asc.DataCopyParams(4, 16, ((head_pitch - 256) // 16).cast(asc.uint16), 0))
    else:
        for head in asc.static_range(4):
            asc.data_copy(data[head * 256:], source[head * head_pitch:], count=256)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=1024)
    asc.duplicate(ones, 1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, -1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(x, x, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(x, x, 1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, ones, x, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(data, data, raw, count=1024)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(output, data, count=1024)


@asc.jit
def _gate_math(gate, ctx, dest, x):
    """The per-group arithmetic of `_output_gate_one` with its copies hoisted into the caller: the sigmoid
    chain on `gate` rounds back into `gate` and the gated values land in `dest` (all 1024 elements)."""
    ones = x[1024:]
    asc.cast(x, gate, asc.RoundMode.CAST_NONE, count=1024)
    asc.duplicate(ones, 1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, -1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(x, x, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(x, x, 1., count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, ones, x, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(gate, x, asc.RoundMode.CAST_RINT, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(dest, ctx, gate, count=1024)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _output_gate_rows(context: asc.GlobalAddress, gate: asc.GlobalAddress, dest: asc.GlobalAddress, first: int,
                      token_stride: int, head_stride: int, length: int, batch_pitch: int, token_pitch: int,
                      head_pitch: int, gate_batch: int, dest_batch: int, per_block: int, tokens: int, ctx_delta: int,
                      gate_delta: int):
    base = first + asc.get_block_idx() * per_block
    count = per_block
    if base + per_block > tokens:
        count = tokens - base
    cg, gg, dg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    cg.set_global_buffer(context)
    gg.set_global_buffer(gate)
    dg.set_global_buffer(dest)
    pipe = asc.TPipe()
    scratch = asc.TBuf(asc.TPosition.VECCALC)
    # UB scratch (8192 B = 2x1024 fp32); 4-deep queues hold full token (16x256=4096 bf16):
    # inbox = context+gate (8192 bf16 = 16384 B), outbox = gated context (4096 bf16 = 8192 B).
    pipe.init_buffer(scratch, 8192)
    x = scratch.get(asc.float32)
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=4, len=16384)
    pipe.init_buffer(que=outbox, num=4, len=8192)
    for i in asc.range(count):
        row = base + i
        source = row // length * batch_pitch + row % length * token_pitch
        weights = row // length * gate_batch + row % length * token_stride
        data = inbox.alloc_tensor(asc.bfloat16)
        if head_pitch == 256:
            asc.data_copy(data[0:], cg[source:], count=4096)
        else:
            asc.data_copy(data[0:], cg[source:], asc.DataCopyParams(16, 16, ctx_delta.cast(asc.uint16), 0))
        if head_stride == 256:
            asc.data_copy(data[4096:], gg[weights:], count=4096)
        else:
            asc.data_copy(data[4096:], gg[weights:], asc.DataCopyParams(16, 16, gate_delta.cast(asc.uint16), 0))
        inbox.enque(data)
        heads = inbox.deque(asc.bfloat16)
        result = outbox.alloc_tensor(asc.bfloat16)
        for group in asc.range(4):
            _gate_math(heads[4096 + group * 1024:], heads[group * 1024:], result[group * 1024:], x)
        outbox.enque(result)
        done = outbox.deque(asc.bfloat16)
        asc.data_copy(dg[row // length * dest_batch + row % length * 4096:], done[0:], count=4096)
        outbox.free_tensor(done)
        inbox.free_tensor(heads)


def gate_output(context, gate, result=None):
    batch, length = gate.shape[:2]
    if (gate.stride(-1) != 1 or gate.stride(2) < 256 or gate.stride(2) % 16 or gate.stride(2) // 16 - 16 > 65535):
        gate = gate.contiguous()
    if context.stride(-1) != 1 or context.stride(2) < 256 or context.stride(2) % 16:
        context = context.contiguous()
    if result is None:
        result = context.new_empty((batch, length, 4096))
    tokens = batch * length
    if tokens <= _ROW_KERNEL_MAX_TOKENS or context.stride(2) > 65535 * 16 + 256:
        for first in range(0, batch * length * 4, 65535):
            launch(
                _output_gate_one, min(65535, batch * length * 4 - first), (context, gate, result), (),
                dimensions=(first, gate.stride(1), gate.stride(2), length, *context.stride()[:3], gate.stride(0),
                            result.stride(0)))
        return result
    per = max(1, -(-tokens // 448))
    for first in range(0, tokens, 65535 * per):
        span = min(65535 * per, tokens - first)
        launch(
            _output_gate_rows, -(-span // per), (context, gate, result), (),
            dimensions=(first, gate.stride(1), gate.stride(2), length, *context.stride()[:3], gate.stride(0),
                        result.stride(0), per, tokens, (context.stride(2) - 256) // 16, (gate.stride(2) - 256) // 16))
    return result
