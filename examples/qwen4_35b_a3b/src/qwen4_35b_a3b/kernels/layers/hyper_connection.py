# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 mixing and residual injection for Qwen4's four hyper-connection streams."""

import asc
from asc.runtime import config

from ..runtime.launch import launch, launch_mix, stream_id

_HC_MIX_WS = {}

# Up to this many work items the block-per-item kernels are as fast: decode is latency-bound.
_ROW_KERNEL_MAX_ITEMS = 64
_MIX_ROW_MAX_TOKENS = 112
# The one-row-per-item row kernels need two rows per block (448 blocks are one wave) to be faster.
_ROW_KERNEL_MAX_TOKENS = 448


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _mix(normed: asc.GlobalAddress, gate: asc.GlobalAddress, output: asc.GlobalAddress, valid: asc.GlobalAddress,
         width: asc.ConstExpr[int], masked: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = block // (2048 // width)
    stripe = (block % (2048 // width)) * width
    x, g, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(normed + row * 8192 + stripe)
    g.set_global_buffer(gate + row * 8192 + stripe)
    dst.set_global_buffer(output + row * 2048 + stripe)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (48*width B; 4 HC streams x width): fp32 gates/one (32*w B), bf16 logits/raw (16*w B).
    pipe.init_buffer(buf, 48 * width)
    gates = buf.get(asc.float32)
    one = gates[4 * width:]
    logits = buf.get(asc.bfloat16)[16 * width:]
    raw = logits[4 * width:]
    params = asc.DataCopyParams(4, width // 16, (2048 - width) // 16, 0)
    asc.data_copy(logits, g, params)
    asc.data_copy(raw, x, params)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    count = 4 * width
    asc.cast(gates, logits, asc.RoundMode.CAST_NONE, count=count)
    asc.duplicate(one, 1.0, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(gates, gates, -1.0, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(gates, gates, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(gates, gates, 1.0, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(gates, one, gates, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(logits, gates, asc.RoundMode.CAST_RINT, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(raw, raw, logits, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(gates, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Four rounded BF16 products are averaged in FP32 before the final write.
    asc.add(gates, gates, gates[2 * width:], count=2 * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(gates, gates, gates[width:], count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(gates, gates, 0.25, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if masked:
        flags = asc.GlobalTensor()
        flags.set_global_buffer(valid)
        if flags.get_value(row) == 0:
            asc.muls(gates, gates, 0., count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, gates, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _mix_streams_persistent(normed: asc.GlobalAddress, gate: asc.GlobalAddress, output: asc.GlobalAddress,
                            valid: asc.GlobalAddress, tokens: int, masked: asc.ConstExpr[bool]):
    x, g, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    flags = asc.GlobalTensor()
    flags.set_global_buffer(valid)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (159744 B = 156 KiB; 4 HC streams x 2048 hidden = 8192 elems/token):
    #   [0..65536 B) fp32: gates(8192), one(8192); bf16[32768..]: logits(8192),
    #   ping-pong g_in(2x8192), ping-pong x_in(2x8192), ping-pong y_out(2x2048).
    pipe.init_buffer(buf, 159744)
    gates = buf.get(asc.float32)
    one = gates[8192:]
    logits = buf.get(asc.bfloat16)[32768:]
    g_in = logits[8192:]
    x_in = g_in[16384:]
    y_out = x_in[16384:]

    asc.duplicate(one, 1.0, count=8192)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (tokens - bid).ceildiv(bnum) if tokens > bid else bid * 0
    for it in asc.range(n_it):
        row = bid + it * bnum
        bank = it % 2
        in_o = bank * 8192
        out_o = bank * 2048
        x.set_global_buffer(normed + row * 8192)
        g.set_global_buffer(gate + row * 8192)
        dst.set_global_buffer(output + row * 2048)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        asc.data_copy(g_in[in_o:], g, count=8192)
        asc.data_copy(x_in[in_o:], x, count=8192)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        asc.cast(gates, g_in[in_o:], asc.RoundMode.CAST_NONE, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(gates, gates, -1.0, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(gates, gates, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(gates, gates, 1.0, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(gates, one, gates, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(logits, gates, asc.RoundMode.CAST_RINT, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(logits, x_in[in_o:], logits, count=8192)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(gates, logits, asc.RoundMode.CAST_NONE, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(gates, gates, gates[4096:], count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(gates, gates, gates[2048:], count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(gates, gates, 0.25, count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if masked:
            if flags.get_value(row) == 0:
                asc.muls(gates, gates, 0.0, count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(y_out[out_o:], gates, asc.RoundMode.CAST_RINT, count=2048)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(dst, y_out[out_o:], count=2048)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _mix_chunk(normed, logits, out, valid, tokens, masked):
    if tokens < 16:
        launch(_mix, tokens * 8, (normed, logits, out, valid), (256, masked))
        return
    if tokens <= _MIX_ROW_MAX_TOKENS:
        launch(_mix, tokens, (normed, logits, out, valid), (2048, masked))
        return
    launch(_mix_streams_persistent, min(56, tokens), (normed, logits, out, valid), (masked, ), dimensions=(tokens, ))


def mix_streams(normed, logits, mask=None):
    tokens = normed.numel() // 8192
    limit = 65535
    out = normed.new_empty((*normed.shape[:-1], 2048))
    valid = normed if mask is None else mask.contiguous().view(-1)
    masked = mask is not None
    if tokens <= limit:
        if tokens:
            _mix_chunk(normed.contiguous(), logits.contiguous(), out, valid, tokens, masked)
        return out
    x = normed.reshape(-1, 8192).contiguous()
    gates = logits.reshape_as(x).contiguous()
    dst = out.view(-1, 2048)
    for start in range(0, tokens, limit):
        stop = min(start + limit, tokens)
        _mix_chunk(x[start:stop], gates[start:stop], dst[start:stop], x if mask is None else valid[start:stop],
                   stop - start, masked)
    return out


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _inject(base: asc.GlobalAddress, state: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress):
    block = asc.get_block_idx()
    before, x, gate, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    before.set_global_buffer(base + block * 2048)
    x.set_global_buffer(state + (block // 4) * 2048)
    gate.set_global_buffer(weight)
    dst.set_global_buffer(output + block * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B): residual(2048) + branch(2048) + factor(2048) = 6144 bf16.
    pipe.init_buffer(buf, 12288)
    residual = buf.get(asc.bfloat16)
    branch = residual[2048:]
    factor = branch[2048:]
    asc.data_copy(residual, before, count=2048)
    asc.data_copy(branch, x, count=2048)
    asc.duplicate(factor.reinterpret_cast(asc.int16), gate.get_value(block), count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(branch, branch, factor, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(residual, residual, branch, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, residual, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _inject_rows(base: asc.GlobalAddress, state: asc.GlobalAddress, weight: asc.GlobalAddress,
                 output: asc.GlobalAddress, tokens: int, per_block: int, depth: asc.ConstExpr[int]):
    """`per_block` whole tokens per block: one queue element carries the 8192 base values and the 2048
    state values of a token; the four stream rows share it. Same per-element arithmetic as `_inject`."""
    first = asc.get_block_idx() * per_block
    src, st, gate, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(base)
    st.set_global_buffer(state)
    gate.set_global_buffer(weight)
    dst.set_global_buffer(output)
    pipe = asc.TPipe()
    # Queues: inbox = 8192 base + 2048 state = 10240 bf16; outbox = 8192 bf16; buf (8192 B) = factor+branch (2x2048).
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=10240 * 2)
    pipe.init_buffer(que=outbox, num=depth, len=8192 * 2)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8192)
    for index in asc.range(per_block):
        token = first + index
        if token < tokens:
            inbox_tensor = inbox.alloc_tensor(asc.bfloat16)
            asc.data_copy(inbox_tensor, src[token * 8192:], count=8192)
            asc.data_copy(inbox_tensor[8192:], st[token * 2048:], count=2048)
            inbox.enque(inbox_tensor)
            data = inbox.deque(asc.bfloat16)
            out = outbox.alloc_tensor(asc.bfloat16)
            factor = buf.get(asc.bfloat16)
            branch = factor[2048:]
            for stream in asc.range(4):
                asc.duplicate(factor.reinterpret_cast(asc.int16), gate.get_value(token * 4 + stream), count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(branch, data[8192:], factor, count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(out[stream * 2048:], data[stream * 2048:], branch, count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            outbox.enque(out)
            inbox.free_tensor(data)
            result = outbox.deque(asc.bfloat16)
            asc.data_copy(dst[token * 8192:], result, count=8192)
            outbox.free_tensor(result)


def _inject_chunk(base, state, factors, out, tokens):
    if tokens * 4 <= _ROW_KERNEL_MAX_ITEMS:
        launch(_inject, tokens * 4, (base, state, factors, out), ())
        return
    per = -(-tokens // 448)
    launch(_inject_rows, -(-tokens // per), (base, state, factors, out), (4, ), dimensions=(tokens, per))


def inject_streams(base, state, weights):
    import torch

    tokens = base.numel() // 8192
    base, state = base.contiguous(), state.contiguous()
    factors = weights.contiguous().view(torch.int16)
    out = base.new_empty(base.shape)
    if tokens <= 16383:
        if tokens:
            _inject_chunk(base, state, factors, out, tokens)
        return out
    residual, x = base.view(-1, 8192), state.view(-1, 2048)
    factors, dst = factors.view(-1, 4), out.view(-1, 8192)
    for start in range(0, len(x), 16383):
        stop = min(start + 16383, len(x))
        _inject_chunk(residual[start:stop], x[start:stop], factors[start:stop], dst[start:stop], stop - start)
    return out


@asc.jit
def _activate_values(x, denominator, raw, with_gate: asc.ConstExpr[bool]):
    width = 272 if with_gate else 256
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, 0.25, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(denominator, x, -1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if with_gate:
        asc.duplicate(x[256:], 1.0, count=16)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(denominator, denominator, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(denominator, denominator, 1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, denominator, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if with_gate:
        asc.add(raw[256:], raw[256:], raw[256:], count=16)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _activate(src: asc.GlobalAddress, gate_src: asc.GlobalAddress, low_rank: asc.GlobalAddress,
              weights: asc.GlobalAddress, with_gate: asc.ConstExpr[bool]):
    row = asc.get_block_idx()
    data, low, gate = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    data.set_global_buffer(src + row * 256)
    gate_data = asc.GlobalTensor()
    gate_data.set_global_buffer(gate_src + row * 4)
    low.set_global_buffer(low_rank + row * 256)
    gate.set_global_buffer(weights + row * 4)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (3072 B; 256 low-rank + 16-aligned 4 HC gates = 272): fp32 x/denom (2x288 = 2304 B), bf16 raw[1152:].
    pipe.init_buffer(buf, 3072)
    x = buf.get(asc.float32)
    denominator = x[288:]
    raw = buf.get(asc.bfloat16)[1152:]
    asc.data_copy(raw, data, count=256)
    if with_gate:
        asc.data_copy_pad(
            raw[256:], gate_data, asc.DataCopyExtParams(1, 8, 0, 0, 0),
            asc.DataCopyPadExtParams(dtype=asc.bfloat16, is_pad=True, left_padding=0, right_padding=12,
                                     padding_value=0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    _activate_values(x, denominator, raw, with_gate)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(low, raw, count=256)
    if with_gate:
        asc.data_copy_pad(gate, raw[256:], asc.DataCopyExtParams(1, 8, 0, 0, 0))


def activate_gates(mix_logits, gate_logits=None):
    """Apply SiLU(mix / 4) and optionally twice the rounded sigmoid(gate / 4)."""
    mix = mix_logits.contiguous().view(-1, 256)
    low = mix.new_empty(mix.shape)
    with_gate = gate_logits is not None
    gate = gate_logits.contiguous().view(-1, 4) if with_gate else mix
    weights = gate.new_empty(gate.shape) if with_gate else low
    for start in range(0, len(mix), 65535):
        stop = min(start + 65535, len(mix))
        launch(_activate, stop - start, (mix[start:stop], gate[start:stop], low[start:stop], weights[start:stop]),
               (with_gate, ))
    return low.view_as(mix_logits), weights.view_as(gate_logits) if with_gate else None


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _activate_packed(src: asc.GlobalAddress, low_rank: asc.GlobalAddress, weights: asc.GlobalAddress, rows: int,
                     first: int, parts: asc.ConstExpr[int]):
    row = asc.get_block_idx() + first
    inp, low, gate = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + row * 272)
    low.set_global_buffer(low_rank + row * 256)
    gate.set_global_buffer(weights + row * 4)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (3072 + parts*1088 B): 3072 B activation scratch + `parts` split-K fp32 partials (272*4 = 1088 B each).
    pipe.init_buffer(buf, 3072 + parts * 1088)
    x = buf.get(asc.float32)
    denominator = x[288:]
    raw = buf.get(asc.bfloat16)[1152:]
    if parts > 1:
        partials = x[768:]
        asc.data_copy_pad(partials, inp, asc.DataCopyExtParams(parts, 1088, (rows - 1) * 1088, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        for index in asc.static_range(1, parts):
            asc.add(partials, partials, partials[index * 272:], count=272)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, partials, asc.RoundMode.CAST_RINT, count=272)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    else:
        asc.data_copy(raw, inp, count=272)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    _activate_values(x, denominator, raw, True)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(low, raw, count=256)
    asc.data_copy_pad(gate, raw[256:], asc.DataCopyExtParams(1, 8, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _activate_rows(src: asc.GlobalAddress, low_rank: asc.GlobalAddress, weights: asc.GlobalAddress, rows: int,
                   first: int, count: int, per_block: int, parts: asc.ConstExpr[int], depth: asc.ConstExpr[int]):
    """`per_block` token rows per block, one queue element per row; the per-element arithmetic is identical
    to `_activate_packed` (partials of one row are summed in the same order before the cast)."""
    block_first = asc.get_block_idx() * per_block
    inp, low, gate = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    low.set_global_buffer(low_rank)
    gate.set_global_buffer(weights)
    pipe = asc.TPipe()
    # Queues: inbox = parts x 272 fp32 (1088 B/part), outbox = 272 bf16 (544 B); buf (3072 B) = fp32 x/denominator.
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=parts * 1088)
    pipe.init_buffer(que=outbox, num=depth, len=272 * 2)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 3072)
    x = buf.get(asc.float32)
    denominator = x[288:]
    for index in asc.range(per_block):
        if block_first + index < count:
            row = first + block_first + index
            if parts > 1:
                partials = inbox.alloc_tensor(asc.float32)
                asc.data_copy_pad(partials, inp[row * 272:], asc.DataCopyExtParams(parts, 1088, (rows - 1) * 1088, 0,
                                                                                   0),
                                  asc.DataCopyPadExtParams(dtype=asc.float32))
                inbox.enque(partials)
                data = inbox.deque(asc.float32)
                for split in asc.static_range(1, parts):
                    asc.add(data, data, data[split * 272:], count=272)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
            else:
                # The projection already returns BF16 rows.
                row_data = inbox.alloc_tensor(asc.bfloat16)
                asc.data_copy(row_data, inp[row * 272:], count=272)
                inbox.enque(row_data)
                data = inbox.deque(asc.bfloat16)
            out = outbox.alloc_tensor(asc.bfloat16)
            if parts > 1:
                asc.cast(out, data, asc.RoundMode.CAST_RINT, count=272)
            else:
                # Exact identity move into the output queue (x * 1.0 preserves every BF16 value).
                asc.muls(out, data, 1.0, count=272)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            inbox.free_tensor(data)
            _activate_values(x, denominator, out, True)
            outbox.enque(out)
            result = outbox.deque(asc.bfloat16)
            asc.data_copy(low[row * 256:], result, count=256)
            asc.data_copy_pad(gate[row * 4:], result[256:], asc.DataCopyExtParams(1, 8, 0, 0, 0))
            outbox.free_tensor(result)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _hc_down_split8(x: asc.GlobalAddress, w: asc.GlobalAddress, out: asc.GlobalAddress, rows: int,
                    m_pad: asc.ConstExpr[int]):
    # Split-K=8 over K=8192 (1024/split) x 3 column tiles (96, 96, 80 -> 272 = 256 low-rank + 16-aligned 4 HC gates).
    # Cube SRAM: A1 [0..4*a_size B) + B1 [4*a_size B..) double-buffered; A2/B2 mirror L1; CO1 = m_pad x 96 fp32.
    job = asc.get_block_idx()
    part = job // 3
    col_id = job % 3
    k0 = part * 1024
    col = col_id * 96
    n_tile = col_id * 0 + 96
    if col_id == 2:
        n_tile = col_id * 0 + 80

    src, wt, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + k0)
    wt.set_global_buffer(w + col * 8192 + k0)
    dst.set_global_buffer(out + part * rows * 272 + col)

    step = 64 if m_pad == 64 else 128
    steps = 1024 // step
    a_size = m_pad * step
    b_size = 96 * step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_size)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_size, 2 * b_size)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_pad * 96)

    for i in asc.static_range(steps):
        bank = i % 2
        ao = bank * a_size
        bo = bank * b_size
        if i >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], src[i * step:], asc.Nd2NzParams(1, rows, step, 0, 8192, m_pad, 1, 0))
        asc.data_copy(b1[bo:], wt[i * step:], asc.Nd2NzParams(1, n_tile, step, 0, 8192, n_tile, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        if i >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, a_size // 256, 1, 0, 0, False, 0))
        asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, (n_tile * step) // 256, 1, 0, 0, False, 0))
        if i + 2 < steps:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        asc.mmad(
            acc, a2[ao:], b2[bo:],
            asc.MmadParams(m=m_pad, n=n_tile, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)))
        if i + 2 < steps:
            asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.fixpipe(dst, acc, asc.FixpipeParamsV220(n_size=n_tile, m_size=rows, src_stride=m_pad, dst_stride=272),
                asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2)
def _mix_hc_up_c256(low: asc.GlobalAddress, w_up: asc.GlobalAddress, normed: asc.GlobalAddress, ws: asc.GlobalAddress,
                    out: asc.GlobalAddress, rows: int):
    aic_id = asc.get_block_idx() // asc.get_task_ratio()
    mt = rows.ceildiv(64)
    total = mt * 8
    n_jobs = (total - aic_id).ceildiv(28) if total > aic_id else aic_id * 0

    if asc.ascend_is_aic():
        # Cube SRAM (64-row x 256-col x 4 streams; ws per core = 2 banks x 4x64x256 = 131072 bf16):
        #   A1 [0..32768 B): 64x256 low-rank; B1 [32768..294912 B): 2 ping-pong 256x256 w_up (131072 bf16);
        #   A2 (16384 bf16) / B2 (2x16384 bf16); CO1 acc0/acc1 (0 / 65536 B, 64x256 fp32 each).
        # Cross-core flags: 0/1 = AIC->AIV ws bank ready, 2/3 = AIV->AIC ws bank consumed.
        a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 16384)
        b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 32768, 131072)
        a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 16384)
        b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
        # Double-buffered L0C (128 KiB <= 256 KiB) overlaps Fixpipe(s) with MMAD(s+1).
        acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16384)
        acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 65536, 16384)
        ga, gb, gws = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        ws_core = ws + aic_id * 131072

        for ji in asc.range(n_jobs):
            job = aic_id + ji * 28
            tc = job // mt
            ti = job % mt
            row0 = ti * 64
            col0 = tc * 256
            height = (rows - row0).min(64)
            padded_m = height.ceildiv(16) * 16
            bank = ji % 2
            ws_bank = ws_core + bank * 65536

            ga.set_global_buffer(low + row0 * 256)
            if ji > 0:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, 2)
            asc.data_copy(a1, ga, asc.Nd2NzParams(1, height, 256, 0, 256, padded_m, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
            if ji > 0:
                asc.wait_flag(asc.HardEvent.M_MTE1, 6)
            for kq in asc.static_range(4):
                asc.load_data(a2[kq * 4096:], a1[kq * padded_m * 64:],
                              asc.LoadData2DParams(0, (padded_m * 64) // 256, 1, 0, 0, False, 0))
            if ji + 1 < n_jobs:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, 2)

            if ji >= 2:
                if bank == 0:
                    asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                else:
                    asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)

            for s in asc.static_range(4):
                sb = s % 2
                bo = sb * 65536
                gb.set_global_buffer(w_up + (s * 2048 + col0) * 256)
                gws.set_global_buffer(ws_bank + s * 16384)
                if s >= 2 or ji > 0:
                    asc.wait_flag(asc.HardEvent.MTE1_MTE2, sb)
                asc.data_copy(b1[bo:], gb, asc.Nd2NzParams(1, 256, 256, 0, 256, 256, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, sb)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, sb)

                for ks in asc.static_range(4):
                    slot = ks % 2
                    if (ks >= 2 or s > 0) or ji > 0:
                        asc.wait_flag(asc.HardEvent.M_MTE1, slot + 4)
                    asc.load_data(b2[slot * 16384:], b1[bo + ks * 16384:],
                                  asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                    if ks == 3 and (s + 2 < 4 or ji + 1 < n_jobs):
                        asc.set_flag(asc.HardEvent.MTE1_MTE2, sb)
                    asc.set_flag(asc.HardEvent.MTE1_M, slot)
                    asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                    if ks == 0 and (s >= 2 or ji > 0):
                        asc.wait_flag(asc.HardEvent.FIX_M, sb)
                    if sb == 0:
                        asc.mmad(
                            acc0, a2[ks * 4096:], b2[slot * 16384:],
                            asc.MmadParams(m=padded_m, n=256, k=64, unit_flag=0, cmatrix_source=False,
                                           cmatrix_init_val=(ks == 0)))
                    else:
                        asc.mmad(
                            acc1, a2[ks * 4096:], b2[slot * 16384:],
                            asc.MmadParams(m=padded_m, n=256, k=64, unit_flag=0, cmatrix_source=False,
                                           cmatrix_init_val=(ks == 0)))
                    if (ks + 2 < 4 or s + 1 < 4) or ji + 1 < n_jobs:
                        asc.set_flag(asc.HardEvent.M_MTE1, slot + 4)
                asc.set_flag(asc.HardEvent.M_FIX, sb)
                asc.wait_flag(asc.HardEvent.M_FIX, sb)
                if sb == 0:
                    asc.fixpipe(
                        gws, acc0,
                        asc.FixpipeParamsV220(n_size=256, m_size=height, src_stride=padded_m, dst_stride=256,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                else:
                    asc.fixpipe(
                        gws, acc1,
                        asc.FixpipeParamsV220(n_size=256, m_size=height, src_stride=padded_m, dst_stride=256,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                if s + 2 < 4 or ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.FIX_M, sb)
            if ji + 1 < n_jobs:
                asc.set_flag(asc.HardEvent.M_MTE1, 6)
            if bank == 0:
                asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            else:
                asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        if n_jobs >= 1:
            if (n_jobs - 1) % 2 == 0:
                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            else:
                asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
        if n_jobs >= 2:
            if (n_jobs - 2) % 2 == 0:
                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            else:
                asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)

    if asc.ascend_is_aiv():
        sub_id = asc.get_sub_block_idx()
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # Double-buffered 16-row UB banks (212992 B = 208 KiB) overlap MTE2 normed prefetch with AIC GEMM:
        #   fp32: gates_f(8192), one_f(8192); bf16[32768..]: logits_b(2x4x4096), normed_b(2x4x4096), out_b(2x4096).
        pipe.init_buffer(buf, 212992)
        gates_f = buf.get(asc.float32)
        one_f = gates_f[8192:]
        logits_b = buf.get(asc.bfloat16)[32768:]
        normed_b = logits_b[32768:]
        out_b = normed_b[32768:]

        asc.duplicate(one_f, 1.0, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        gws, gn, go = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        ws_core = ws + aic_id * 131072

        for ji in asc.range(n_jobs):
            job = aic_id + ji * 28
            tc = job // mt
            ti = job % mt
            row0 = ti * 64
            col0 = tc * 256
            height = (rows - row0).min(64)
            r_off = sub_id * 32
            r_cnt = (height - r_off).max(0).min(32)
            bank = ji % 2
            ws_bank = ws_core + bank * 65536

            rc0 = r_cnt.min(16)
            if ji > 0:
                asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            if rc0 > 0:
                n_p0 = asc.DataCopyParams(rc0.cast(asc.uint16), 16, (8192 - 256) // 16, 0)
                for s1 in asc.static_range(4):
                    gn.set_global_buffer(normed + (row0 + r_off) * 8192 + s1 * 2048 + col0)
                    asc.data_copy(normed_b[s1 * 4096:], gn, n_p0)

            if bank == 0:
                asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
            else:
                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)

            if rc0 > 0:
                for s0 in asc.static_range(4):
                    gws.set_global_buffer(ws_bank + s0 * 16384 + r_off * 256)
                    asc.data_copy(logits_b[s0 * 4096:], gws, count=rc0 * 256)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)

            rc1 = (r_cnt - 16).max(0).min(16)
            if ji > 0:
                asc.wait_flag(asc.HardEvent.V_MTE2, 1)
            if rc1 > 0:
                for s0 in asc.static_range(4):
                    gws.set_global_buffer(ws_bank + s0 * 16384 + (r_off + 16) * 256)
                    asc.data_copy(logits_b[16384 + s0 * 4096:], gws, count=rc1 * 256)
            if bank == 0:
                asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_MTE2)
            else:
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE2)
            if rc1 > 0:
                n_p1 = asc.DataCopyParams(rc1.cast(asc.uint16), 16, (8192 - 256) // 16, 0)
                for s1 in asc.static_range(4):
                    gn.set_global_buffer(normed + (row0 + r_off + 16) * 8192 + s1 * 2048 + col0)
                    asc.data_copy(normed_b[16384 + s1 * 4096:], gn, n_p1)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)

            if rc0 > 0:
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                if ji > 0:
                    asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                for p in asc.static_range(2):
                    rp = (rc0 - p * 8).max(0).min(8)
                    if rp > 0:
                        cnt1 = rp * 256
                        cnt4 = cnt1 * 4
                        for s2 in asc.static_range(4):
                            asc.cast(gates_f[s2 * cnt1:], logits_b[s2 * 4096 + p * 2048:], asc.RoundMode.CAST_NONE,
                                     count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.muls(gates_f, gates_f, -1.0, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.exp(gates_f, gates_f, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.adds(gates_f, gates_f, 1.0, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.div(gates_f, one_f, gates_f, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s3 in asc.static_range(4):
                            asc.cast(logits_b[s3 * 4096 + p * 2048:], gates_f[s3 * cnt1:], asc.RoundMode.CAST_RINT,
                                     count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s4 in asc.static_range(4):
                            asc.mul(normed_b[s4 * 4096 + p * 2048:], normed_b[s4 * 4096 + p * 2048:],
                                    logits_b[s4 * 4096 + p * 2048:], count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s5 in asc.static_range(4):
                            asc.cast(gates_f[s5 * cnt1:], normed_b[s5 * 4096 + p * 2048:], asc.RoundMode.CAST_NONE,
                                     count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.add(gates_f, gates_f, gates_f[2 * cnt1:], count=2 * cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.add(gates_f, gates_f, gates_f[cnt1:], count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.muls(gates_f, gates_f, 0.25, count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.cast(out_b[p * 2048:], gates_f, asc.RoundMode.CAST_RINT, count=cnt1)
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.V_MTE2, 0)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                go.set_global_buffer(out + (row0 + r_off) * 2048 + col0)
                asc.data_copy(go, out_b, asc.DataCopyParams(rc0.cast(asc.uint16), 16, 0, (2048 - 256) // 16))
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.MTE3_V, 0)
            else:
                if ji > 0:
                    asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.V_MTE2, 0)
                    asc.set_flag(asc.HardEvent.MTE3_V, 0)

            if rc1 > 0:
                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                if ji > 0:
                    asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                for p in asc.static_range(2):
                    rp = (rc1 - p * 8).max(0).min(8)
                    if rp > 0:
                        cnt1 = rp * 256
                        cnt4 = cnt1 * 4
                        for s2 in asc.static_range(4):
                            asc.cast(gates_f[s2 * cnt1:], logits_b[16384 + s2 * 4096 + p * 2048:],
                                     asc.RoundMode.CAST_NONE, count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.muls(gates_f, gates_f, -1.0, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.exp(gates_f, gates_f, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.adds(gates_f, gates_f, 1.0, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.div(gates_f, one_f, gates_f, count=cnt4)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s3 in asc.static_range(4):
                            asc.cast(logits_b[16384 + s3 * 4096 + p * 2048:], gates_f[s3 * cnt1:],
                                     asc.RoundMode.CAST_RINT, count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s4 in asc.static_range(4):
                            asc.mul(normed_b[16384 + s4 * 4096 + p * 2048:], normed_b[16384 + s4 * 4096 + p * 2048:],
                                    logits_b[16384 + s4 * 4096 + p * 2048:], count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        for s5 in asc.static_range(4):
                            asc.cast(gates_f[s5 * cnt1:], normed_b[16384 + s5 * 4096 + p * 2048:],
                                     asc.RoundMode.CAST_NONE, count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.add(gates_f, gates_f, gates_f[2 * cnt1:], count=2 * cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.add(gates_f, gates_f, gates_f[cnt1:], count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.muls(gates_f, gates_f, 0.25, count=cnt1)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        asc.cast(out_b[4096 + p * 2048:], gates_f, asc.RoundMode.CAST_RINT, count=cnt1)
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.V_MTE2, 1)
                asc.set_flag(asc.HardEvent.V_MTE3, 1)
                asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                go.set_global_buffer(out + (row0 + r_off + 16) * 2048 + col0)
                asc.data_copy(go, out_b[4096:], asc.DataCopyParams(rc1.cast(asc.uint16), 16, 0, (2048 - 256) // 16))
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.MTE3_V, 1)
            else:
                if ji > 0:
                    asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                if ji + 1 < n_jobs:
                    asc.set_flag(asc.HardEvent.V_MTE2, 1)
                    asc.set_flag(asc.HardEvent.MTE3_V, 1)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2)
def _mix_hc_up_decode(low: asc.GlobalAddress, w_up: asc.GlobalAddress, normed: asc.GlobalAddress, ws: asc.GlobalAddress,
                      out: asc.GlobalAddress, rows: int, m_pad: asc.ConstExpr[int]):
    """Single-wave 28-core MIX_AIC_1_2 up-projection (8192x256) and 4-stream mix for decode (1..64 rows)."""
    # Partition 2048 columns (128 x 16-col blocks) across 28 AIC cores:
    # cores 0..15 handle 80 columns and cores 16..27 handle 64 columns in one wave.
    aic_id = asc.get_block_idx() // asc.get_task_ratio()
    start_u = aic_id * 4 + aic_id.min(16)
    w_u = 5 if aic_id < 16 else 4
    col0 = start_u * 16
    col_w = w_u * 16
    ws_stride = m_pad * 80
    ws_core = ws + aic_id * (4 * ws_stride)

    if asc.ascend_is_aic():
        # Cube SRAM: A1/A2 keep m_pad x 256 low-rank resident; B1/B2 double-buffer up to 80-col stream weights;
        # CO1 ping-pong acc0/acc1 = m_pad x 80 fp32 (m_pad * 80 * 4 B each).
        a_sz = m_pad * 256
        b_max = 80 * 256
        step = 64 if m_pad == 64 else 128
        n_ks = 256 // step
        a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, a_sz)
        b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * a_sz, 2 * b_max)
        a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, a_sz)
        b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * (80 * step))
        acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_pad * 80)
        acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, m_pad * 80 * 4, m_pad * 80)
        ga, gb, gws = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

        ga.set_global_buffer(low)
        asc.data_copy(a1, ga, asc.Nd2NzParams(1, rows, 256, 0, 256, m_pad, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
        for kq in asc.static_range(n_ks):
            asc.load_data(a2[kq * m_pad * step:], a1[kq * m_pad * step:],
                          asc.LoadData2DParams(0, (m_pad * step) // 256, 1, 0, 0, False, 0))
        asc.set_flag(asc.HardEvent.MTE1_M, 2)
        asc.wait_flag(asc.HardEvent.MTE1_M, 2)

        b_step_max = 80 * step
        for s in asc.static_range(4):
            sb = s % 2
            bo = sb * b_max
            gb.set_global_buffer(w_up + (s * 2048 + col0) * 256)
            gws.set_global_buffer(ws_core + s * ws_stride)
            if s >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, sb)
            asc.data_copy(b1[bo:], gb, asc.Nd2NzParams(1, col_w, 256, 0, 256, col_w, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, sb)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, sb)
            for ks in asc.static_range(n_ks):
                slot = ks % 2
                if ks >= 2 or s > 0:
                    asc.wait_flag(asc.HardEvent.M_MTE1, slot + 4)
                asc.load_data(b2[slot * b_step_max:], b1[bo + ks * col_w * step:],
                              asc.LoadData2DParams(0, (col_w * step) // 256, 1, 0, 0, False, 0))
                if ks + 1 == n_ks and s + 2 < 4:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, sb)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                if ks == 0 and s >= 2:
                    asc.wait_flag(asc.HardEvent.FIX_M, sb)
                if sb == 0:
                    asc.mmad(
                        acc0, a2[ks * m_pad * step:], b2[slot * b_step_max:],
                        asc.MmadParams(m=m_pad, n=col_w, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(ks == 0)))
                else:
                    asc.mmad(
                        acc1, a2[ks * m_pad * step:], b2[slot * b_step_max:],
                        asc.MmadParams(m=m_pad, n=col_w, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(ks == 0)))
                if ks + 2 < n_ks or s + 1 < 4:
                    asc.set_flag(asc.HardEvent.M_MTE1, slot + 4)
            asc.set_flag(asc.HardEvent.M_FIX, sb)
            asc.wait_flag(asc.HardEvent.M_FIX, sb)
            if sb == 0:
                asc.fixpipe(
                    gws, acc0,
                    asc.FixpipeParamsV220(n_size=col_w, m_size=rows, src_stride=m_pad, dst_stride=col_w,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    gws, acc1,
                    asc.FixpipeParamsV220(n_size=col_w, m_size=rows, src_stride=m_pad, dst_stride=col_w,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            if s + 2 < 4:
                asc.set_flag(asc.HardEvent.FIX_M, sb)
        asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)

    if asc.ascend_is_aiv():
        sub_id = asc.get_sub_block_idx()
        half = (rows + 1) // 2
        r_off = sub_id * half
        r_cnt = (rows - r_off).max(0).min(half)
        # Max r_cnt = 32, max col_w = 80 -> max cnt1 = 2560 bf16; UB = 4*c_max*12 + c_max*2 = 128 KiB:
        #   fp32 gates_f/one_f (8*c_max = 32*c_max B), bf16[16*c_max..] logits_b/normed_b/out_b (9*c_max = 18*c_max B).
        c_max = 2560
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        pipe.init_buffer(buf, 4 * c_max * 12 + c_max * 2)
        gates_f = buf.get(asc.float32)
        one_f = gates_f[4 * c_max:]
        logits_b = buf.get(asc.bfloat16)[16 * c_max:]
        normed_b = logits_b[4 * c_max:]
        out_b = normed_b[4 * c_max:]
        asc.duplicate(one_f, 1.0, count=4 * c_max)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        gws, gn, go = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        if r_cnt > 0:
            cnt1 = r_cnt * col_w
            n_params = asc.DataCopyParams(r_cnt.cast(asc.uint16), w_u.cast(asc.uint16),
                                          ((8192 - col_w) // 16).cast(asc.uint16), 0)
            for s1 in asc.static_range(4):
                gn.set_global_buffer(normed + r_off * 8192 + s1 * 2048 + col0)
                asc.data_copy(normed_b[s1 * cnt1:], gn, n_params)
        asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
        if r_cnt > 0:
            cnt1 = r_cnt * col_w
            cnt4 = cnt1 * 4
            for s0 in asc.static_range(4):
                gws.set_global_buffer(ws_core + s0 * ws_stride + r_off * col_w)
                asc.data_copy(logits_b[s0 * cnt1:], gws, count=cnt1)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(gates_f, logits_b, asc.RoundMode.CAST_NONE, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(gates_f, gates_f, -1.0, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(gates_f, gates_f, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(gates_f, gates_f, 1.0, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(gates_f, one_f, gates_f, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(logits_b, gates_f, asc.RoundMode.CAST_RINT, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(normed_b, normed_b, logits_b, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(gates_f, normed_b, asc.RoundMode.CAST_NONE, count=cnt4)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(gates_f, gates_f, gates_f[2 * cnt1:], count=2 * cnt1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(gates_f, gates_f, gates_f[cnt1:], count=cnt1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(gates_f, gates_f, 0.25, count=cnt1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(out_b, gates_f, asc.RoundMode.CAST_RINT, count=cnt1)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            go.set_global_buffer(out + r_off * 2048 + col0)
            asc.data_copy(
                go, out_b,
                asc.DataCopyParams(r_cnt.cast(asc.uint16), w_u.cast(asc.uint16), 0,
                                   ((2048 - col_w) // 16).cast(asc.uint16)))
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def fused_mix_up(normed, low, weight_up):
    """Fused MIX_AIC_1_2 up-projection (8192x256) and 4-stream hyper-connection mix."""
    import torch

    rows = low.numel() // 256
    x = low.reshape(rows, 256).contiguous()
    n = normed.reshape(rows, 8192).contiguous()
    out = normed.new_empty((*normed.shape[:-1], 2048))
    dev = x.device
    ws_key = (dev, stream_id(dev))
    ws = _HC_MIX_WS.get(ws_key)
    if ws is None:
        ws = torch.empty((28, 2, 4, 64, 256), dtype=torch.bfloat16, device=dev)
        _HC_MIX_WS[ws_key] = ws
    if 0 < rows <= 64:
        mpad = 16 if rows <= 16 else (32 if rows <= 32 else 64)
        launch_mix(_mix_hc_up_decode, 28, (x, weight_up, n, ws, out.view(rows, 2048)), (mpad, ), (rows, ))
    elif rows > 64:
        launch_mix(_mix_hc_up_c256, 28, (x, weight_up, n, ws, out.view(rows, 2048)), (), (rows, ))
    return out


def project_gates(connection, x, parts):
    import torch
    from ..linear.cube_tile import prefill_projection
    from ..linear.routed_projection import project_shared
    from ..linear.split_projection import _tail_tiles, project_partials, split_product

    packed = connection.pyasc_gate_weights
    rows = x.reshape(-1, 8192).contiguous()
    if parts == 8 and 0 < len(rows) <= 64 and packed.shape == (272, 8192):
        mpad = 16 if len(rows) <= 16 else (32 if len(rows) <= 32 else 64)
        logits = torch.empty((8, len(rows), 272), dtype=torch.float32, device=rows.device)
        launch(_hc_down_split8, 24, (rows, packed, logits), (mpad, ), dimensions=(len(rows), ))
    elif parts == 1 and len(rows) >= 65 and packed.shape == (272, 8192) and len(rows) * 8192 < (1 << 30):
        logits = prefill_projection(rows, packed)
    elif parts is None:
        logits = project_shared(rows, packed)
        tail = (len(rows) // 256) % 28
        for row, _ in _tail_tiles(len(rows), 256):
            split_product(rows[row:row + 256], packed[:256], None, 28 // tail, logits[row:row + 256, :256])
        parts = 1
    elif parts == 1:
        logits = project_shared(rows, packed)
    else:
        logits = project_partials(rows, packed, None, parts)
    low = x.new_empty((*x.shape[:-1], 256))
    gates = x.new_empty((*x.shape[:-1], 4))
    for first in range(0, len(rows), 65535):
        count = min(len(rows) - first, 65535)
        if count <= _ROW_KERNEL_MAX_TOKENS:
            launch(_activate_packed, count, (logits, low, gates), (parts, ), dimensions=(len(rows), first))
            continue
        per = -(-count // 448)
        launch(_activate_rows, -(-count // per), (logits, low, gates), (parts, 2),
               dimensions=(len(rows), first, count, per))
    return low, gates
