# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 mixing and residual injection for Qwen4's four hyper-connection streams."""

import asc
from asc.runtime import config

from ..runtime.launch import launch

# Up to this many work items the block-per-item kernels are as fast: decode is latency-bound.
_ROW_KERNEL_MAX_ITEMS = 64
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
def _mix_rows(normed: asc.GlobalAddress, gate: asc.GlobalAddress, output: asc.GlobalAddress, valid: asc.GlobalAddress,
              items: int, per_block: int, width: asc.ConstExpr[int], masked: asc.ConstExpr[bool],
              depth: asc.ConstExpr[int]):
    """`per_block` stripes of `width` columns per block, one queue element per stripe; the per-element
    arithmetic is identical to `_mix`."""
    first = asc.get_block_idx() * per_block
    x, g, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(normed)
    g.set_global_buffer(gate)
    dst.set_global_buffer(output)
    pipe = asc.TPipe()
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=8 * width * 2)
    pipe.init_buffer(que=outbox, num=depth, len=width * 2)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 48 * width)
    gates = buf.get(asc.float32)
    one = gates[4 * width:]
    logits = buf.get(asc.bfloat16)[16 * width:]
    flags = asc.GlobalTensor()
    flags.set_global_buffer(valid)
    count = 4 * width
    for index in asc.range(per_block):
        item = first + index
        if item < items:
            row = item // (2048 // width)
            stripe = (item % (2048 // width)) * width
            inbox_tensor = inbox.alloc_tensor(asc.bfloat16)
            params = asc.DataCopyParams(4, width // 16, (2048 - width) // 16, 0)
            asc.data_copy(inbox_tensor, g[row * 8192 + stripe:], params)
            asc.data_copy(inbox_tensor[4 * width:], x[row * 8192 + stripe:], params)
            inbox.enque(inbox_tensor)
            data = inbox.deque(asc.bfloat16)
            raw = data[4 * width:]
            out = outbox.alloc_tensor(asc.bfloat16)
            asc.cast(gates, data, asc.RoundMode.CAST_NONE, count=count)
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
                if flags.get_value(row) == 0:
                    asc.muls(gates, gates, 0., count=width)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(out, gates, asc.RoundMode.CAST_RINT, count=width)
            outbox.enque(out)
            inbox.free_tensor(data)
            result = outbox.deque(asc.bfloat16)
            asc.data_copy(dst[row * 2048 + stripe:], result, count=width)
            outbox.free_tensor(result)


def _mix_chunk(normed, logits, out, valid, tokens, masked):
    if tokens < 16:
        launch(_mix, tokens * 8, (normed, logits, out, valid), (256, masked))
        return
    if tokens <= _ROW_KERNEL_MAX_TOKENS:
        launch(_mix, tokens, (normed, logits, out, valid), (2048, masked))
        return
    # One 2048-column stripe per item with the deepest queue that fits UB; the arithmetic per item is the original one.
    per = -(-tokens // 448)
    launch(_mix_rows, -(-tokens // per), (normed, logits, out, valid), (2048, masked, 4), dimensions=(tokens, per))


def mix_streams(normed, logits, mask=None):
    tokens = normed.numel() // 8192
    stripes = 2048 // (256 if tokens < 16 else 2048)
    limit = 65535 // stripes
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
                # `project_shared` already returns BF16 rows; the old kernel copies them unchanged.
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


def project_gates(connection, x, parts):
    from ..linear.routed_projection import project_shared
    from ..linear.split_projection import _tail_tiles, project_partials, split_product

    packed = connection.pyasc_gate_weights
    rows = x.reshape(-1, 8192).contiguous()
    if parts is None:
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
