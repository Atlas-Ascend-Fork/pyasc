# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Group-wise RMSNorm for Qwen4's four residual streams."""

import asc
import asc.runtime.config as config
import torch

from ..runtime.launch import launch
from .norm_tiling import reduction_plan


@asc.jit
def _row_sum(work, sums, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
             levels: asc.ConstExpr[int]):
    tmp = sums[128:]
    if family == 3:
        asc.add(work, work, work[512:], count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(work[512:], work[1024:], work[1536:], count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    elif span < 2048:
        asc.add(work, work, work[span:], count=2048 - span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    parts = span // tile
    base = 64 << levels
    if tile > base:
        for group in asc.static_range(parts):
            pos = group * tile
            asc.add(work[pos:], work[pos:], work[pos + base:], count=tile - base)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for level in asc.static_range(levels):
        half = base >> (level + 1)
        for group in asc.static_range(parts):
            pos = group * tile
            asc.add(work[pos:], work[pos:], work[pos + half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if family == 0:
        # This shape combines the two 64-lane vectors before the horizontal sum.
        asc.add(work, work, work[1024:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(sums, work, tmp, count=64)
    else:
        for group in asc.static_range(parts):
            asc.reduce_sum(sums[group * 8:], work[group * tile:], tmp[group * 32:], count=64)
        if span % tile:
            asc.reduce_sum(sums[parts * 8:], work[parts * tile:], tmp[parts * 32:], count=span % tile)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    total = sums.get_value(0)
    partials = (span + tile - 1) // tile
    if family != 0 and partials == 2:
        total = total + sums.get_value(8)
    elif partials == 4:
        if family == 2:
            total = (total + sums.get_value(16)) + (sums.get_value(8) + sums.get_value(24))
        else:
            total = (total + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
    elif partials == 8:
        if family == 2:
            first = (total + sums.get_value(32)) + (sums.get_value(16) + sums.get_value(48))
            second = (sums.get_value(8) + sums.get_value(40)) + (sums.get_value(24) + sums.get_value(56))
        else:
            first = (total + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
            second = (sums.get_value(32) + sums.get_value(40)) + (sums.get_value(48) + sums.get_value(56))
        total = first + second
    elif partials == 16:
        for group in asc.static_range(8):
            sums.set_value(group * 8, sums.get_value(group * 16) + sums.get_value(group * 16 + 8))
        for group in asc.static_range(4):
            sums.set_value(group * 8, sums.get_value(group * 16) + sums.get_value(group * 16 + 8))
        total = (sums.get_value(0) + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
    return total


@asc.jit
def _normalize(x, work, sums, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
               levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    asc.mul(work, x, x, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    total = _row_sum(work, sums, family, span, tile, levels)
    sums.set_value(0, total / 2048.0 + eps)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.sqrt(sums, sums, count=1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.muls(x, x, 1.0 / sums.get_value(0), count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _norm(src: asc.GlobalAddress, scale: asc.GlobalAddress, dst: asc.GlobalAddress, input_pitch: int,
          width: asc.ConstExpr[int], groups: asc.ConstExpr[int], family: asc.ConstExpr[int], span: asc.ConstExpr[int],
          tile: asc.ConstExpr[int], levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    row = asc.get_block_idx()
    inp, weight, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + (row // groups) * input_pitch + (row % groups) * width)
    weight.set_global_buffer(scale + (row % groups) * width)
    out.set_global_buffer(dst + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 18)
    x = buf.get(asc.float32)
    w = x[width:]
    raw = buf.get(asc.bfloat16)[4 * width:]
    asc.data_copy(raw, inp, count=width)
    asc.data_copy(w, weight, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize(x, x[3 * width:], x[4 * width:], family, span, tile, levels, eps)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, w, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=width)


@asc.jit
def _row_partial(work, sums, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                 levels: asc.ConstExpr[int]):
    """`_row_sum` up to the vector partial sums, without the scalar stage (so the scalar syncs of
    several rows can be batched)."""
    tmp = sums[128:]
    if family == 3:
        asc.add(work, work, work[512:], count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(work[512:], work[1024:], work[1536:], count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    elif span < 2048:
        asc.add(work, work, work[span:], count=2048 - span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    parts = span // tile
    base = 64 << levels
    if tile > base:
        for group in asc.static_range(parts):
            pos = group * tile
            asc.add(work[pos:], work[pos:], work[pos + base:], count=tile - base)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for level in asc.static_range(levels):
        half = base >> (level + 1)
        for group in asc.static_range(parts):
            pos = group * tile
            asc.add(work[pos:], work[pos:], work[pos + half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if family == 0:
        # This shape combines the two 64-lane vectors before the horizontal sum.
        asc.add(work, work, work[1024:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(sums, work, tmp, count=64)
    else:
        for group in asc.static_range(parts):
            asc.reduce_sum(sums[group * 8:], work[group * tile:], tmp[group * 32:], count=64)
        if span % tile:
            asc.reduce_sum(sums[parts * 8:], work[parts * tile:], tmp[parts * 32:], count=span % tile)


@asc.jit
def _reduce_total(sums, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                  levels: asc.ConstExpr[int]):
    """The scalar stage of `_row_sum`, on one row's sums slot (same combination order)."""
    total = sums.get_value(0)
    partials = (span + tile - 1) // tile
    if family != 0 and partials == 2:
        total = total + sums.get_value(8)
    elif partials == 4:
        if family == 2:
            total = (total + sums.get_value(16)) + (sums.get_value(8) + sums.get_value(24))
        else:
            total = (total + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
    elif partials == 8:
        if family == 2:
            first = (total + sums.get_value(32)) + (sums.get_value(16) + sums.get_value(48))
            second = (sums.get_value(8) + sums.get_value(40)) + (sums.get_value(24) + sums.get_value(56))
        else:
            first = (total + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
            second = (sums.get_value(32) + sums.get_value(40)) + (sums.get_value(48) + sums.get_value(56))
        total = first + second
    elif partials == 16:
        for group in asc.static_range(8):
            sums.set_value(group * 8, sums.get_value(group * 16) + sums.get_value(group * 16 + 8))
        for group in asc.static_range(4):
            sums.set_value(group * 8, sums.get_value(group * 16) + sums.get_value(group * 16 + 8))
        total = (sums.get_value(0) + sums.get_value(8)) + (sums.get_value(16) + sums.get_value(24))
    return total


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _norm_rows(src: asc.GlobalAddress, scale: asc.GlobalAddress, dst: asc.GlobalAddress, input_pitch: int, rows: int,
               per_block: int, width: asc.ConstExpr[int], groups: asc.ConstExpr[int], family: asc.ConstExpr[int],
               span: asc.ConstExpr[int], tile: asc.ConstExpr[int], levels: asc.ConstExpr[int],
               eps: asc.ConstExpr[float], depth: asc.ConstExpr[int], pack: asc.ConstExpr[int],
               slot: asc.ConstExpr[int]):
    """`_norm` with `per_block` rows per block, `pack` rows per queue element and the scalar
    RMS stage batched over those rows (one sync set per group instead of one per row).
    The per-element arithmetic and its order are those of `_norm`, so the outputs match bit-exactly."""
    first = asc.get_block_idx() * per_block
    inp, weight, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    weight.set_global_buffer(scale)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=width * 2 * pack)
    pipe.init_buffer(que=outbox, num=depth, len=width * 2 * pack)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # FP32 layout: the scales of all four streams, then the group's activation rows, then the group's
    # square rows, then one sums slot per group member, then the group's RMS values.
    pipe.init_buffer(buf, (groups + 2 * pack) * width * 4 + pack * slot * 4 + pack * 4)
    scales = buf.get(asc.float32)
    square = scales[(groups + pack) * width:]
    sums = square[pack * width:]
    inverse = square[pack * width + pack * slot:]
    asc.data_copy(scales, weight, count=groups * width)
    for member in asc.static_range(pack):
        inverse.set_value(member, 1.0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    xbig = scales[groups * width:]
    for head in asc.range(0, per_block, pack):
        raw = inbox.alloc_tensor(asc.bfloat16)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.data_copy(raw[member * width:], inp[(row // groups) * input_pitch + (row % groups) * width:],
                              count=width)
        inbox.enque(raw)
        data = inbox.deque(asc.bfloat16)
        active = rows - first - head
        asc.cast(xbig, data, asc.RoundMode.CAST_NONE, count=pack * width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(square, xbig, xbig, count=pack * width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for member in asc.static_range(pack):
            if member < active:
                _row_partial(square[member * width:], sums[member * slot:], family, span, tile, levels)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for member in asc.static_range(pack):
            if member < active:
                total = _reduce_total(sums[member * slot:], family, span, tile, levels)
                inverse.set_value(member, total / 2048.0 + eps)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.sqrt(inverse, inverse, count=pack)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        result = outbox.alloc_tensor(asc.bfloat16)
        for member in asc.static_range(pack):
            if member < active:
                x = xbig[member * width:]
                asc.muls(x, x, 1.0 / inverse.get_value(member), count=width)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(x, x, scales[((first + head + member) % groups) * width:], count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result, xbig, asc.RoundMode.CAST_RINT, count=pack * width)
        outbox.enque(result)
        inbox.free_tensor(data)
        done = outbox.deque(asc.bfloat16)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.data_copy(out[row * width:], done[member * width:], count=width)
        outbox.free_tensor(done)


def _rows_per_block(rows, target=448):
    return max(1, -(-rows // target))


def group_norm(x, scale, eps):
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != 8192:
        raise ValueError("Expected four 2048-wide BF16 residual streams on NPU")
    if scale.shape != (8192, ) or scale.device != x.device or scale.dtype != torch.float32:
        raise ValueError("Expected 8192 FP32 scales on the input device")
    rows = x.reshape(-1, 8192)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    tokens = x.numel() // 8192
    scale = scale.contiguous()
    constants = (2048, 4, *reduction_plan(tokens), eps)
    output = x.new_empty(x.shape)
    stride = rows.stride(0)
    if tokens <= 64:
        # Decode-sized inputs are latency-bound: the one-row kernel is not slower there.
        if tokens:
            launch(_norm, tokens * 4, (rows, scale, output), constants, dimensions=(stride, ))
        return output
    depth, pack, slot = 3, 4, 768

    def run(part, part_out, count):
        rows = count * 4
        per = max(pack, min(24, _rows_per_block(rows, 224)))
        per = -(-per // pack) * pack
        launch(_norm_rows, -(-rows // per), (part, scale, part_out), (*constants, depth, pack, slot),
               dimensions=(stride, rows, per))

    if tokens <= 16383:
        run(rows, output, tokens)
        return output
    # Chunk on token boundaries so block zero always sees the first group's scale.
    dst = output.view(-1, 8192)
    for start in range(0, tokens, 16383):
        inp = rows[start:start + 16383]
        run(inp, dst[start:], len(inp))
    return output


def residual_norm_forward(self, x):
    return group_norm(x, self.pyasc_scale, self.eps)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _inject_normalize(base: asc.GlobalAddress, branch: asc.GlobalAddress, gates: asc.GlobalAddress,
                      scale: asc.GlobalAddress, residual_out: asc.GlobalAddress, norm_out: asc.GlobalAddress,
                      family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                      levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    row = asc.get_block_idx()
    before, delta, factors = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scales, residual, normalized = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    before.set_global_buffer(base + row * 2048)
    delta.set_global_buffer(branch + (row // 4) * 2048)
    factors.set_global_buffer(gates)
    scales.set_global_buffer(scale + (row % 4) * 2048)
    residual.set_global_buffer(residual_out + row * 2048)
    normalized.set_global_buffer(norm_out + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 40960)
    x = buf.get(asc.float32)
    w = x[2048:]
    work = x[4096:]
    sums = x[6144:]
    raw = buf.get(asc.bfloat16)[14336:]
    term = raw[2048:]
    factor = term[2048:]
    asc.data_copy(raw, before, count=2048)
    asc.data_copy(term, delta, count=2048)
    asc.data_copy(w, scales, count=2048)
    asc.duplicate(factor.reinterpret_cast(asc.int16), factors.get_value(row), count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(term, term, factor, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(raw, raw, term, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(residual, raw, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize(x, work, sums, family, span, tile, levels, eps)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, w, count=2048)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(term, x, asc.RoundMode.CAST_RINT, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(normalized, term, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _inject_rows(base: asc.GlobalAddress, branch: asc.GlobalAddress, gates: asc.GlobalAddress, scale: asc.GlobalAddress,
                 residual_out: asc.GlobalAddress, norm_out: asc.GlobalAddress, rows: int, per_block: int,
                 family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                 levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], depth: asc.ConstExpr[int],
                 out_depth: asc.ConstExpr[int], pack: asc.ConstExpr[int], slot: asc.ConstExpr[int]):
    """`_inject_normalize` with `per_block` rows per block, `pack` rows per queue element and the scalar
    RMS stage batched over each group. The per-element arithmetic and its order are those of
    `_inject_normalize`, so both outputs match bit-exactly. The queue element holds the `pack` rows
    before, then the `pack` deltas, so the residual rows are one contiguous FP32 conversion."""
    first = asc.get_block_idx() * per_block
    before, delta, factors = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scales_g, residual_g, normalized_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    before.set_global_buffer(base)
    delta.set_global_buffer(branch)
    factors.set_global_buffer(gates)
    scales_g.set_global_buffer(scale)
    residual_g.set_global_buffer(residual_out)
    normalized_g.set_global_buffer(norm_out)
    pipe = asc.TPipe()
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=pack * 4096 * 2)
    pipe.init_buffer(que=outbox, num=out_depth, len=pack * 2048 * 2)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # BF16 tail: the group's residual rows, then the duplicated gate of the current row. The residual
    # rows leave through plain MTE3 copies (one pipe barrier per group orders them against the reuse
    # of the region); only the normalized rows go through the outbox queue.
    pipe.init_buffer(buf, (pack + 5) * 2048 * 4 + pack * slot * 4 + 32 + 2 * 4096 + pack * 2048 * 2)
    scales = buf.get(asc.float32)
    x = scales[4 * 2048:]
    work = x[pack * 2048:]
    sums = work[2048:]
    inverse = sums[pack * slot:]
    residual_ub = buf.get(asc.bfloat16)[(4 + pack) * 2048 * 2 + 2048 * 2 + pack * slot * 2 + 16:]
    term = buf.get(asc.bfloat16)[(4 + pack) * 2048 * 2 + 2048 * 2 + pack * slot * 2 + 16 + pack * 2048:]
    factor = buf.get(asc.bfloat16)[(4 + pack) * 2048 * 2 + 2048 * 2 + pack * slot * 2 + 16 + pack * 2048 + 2048:]
    asc.data_copy(scales, scales_g, count=4 * 2048)
    for member in asc.static_range(pack):
        inverse.set_value(member, 1.0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for head in asc.range(0, per_block, pack):
        # The inbox element only receives MTE copies: vector results go to the VECCALC region, whose
        # reuse is ordered by the MTE3 barrier below (a V write into the VECIN tensor would race the
        # deque, whose flag only tracks the MTE2 copies).
        asc.pipe_barrier(asc.PipeID.PIPE_MTE3)
        raw = inbox.alloc_tensor(asc.bfloat16)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.data_copy(raw[member * 2048:], before[row * 2048:], count=2048)
                asc.data_copy(raw[(pack + member) * 2048:], delta[(row // 4) * 2048:], count=2048)
        inbox.enque(raw)
        data = inbox.deque(asc.bfloat16)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.duplicate(factor.reinterpret_cast(asc.int16), factors.get_value(row), count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(term, data[(pack + member) * 2048:], factor, count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(residual_ub[member * 2048:], data[member * 2048:], term, count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.data_copy(residual_g[row * 2048:], residual_ub[member * 2048:], count=2048)
        asc.cast(x, residual_ub, asc.RoundMode.CAST_NONE, count=pack * 2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.mul(work, x[member * 2048:], x[member * 2048:], count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _row_partial(work, sums[member * slot:], family, span, tile, levels)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                total = _reduce_total(sums[member * slot:], family, span, tile, levels)
                inverse.set_value(member, total / 2048.0 + eps)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.sqrt(inverse, inverse, count=pack)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.muls(x[member * 2048:], x[member * 2048:], 1.0 / inverse.get_value(member), count=2048)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(x[member * 2048:], x[member * 2048:], scales[(row % 4) * 2048:], count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        normed = outbox.alloc_tensor(asc.bfloat16)
        asc.cast(normed, x, asc.RoundMode.CAST_RINT, count=pack * 2048)
        outbox.enque(normed)
        inbox.free_tensor(data)
        finished = outbox.deque(asc.bfloat16)
        for member in asc.static_range(pack):
            row = first + head + member
            if row < rows:
                asc.data_copy(normalized_g[row * 2048:], finished[member * 2048:], count=2048)
        outbox.free_tensor(finished)


def inject_norm(base, branch, gates, norm):
    """Compute the residual and the next sublayer's normalized input in one launch."""
    base, branch = base.contiguous(), branch.contiguous()
    factors = gates.contiguous().view(torch.int16)
    residual, normalized = torch.empty_like(base), torch.empty_like(base)
    tokens = base.numel() // 8192
    constants = (*reduction_plan(tokens), norm.eps)
    if tokens <= 64:
        # Decode-sized inputs are latency-bound: the one-row kernel is not slower there.
        if 0 < tokens <= 16383:
            launch(_inject_normalize, tokens * 4, (base, branch, factors, norm.pyasc_scale, residual, normalized),
                   constants)
        elif tokens:
            base, branch, factors = base.view(-1, 8192), branch.view(-1, 2048), factors.view(-1, 4)
            raw, out = residual.view(-1, 8192), normalized.view(-1, 8192)
            for start in range(0, tokens, 16383):
                part = base[start:start + 16383]
                launch(_inject_normalize,
                       len(part) * 4,
                       (part, branch[start:], factors[start:], norm.pyasc_scale, raw[start:], out[start:]), constants)
        return residual, normalized
    depth, out_depth, pack, slot = 2, 4, 4, 768

    def run(part_base, part_branch, part_factors, part_residual, part_normalized, count):
        rows = count * 4
        per = max(pack, min(24, _rows_per_block(rows, 224)))
        per = -(-per // pack) * pack
        launch(_inject_rows, -(-rows // per),
               (part_base, part_branch, part_factors, norm.pyasc_scale, part_residual, part_normalized),
               (*constants, depth, out_depth, pack, slot), dimensions=(rows, per))

    if tokens <= 16383:
        run(base, branch, factors, residual, normalized, tokens)
        return residual, normalized
    base, branch, factors = base.view(-1, 8192), branch.view(-1, 2048), factors.view(-1, 4)
    raw, out = residual.view(-1, 8192), normalized.view(-1, 8192)
    for start in range(0, tokens, 16383):
        run(base[start:start + 16383], branch[start:], factors[start:], raw[start:], out[start:],
            min(16383, tokens - start))
    return residual, normalized
