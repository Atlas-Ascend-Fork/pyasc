# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    # UB layout (width*18 B): fp32 x/w (2*w), bf16 raw at [4*w..] (w), plus fp32 work/sums at x[3*w/4*w].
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
def _reduce_total(sums, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int]):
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
    # 4-deep VECIN/VECOUT queues hold `pack` BF16 rows (width*2*pack B each).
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
                total = _reduce_total(sums[member * slot:], family, span, tile)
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


def group_norm(x, scale, eps, *, reduction_rows=None):
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != 8192:
        raise ValueError("Expected four 2048-wide BF16 residual streams on NPU")
    if scale.shape != (8192, ) or scale.device != x.device or scale.dtype != torch.float32:
        raise ValueError("Expected 8192 FP32 scales on the input device")
    rows = x.reshape(-1, 8192)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    tokens = x.numel() // 8192
    scale = scale.contiguous()
    constants = (2048, 4, *reduction_plan(reduction_rows or tokens), eps)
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
    # UB layout (40960 B; 2048-dim stream): fp32 x/w/work/sums (7168 fp32 = 28672 B),
    # bf16[14336..]: raw(2048), term(2048), factor(2048) = 12288 B.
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


@asc.jit
def _row_partial_4(work4, sums4, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                   levels: asc.ConstExpr[int]):
    if family == 3:
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            asc.add(w, w, w[512:], count=512)
            asc.add(w[512:], w[1024:], w[1536:], count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    elif span < 2048:
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            asc.add(w, w, w[span:], count=2048 - span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    parts = span // tile
    base = 64 << levels
    if tile > base:
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            for group in asc.static_range(parts):
                pos = group * tile
                asc.add(w[pos:], w[pos:], w[pos + base:], count=tile - base)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for level in asc.static_range(levels):
        half = base >> (level + 1)
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            for group in asc.static_range(parts):
                pos = group * tile
                asc.add(w[pos:], w[pos:], w[pos + half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if family == 0:
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            asc.add(w, w, w[1024:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for m in asc.static_range(4):
            s = sums4[m * 768:]
            asc.reduce_sum(s, work4[m * 2048:], s[128:], count=64)
    else:
        for m in asc.static_range(4):
            w = work4[m * 2048:]
            s = sums4[m * 768:]
            for group in asc.static_range(parts):
                asc.reduce_sum(s[group * 8:], w[group * tile:], s[128 + group * 32:], count=64)
            if span % tile:
                asc.reduce_sum(s[parts * 8:], w[parts * tile:], s[128 + parts * 32:], count=span % tile)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _inject_norm_persistent(base: asc.GlobalAddress, branch: asc.GlobalAddress, gates: asc.GlobalAddress,
                            scale: asc.GlobalAddress, residual_out: asc.GlobalAddress, norm_out: asc.GlobalAddress,
                            tokens: int, family: asc.ConstExpr[int], span: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                            levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    before, delta, factors = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scales_g, residual_g, normalized_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scales_g.set_global_buffer(scale)

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (229376 B = 224 KiB; 4 streams x 2048 = 8192 elems/token):
    #   [0..110656 B) fp32 (27664 elems): scales(8192), x(8192), work4(8192), sums(4x768=3072), inv(16)
    #   bf16[55328..]: term(2048), factor(2048), ping-pong raw_in(2x10256=20512), res_out(2x8192), nrm_out(2x8192).
    pipe.init_buffer(buf, 229376)
    scales = buf.get(asc.float32)
    x = scales[8192:]
    work4 = x[8192:]
    sums = work4[8192:]
    inv = sums[3072:]
    term = buf.get(asc.bfloat16)[55328:]
    factor = term[2048:]
    raw_in = factor[2048:]
    res_out = raw_in[20512:]
    nrm_out = res_out[16384:]

    asc.data_copy(scales, scales_g, count=8192)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    per = tokens // bnum
    rem = tokens % bnum
    tok0 = bid * per + bid.min(rem)
    n_it = per + (1 if bid < rem else 0)

    if n_it > 0:
        before.set_global_buffer(base + tok0 * 8192)
        delta.set_global_buffer(branch + tok0 * 2048)
        factors.set_global_buffer(gates + tok0 * 4)
        asc.data_copy(raw_in, before, count=8192)
        asc.data_copy(raw_in[8192:], delta, count=2048)
        asc.data_copy_pad(raw_in[10240:].reinterpret_cast(asc.int16), factors, asc.DataCopyExtParams(1, 8, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int16))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.set_flag(asc.HardEvent.MTE2_S, 0)

    for it in asc.range(n_it):
        tok = tok0 + it
        bank = it % 2
        in_o = bank * 10256
        out_o = bank * 8192
        residual_g.set_global_buffer(residual_out + tok * 8192)
        normalized_g.set_global_buffer(norm_out + tok * 8192)

        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_S, bank)

        # Prefetch the next token into the alternate input bank before scalar V_S syncs block issue.
        if it + 1 < n_it:
            nb = 1 - bank
            n_in_o = nb * 10256
            ntok = tok + 1
            if it >= 1:
                asc.wait_flag(asc.HardEvent.V_MTE2, nb)
                asc.wait_flag(asc.HardEvent.S_MTE2, nb)
            before.set_global_buffer(base + ntok * 8192)
            delta.set_global_buffer(branch + ntok * 2048)
            factors.set_global_buffer(gates + ntok * 4)
            asc.data_copy(raw_in[n_in_o:], before, count=8192)
            asc.data_copy(raw_in[n_in_o + 8192:], delta, count=2048)
            asc.data_copy_pad(raw_in[n_in_o + 10240:].reinterpret_cast(asc.int16), factors,
                              asc.DataCopyExtParams(1, 8, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.int16))
            asc.set_flag(asc.HardEvent.MTE2_V, nb)
            asc.set_flag(asc.HardEvent.MTE2_S, nb)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        g_ub = raw_in[in_o + 10240:].reinterpret_cast(asc.int16)
        for member in asc.static_range(4):
            asc.duplicate(factor.reinterpret_cast(asc.int16), g_ub.get_value(member), count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(term, raw_in[in_o + 8192:], factor, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(res_out[out_o + member * 2048:], raw_in[in_o + member * 2048:], term, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
            asc.set_flag(asc.HardEvent.S_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(residual_g, res_out[out_o:], count=8192)

        asc.cast(x, res_out[out_o:], asc.RoundMode.CAST_NONE, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(work4, x, x, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _row_partial_4(work4, sums, family, span, tile, levels)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for m2 in asc.static_range(4):
            total = _reduce_total(sums[m2 * 768:], family, span, tile)
            inv.set_value(m2, total / 2048.0 + eps)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        asc.sqrt(inv, inv, count=4)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for m3 in asc.static_range(4):
            asc.muls(x[m3 * 2048:], x[m3 * 2048:], 1.0 / inv.get_value(m3), count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, scales, count=8192)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(nrm_out[out_o:], x, asc.RoundMode.CAST_RINT, count=8192)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(normalized_g, nrm_out[out_o:], count=8192)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def inject_norm(base, branch, gates, norm, *, reduction_rows=None):
    """Compute the residual and the next sublayer's normalized input in one launch."""
    base, branch = base.contiguous(), branch.contiguous()
    factors = gates.contiguous().view(torch.int16)
    residual, normalized = torch.empty_like(base), torch.empty_like(base)
    tokens = base.numel() // 8192
    constants = (*reduction_plan(reduction_rows or tokens), norm.eps)
    if tokens <= 16:
        # Small decode inputs are latency-bound: the one-row kernel is not slower there.
        if tokens:
            launch(_inject_normalize, tokens * 4, (base, branch, factors, norm.pyasc_scale, residual, normalized),
                   constants)
        return residual, normalized

    def run(part_base, part_branch, part_factors, part_residual, part_normalized, count):
        launch(_inject_norm_persistent, min(56, count),
               (part_base, part_branch, part_factors, norm.pyasc_scale, part_residual, part_normalized), constants,
               dimensions=(count, ))

    if tokens <= 16383:
        run(base, branch, factors, residual, normalized, tokens)
        return residual, normalized
    base, branch, factors = base.view(-1, 8192), branch.view(-1, 2048), factors.view(-1, 4)
    raw, out = residual.view(-1, 8192), normalized.view(-1, 8192)
    for start in range(0, tokens, 16383):
        run(base[start:start + 16383], branch[start:], factors[start:], raw[start:], out[start:],
            min(16383, tokens - start))
    return residual, normalized
