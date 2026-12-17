# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bilinear learned patch positions and axial RoPE lookup for Qwen4 vision."""

import asc
import torch
from asc.runtime import config
from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _visual_position(
    x: asc.GlobalAddress,
    pos: asc.GlobalAddress,
    angles: asc.GlobalAddress,
    dst: asc.GlobalAddress,
    cosine: asc.GlobalAddress,
    sine: asc.GlobalAddress,
    height: int,
    width: int,
    first: int,
    side: asc.ConstExpr[int],
):
    row = asc.get_block_idx()
    idx = (row + first) % (height * width)
    h = idx // (width * 2) * 2 + idx // 2 % 2
    w = idx // 4 % (width // 2) * 2 + idx % 2
    hy = (h * (side - 1)).cast(asc.float32) / (height - 1).cast(asc.float32)
    wx = (w * (side - 1)).cast(asc.float32) / (width - 1).cast(asc.float32)
    h0 = hy.cast(asc.int32)
    w0 = wx.cast(asc.int32)
    h1 = (h0 + 1).min(side - 1)
    w1 = (w0 + 1).min(side - 1)
    ah = 1.0 - (hy - h0.cast(asc.float32))
    bh = 1.0 - ((h0 + 1).cast(asc.float32) - hy)
    aw = 1.0 - (wx - w0.cast(asc.float32))
    bw = 1.0 - ((w0 + 1).cast(asc.float32) - wx)
    src, table, trig, out, co, si = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    src.set_global_buffer(x + row * 1152)
    table.set_global_buffer(pos)
    trig.set_global_buffer(angles)
    out.set_global_buffer(dst + row * 1152)
    co.set_global_buffer(cosine + row * 72)
    si.set_global_buffer(sine + row * 72)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (33792 B; 4 bilinear corners x 1152 vision hidden = 4608, axial trig = 144 = 2x72):
    #   fp32 value(4608)/axis(144)/other(144), bf16 raw[9856:] (4x1152 corners) + patch(1152).
    pipe.init_buffer(buf, 33792)
    value = buf.get(asc.float32)
    axis = value[4608:]
    other = axis[144:]
    raw = buf.get(asc.bfloat16)[9856:]
    patch = raw[4608:]
    asc.data_copy(raw, table[(h0 * side + w0) * 1152:], count=1152)
    asc.data_copy(raw[1152:], table[(h0 * side + w1) * 1152:], count=1152)
    asc.data_copy(raw[2304:], table[(h1 * side + w0) * 1152:], count=1152)
    asc.data_copy(raw[3456:], table[(h1 * side + w1) * 1152:], count=1152)
    asc.data_copy(patch, src, count=1152)
    asc.data_copy(axis, trig[h * 288:], count=144)
    asc.data_copy(other, trig[w * 288 + 144:], count=144)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=4608)
    asc.add(axis, axis, other, count=144)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(value, value, ah * aw, count=1152)
    asc.muls(value[1152:], value[1152:], ah * bw, count=1152)
    asc.muls(value[2304:], value[2304:], bh * aw, count=1152)
    asc.muls(value[3456:], value[3456:], bh * bw, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The model reduces taps in pairs (0, 2) and (1, 3), then rounds to BF16.
    asc.add(value, value, value[2304:], count=1152)
    asc.add(value[1152:], value[1152:], value[3456:], count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(value, value, value[1152:], count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=1152)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(raw, raw, patch, count=1152)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=1152)
    asc.data_copy(co, axis, count=72)
    asc.data_copy(si, axis[72:], count=72)


def axial_table(rotary, size):
    # Split axial frequencies into complementary 72-wide rows for one device gather.
    freq = torch.arange(size, device=rotary.inv_freq.device, dtype=torch.float32)[:, None] * rotary.inv_freq.float()
    pieces = []
    c, s = freq.cos() * rotary.attention_scaling, freq.sin() * rotary.attention_scaling
    zero = torch.zeros_like(c)
    for height in [True, False]:
        for v in [c, s]:
            half = torch.cat((v, zero) if height else (zero, v), dim=1)
            pieces.extend((half, half))
    return torch.cat(pieces, dim=1).contiguous()


def add_positions(x, emb, angles, grids):
    out = torch.empty_like(x)
    cos = torch.empty((len(x), 72), device=x.device, dtype=torch.float32)
    sin = torch.empty_like(cos)
    first = 0
    for t, h, w in grids:
        for j in range(0, t * h * w, 65535):
            count = min(65535, t * h * w - j)
            i = first + j
            launch(_visual_position, count, (x[i:], emb, angles, out[i:], cos[i:], sin[i:]), (48, ),
                   dimensions=(h, w, j))
        first += t * h * w
    return out, (cos, sin)
