# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 activation and four-stream mixing on the 950PR vector cores."""
import torch
import torch.nn.functional as F

import asc
import asc.runtime.config as config
from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def activation_tiles(source: asc.GlobalAddress, output: asc.GlobalAddress, scale: float, gain: float,
                     silu: asc.ConstExpr[bool], lexical: asc.ConstExpr[bool], tile: asc.ConstExpr[int], start: int):
    row = start + asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + row * tile)
    dst.set_global_buffer(output + row * tile)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 14)
    x = buf.get(asc.float32)
    y, one = x[tile:], x[2 * tile:]
    raw = buf.get(asc.bfloat16)[6 * tile:]
    asc.data_copy(raw, src, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.duplicate(one, 1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, scale, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if lexical:
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.abs(y, x, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.maxs(y, y, 9.98377799987793e-7, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sqrt(y, y, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, y, asc.RoundMode.CAST_RINT, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(y, raw, asc.RoundMode.CAST_NONE, count=tile)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for element in asc.range(tile):
            sign = x.get_value(element)
            if sign < 0:
                x.set_value(element, 0.0 - y.get_value(element))
            elif sign > 0:
                x.set_value(element, y.get_value(element))
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.muls(y, x, -1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(y, y, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(y, y, 1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if silu:
        asc.div(y, x, y, count=tile)
    else:
        asc.div(y, one, y, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(y, y, gain, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, y, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=tile)


def activation(x, *, silu=False, scale=1.0, gain=1.0, lexical=False):
    tile = 16 if x.numel() < 256 else 256
    flat = x.reshape(-1).contiguous()
    if flat.numel() % tile:
        flat = F.pad(flat, (0, -len(flat) % tile))
    out = torch.empty_like(flat)
    launch_rows(activation_tiles, len(out) // tile, flat, out, scale, gain, silu, lexical, tile)
    return out[:x.numel()].view_as(x)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def mix_streams(source: asc.GlobalAddress, gates: asc.GlobalAddress, dest: asc.GlobalAddress, start: int):
    row = asc.get_block_idx() + start
    first = row // 8 * 8192 + row % 8 * 256
    a, b, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(source + first)
    b.set_global_buffer(gates + first)
    out.set_global_buffer(dest + row * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 256 * 24)
    x = buf.get(asc.float32)
    y, sums = x[256:], x[512:]
    raw = buf.get(asc.bfloat16)[2048:]
    for i in asc.range(4):
        asc.data_copy(raw, a[i * 2048:], count=256)
        asc.data_copy(raw[256:], b[i * 2048:], count=256)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=256)
        asc.cast(y, raw[256:], asc.RoundMode.CAST_NONE, count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, y, count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        lane = (i % 2) * 256
        if i < 2:
            asc.muls(sums[lane:], x, 1.0, count=256)
        else:
            asc.add(sums[lane:], sums[lane:], x, count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.add(sums, sums, sums[256:], count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(sums, sums, 0.25, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, sums, asc.RoundMode.CAST_RINT, count=256)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=256)


def gated_residual(self, hyper_input):
    if hyper_input.size(-1) != 8192:
        raise ValueError("Expected four 2048-channel residual streams")
    normed = self.hc_norm(hyper_input)
    low = activation(self.input_mix_weight_down(normed), scale=0.25, silu=True)
    gates = activation(self.input_mix_weight_up(low))
    mixed = normed.new_empty((*normed.shape[:-1], 2048))
    launch_rows(mix_streams, mixed.numel() // 256, normed.contiguous(), gates, mixed)
    if self.block_inject_weight is None:
        return mixed
    return mixed, hyper_input, activation(self.block_inject_weight(normed), scale=0.25, gain=2.0)
