# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bilinear position embeddings and two-axis rotary embeddings for 72-channel vision heads."""
import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F

from .vision_kernels import launch_rows
from .cache_ops import copy_state


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def interpolate_position(table: asc.GlobalAddress, indices: asc.GlobalAddress, weights: asc.GlobalAddress,
                         dest: asc.GlobalAddress, width: asc.ConstExpr[int], start: int):
    row = start + asc.get_block_idx()
    src, ix, w, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(table)
    ix.set_global_buffer(indices + row * 4)
    w.set_global_buffer(weights + row * 4)
    out.set_global_buffer(dest + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 14)
    total = buf.get(asc.float32)
    other, term = total[width:], total[2 * width:]
    raw = buf.get(asc.bfloat16)[6 * width:]
    asc.duplicate(total, 0.0, count=width)
    asc.duplicate(other, 0.0, count=width)
    for tap in asc.range(4):
        index = ix.get_value(tap)
        coeff = w.get_value(tap)
        asc.data_copy(raw, src[index * width:], count=width)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(term, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(term, term, coeff, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if tap % 2 == 0:
            asc.add(total, total, term, count=width)
        else:
            asc.add(other, other, term, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.add(total, total, other, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, total, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=width)


def phase_table(module, extent):
    # These are input-independent model constants. Preserve the FP32 phase values
    # used by eager RoPE before rotating Q/K and rounding them to BF16.
    coords = torch.arange(extent, dtype=torch.float32, device=module.inv_freq.device)
    angles = coords[:, None] * module.inv_freq.float()
    return F.pad(torch.stack((angles.cos(), angles.sin()), dim=1), (0, 6))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def gather_axial_phases(table: asc.GlobalAddress, positions: asc.GlobalAddress, cosine: asc.GlobalAddress,
                        sine: asc.GlobalAddress, start: int):
    row = start + asc.get_block_idx()
    src, pos, cos, sin = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(table)
    pos.set_global_buffer(positions + row * 2)
    cos.set_global_buffer(cosine + row * 48)
    sin.set_global_buffer(sine + row * 48)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 384)
    phases = buf.get(asc.float32)
    asc.data_copy(phases, src[pos.get_value(0) * 48:], count=48)
    asc.data_copy(phases[48:], src[pos.get_value(1) * 48:], count=48)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(cos, phases, count=24)
    asc.data_copy(cos[24:], phases[48:], count=24)
    asc.data_copy(sin, phases[24:], count=24)
    asc.data_copy(sin[24:], phases[72:], count=24)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def fill_phase_tiles(freq: asc.GlobalAddress, dest: asc.GlobalAddress, base: int, length: int, start: int):
    first = (asc.get_block_idx() + start) * 16
    f, out = asc.GlobalTensor(), asc.GlobalTensor()
    f.set_global_buffer(freq)
    out.set_global_buffer(dest + (base + first) * 48)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 384 * 36)
    angles = buf.get(asc.float32)
    quad, factor, scratch = angles[384:], angles[768:], angles[1152:]
    square, cube, cos, sin = angles[1536:], angles[1920:], angles[2304:], angles[2688:]
    flags = angles[3072:].reinterpret_cast(asc.int32)
    for i in asc.range(16):
        for j in asc.range(24):
            coord = (base + first + i).cast(asc.float32)
            if j < 18:
                angles.set_value(i * 24 + j, coord * f.get_value(j))
            else:
                angles.set_value(i * 24 + j, 0.0)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    # Cody-Waite reduction. Keep every polynomial multiply-add fused to
    # reproduce the FP32 Sin/Cos used to construct the original phase bank.
    asc.duplicate(quad, 12582912.0, count=384)
    asc.duplicate(factor, 0.636619747, count=384)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(quad, angles, factor, count=384)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(quad, quad, -12582912.0, count=384)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(384):
        flags.set_value(i, quad.get_value(i).cast(asc.int32))
        original = angles.get_value(i)
        if original > 71476.0625:
            # For positive int32 coordinates the exponent is below 32.
            # Compute the fractional quadrant using three 32-bit limbs of 2/pi.
            bits = angles.reinterpret_cast(asc.int32).get_value(i).cast(asc.int64)
            e = ((bits >> 23) & 255) - 127
            limb = (bits * 0 + 1) << 32
            hi = (bits * 0 + 0x517cc1b7) >> (32 - e)
            mid = (((bits * 0 + 0x517cc1b7) << e) | (0x27220a94 >> (32 - e))) & (limb - 1)
            lo = (((bits * 0 + 0x27220a94) << e) | (0xfe13abe8 >> (32 - e))) & (limb - 1)
            mantissa = ((bits & 0x7fffff) | 0x800000) << 8
            carry = ((mantissa * lo) >> 32) & (limb - 1)
            prod = ((mantissa * hi) << 32) + mantissa * mid + carry
            q = ((prod >> 62) & 3).cast(asc.int32)
            rem = (prod << 2) >> 2
            if rem < 0:
                flags.set_value(i, q + 1)
            else:
                flags.set_value(i, q)
            magnitude = 0 - rem if rem < 0 else rem
            shift = i - i
            for bit in asc.range(6):
                step = 1 << (5 - bit)
                if (magnitude >> (shift + step)) >= 8388608:
                    shift = shift + step
            mant = (magnitude >> shift).cast(asc.int32)
            if shift > 0:
                mask = (mantissa * 0 + 1) << (shift - 1)
                low = magnitude & ((mask << 1) - 1)
                if low > mask or (low == mask and (mant & 1) != 0):
                    mant = mant + 1
            scratch.reinterpret_cast(asc.int32).set_value(i, (127 + shift) << 23)
            reduced = mant.cast(asc.float32) * scratch.get_value(i) * 3.4061215800865545e-19
            angles.set_value(i, 0.0 - reduced if rem < 0 else reduced)
            quad.set_value(i, 0.0)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    for part in asc.range(3):
        if part == 0:
            asc.duplicate(factor, -1.57079601, count=384)
        elif part == 1:
            asc.duplicate(factor, -3.13916473e-7, count=384)
        else:
            asc.duplicate(factor, -5.39030253e-15, count=384)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul_add_dst(angles, quad, factor, count=384)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(square, angles, angles, count=384)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(cube, angles, square, count=384)
    asc.duplicate(cos, 2.44677067e-5, count=384)
    asc.duplicate(sin, 2.86567956e-6, count=384)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for step in asc.range(3):
        if step == 0:
            asc.duplicate(factor, -1.38877297e-3, count=384)
            asc.duplicate(scratch, -1.98559923e-4, count=384)
        elif step == 1:
            asc.duplicate(factor, 4.16666567e-2, count=384)
            asc.duplicate(scratch, 8.33338592e-3, count=384)
        else:
            asc.duplicate(factor, -0.5, count=384)
            asc.duplicate(scratch, -1.66666672e-1, count=384)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul_add_dst(factor, square, cos, count=384)
        asc.mul_add_dst(scratch, square, sin, count=384)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(cos, factor, 1.0, count=384)
        asc.muls(sin, scratch, 1.0, count=384)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(factor, 1.0, count=384)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(factor, square, cos, count=384)
    asc.mul_add_dst(angles, cube, sin, count=384)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(384):
        quadrant = flags.get_value(i)
        c, s = factor.get_value(i), angles.get_value(i)
        if (quadrant & 2) != 0:
            c = 0.0 - c
            s = 0.0 - s
        if i % 24 >= 18:
            cos.set_value(i, 0.0)
            sin.set_value(i, 0.0)
        elif (quadrant & 1) != 0:
            cos.set_value(i, 0.0 - s)
            sin.set_value(i, c)
        else:
            cos.set_value(i, c)
            sin.set_value(i, s)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    for i in asc.range(16):
        if first + i < length:
            asc.data_copy(out[i * 48:], cos[i * 24:], count=24)
            asc.data_copy(out[i * 48 + 24:], sin[i * 24:], count=24)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def coordinate_extent(positions: asc.GlobalAddress, result: asc.GlobalAddress, size: int, start: int):
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(positions)
    out.set_global_buffer(result)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 32)
    value = buf.get(asc.int32)
    value.set_value(0, 0)
    value.set_value(1, 1)
    for i in asc.range(size):
        coord = src.get_value(i)
        if coord < 0:
            value.set_value(1, 0)
        if coord >= value.get_value(0):
            value.set_value(0, coord + 1)
    out.set_value(0, value.get_value(0) if value.get_value(1) != 0 else -1)


def rotary_factors(module, positions, extent=None):
    positions = positions.int().contiguous()
    if extent is None:
        measured = positions.new_empty(1)
        launch_rows(coordinate_extent, 1, positions, measured, positions.numel())
        extent = measured.item()
        if extent < 0:
            raise ValueError("Vision RoPE requires nonnegative spatial positions")
    bank = module.pyasc_phases
    if extent > len(bank):
        original = len(bank)
        extended = bank.new_empty((1 << (extent - 1).bit_length(), 2, 24))
        copy_state(extended[:original], bank)
        count = len(extended) - original
        launch_rows(fill_phase_tiles, (count + 15) // 16, module.inv_freq, extended, original, count)
        bank = extended
        module.pyasc_phases = bank
    count = positions.shape[0]
    cos = bank.new_empty((count, 2, 24))
    sin = torch.empty_like(cos)
    launch_rows(gather_axial_phases, count, bank, positions, cos, sin)
    # Each axis supplies 18 frequencies. Pad the combined half-head for vector DMA.
    return tuple(F.pad(t[:, :, :18].reshape(count, 36), (0, 12)) for t in (cos, sin))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def rotate_vision_heads(src: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress,
                        dest: asc.GlobalAddress, heads: int, start: int):
    row = start + asc.get_block_idx()
    s, c, f, d = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    s.set_global_buffer(src + row * 96)
    c.set_global_buffer(cosine + row // (2 * heads) * 48)
    f.set_global_buffer(sine + row // (2 * heads) * 48)
    d.set_global_buffer(dest + row * 96)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1728)
    x = buf.get(asc.float32)
    cos, sin, phase, cross = x[96:], x[144:], x[192:], x[288:]
    raw = buf.get(asc.bfloat16)[768:]
    asc.data_copy(raw, s, count=96)
    asc.data_copy(cos, c, count=48)
    asc.data_copy(sin, f, count=48)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=96)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(phase, x, cos, count=48)
    asc.mul(phase[48:], x[48:], cos, count=48)
    asc.mul(cross, x[48:], sin, count=48)
    asc.mul(cross[48:], x, sin, count=48)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(phase, phase, cross, count=48)
    asc.add(phase[48:], phase[48:], cross[48:], count=48)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, phase, asc.RoundMode.CAST_RINT, count=96)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(d, raw, count=96)


def rotate_qk(qkv, factors):
    length, _, heads, _ = qkv.shape
    qk = F.pad(qkv[:, :2].reshape(length, 2, heads, 2, 36), (0, 12)).contiguous()
    out = torch.empty_like(qk)
    launch_rows(rotate_vision_heads, length * 2 * heads, qk, *factors, out, heads)
    return out[..., :36].reshape(length, 2, heads, 72).unbind(1)
