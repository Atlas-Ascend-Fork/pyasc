# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply vLLM request penalties and sample the Qwen4 vocabulary on the current NPU stream."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_MASKED = -float("inf")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _sampling_logits(logits: asc.GlobalAddress, mapping: asc.GlobalAddress, temperatures: asc.GlobalAddress,
                     repetition: asc.GlobalAddress, frequency: asc.GlobalAddress, presence: asc.GlobalAddress,
                     prompts: asc.GlobalAddress, counts: asc.GlobalAddress, output: asc.GlobalAddress, width: int,
                     tiles: int, mask_pitch: int, counts_pitch: int, penalties: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 2048
    size = (width - start).min(2048)
    valid = size.ceildiv(64) * 64
    src, dst, slots, temps = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(logits + row * width + start)
    dst.set_global_buffer(output + row * width + start)
    slots.set_global_buffer(mapping)
    temps.set_global_buffer(temperatures)
    slot = slots.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (51200 B w/ penalties, else 16384 B; 2048-vocab tile): fp32 x(2048) + bf16 raw + penalty UB.
    pipe.init_buffer(buf, 51200 if penalties else 16384)
    x = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[4096:]
    if src.dtype == asc.float32:
        asc.data_copy_pad(x, src, asc.DataCopyExtParams(1, size * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
    else:
        asc.data_copy_pad(raw, src, asc.DataCopyExtParams(1, size * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if src.dtype != asc.float32:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if penalties:
        rep, freq, pres, bitmap, history = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                            asc.GlobalTensor(), asc.GlobalTensor())
        rep.set_global_buffer(repetition)
        freq.set_global_buffer(frequency)
        pres.set_global_buffer(presence)
        bitmap.set_global_buffer(prompts + slot * mask_pitch + start // 32)
        history.set_global_buffer(counts + slot * counts_pitch + start)
        r, f, p = rep.get_value(slot), freq.get_value(slot), pres.get_value(slot)
        if (r != 1.0 or f != 0.0) or p != 0.0:
            n = buf.get(asc.int32)[4096:]
            nf, tmp, ones = x[6144:], x[8192:], x[10240:]
            mask = buf.get(asc.uint8)[49152:]
            seen, positive, repeat = mask[256:], mask[512:], mask[768:]
            asc.data_copy_pad(n, history, asc.DataCopyExtParams(1, size * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int32))
            asc.data_copy_pad(mask.reinterpret_cast(asc.int32), bitmap,
                              asc.DataCopyExtParams(1,
                                                    size.ceildiv(32) * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int32))
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(nf, n, asc.RoundMode.CAST_NONE, count=size)
            asc.duplicate(ones, 0.0, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.compare(seen, nf, ones, asc.CMPMODE.GT, count=valid)
            if r != 1.0:
                asc.compare(positive, x, ones, asc.CMPMODE.GT, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.bitwise_or(repeat.reinterpret_cast(asc.uint16), seen.reinterpret_cast(asc.uint16),
                               mask.reinterpret_cast(asc.uint16), count=valid // 16)
                asc.duplicate(tmp, 1.0 / r, count=valid)
                asc.duplicate(ones, r, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.select(tmp, positive, tmp, ones, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=valid)
                asc.duplicate(ones, 1.0, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.select(tmp, repeat, tmp, ones, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(x, x, tmp, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            if f != 0.0:
                asc.muls(tmp, nf, f, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.sub(x, x, tmp, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            if p != 0.0:
                asc.duplicate(tmp, p, count=valid)
                asc.duplicate(ones, 0.0, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.select(tmp, seen, tmp, ones, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=valid)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.sub(x, x, tmp, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
    temperature = temps.get_value(slot)
    if temperature != 0.0 and temperature != 1.0:
        divisor = x[2048:]
        asc.duplicate(divisor, temperature, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(x, x, divisor, count=size)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(dst, x, asc.DataCopyExtParams(1, size * 4, 0, 0, 0))


def sampling_logits(logits, mapping, temperatures, penalties=None):
    rows, width = logits.shape
    tiles = (width + 2047) // 2048
    out = torch.empty((rows, width), dtype=torch.float32, device=logits.device)
    arrays = (temperatures, ) * 5 if penalties is None else penalties
    for first in range(0, rows, max(1, 65535 // tiles)):
        stop = min(rows, first + max(1, 65535 // tiles))
        launch(_sampling_logits, (stop - first) * tiles,
               (logits[first:stop], mapping[first:stop], temperatures, *arrays, out[first:stop]),
               (penalties is not None, ), dimensions=(width, tiles, arrays[-2].stride(0), arrays[-1].stride(0)))
    return out


@asc.jit
def _philox(seed, offset):
    # Standard Philox4x32-10 PRNG constants (Salmon et al. 2011):
    # multipliers 0xD2511F53 / 0xCD9E8D57, Weyl increments 0x9E3779B9 / 0xBB67AE85, 32-bit mask 0xFFFFFFFF.
    a, b = offset.cast(asc.int64) & 0xFFFFFFFF, offset.cast(asc.int64) * 0
    c, d = b, b
    lo = seed.cast(asc.int64) & 0xFFFFFFFF
    hi = (seed.cast(asc.int64) >> 32) & 0xFFFFFFFF
    for _ in asc.static_range(10):
        left = a * 0xD2511F53
        right = c * 0xCD9E8D57
        a, b = ((right >> 32) & 0xFFFFFFFF) ^ b ^ lo, right & 0xFFFFFFFF
        c, d = ((left >> 32) & 0xFFFFFFFF) ^ d ^ hi, left & 0xFFFFFFFF
        lo = (lo + 0x9E3779B9) & 0xFFFFFFFF
        hi = (hi + 0xBB67AE85) & 0xFFFFFFFF
    return a


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _token_mass(scores: asc.GlobalAddress, stats: asc.GlobalAddress, width: int, tiles: int):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 1024
    n = (width - start).min(1024)
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * width + start)
    dst.set_global_buffer(stats + job * 4)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B; 1024-vocab tile): fp32 x(1024) + tmp(1024) + best(64) + mass(64).
    pipe.init_buffer(buf, 12288)
    x = buf.get(asc.float32)
    tmp, best, mass = x[1024:], x[2048:], x[2112:]
    asc.data_copy_pad(x, src, asc.DataCopyExtParams(1, n * 4, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.reduce_max(best, x, tmp, count=n, cal_index=True)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    high = best.get_value(0)
    if high > _MASKED:
        asc.adds(x, x, 0.0 - high, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(x, x, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(mass, x, tmp, count=n)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        best.set_value(2, mass.get_value(0))
    else:
        best.set_value(2, 0.0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, best, asc.DataCopyExtParams(1, 16, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _categorical(scores: asc.GlobalAddress, stats: asc.GlobalAddress, mapping: asc.GlobalAddress,
                 temperatures: asc.GlobalAddress, seeds: asc.GlobalAddress, positions: asc.GlobalAddress,
                 tokens: asc.GlobalAddress, width: int, tiles: int):
    row = asc.get_block_idx()
    table, src, slots, seed, pos, temp, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                               asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                               asc.GlobalTensor())
    table.set_global_buffer(stats + row * tiles * 4)
    slots.set_global_buffer(mapping)
    seed.set_global_buffer(seeds)
    pos.set_global_buffer(positions)
    temp.set_global_buffer(temperatures)
    dst.set_global_buffer(tokens + row)
    slot = slots.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (32768 B; up to 512 tiles x 4 fp32 stats): data(2048), highs(1024), masses(1024), work(2048), result.
    pipe.init_buffer(buf, 32768)
    data = buf.get(asc.float32)
    highs, masses, work, result = data[2048:], data[3072:], data[4096:], data[6144:]
    asc.data_copy_pad(data, table, asc.DataCopyExtParams(1, tiles * 16, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    for i in asc.range(tiles):
        highs.set_value(i, data.get_value(i * 4))
        masses.set_value(i, data.get_value(i * 4 + 2))
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.reduce_max(result, highs, work, count=tiles, cal_index=True)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    high = result.get_value(0)
    tile = result.reinterpret_cast(asc.int32).get_value(1)
    token = tile * 1024 + data.reinterpret_cast(asc.int32).get_value(tile * 4 + 1)
    if temp.get_value(slot) != 0.0 and high > _MASKED:
        asc.adds(highs, highs, 0.0 - high, count=tiles)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(highs, highs, count=tiles)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(masses, masses, highs, count=tiles)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(result, masses, work, count=tiles)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        first = _philox(seed.get_value(slot), pos.get_value(row))
        word = _philox(first, first * 0).cast(asc.int32)
        if word < 0:
            word = -1 - word
        target = word.cast(asc.float32) * 4.6566127342e-10 * result.get_value(0)
        selected = row * 0 - 1
        before = high * 0.0
        for i in asc.range(tiles):
            mass = masses.get_value(i)
            if selected < 0 and mass > 0.0:
                tile = i
                if before + mass > target:
                    selected = i
                else:
                    before += mass
        if tile > 0:
            asc.reduce_sum(result, masses, work, count=tile)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            before = result.get_value(0)
        start = tile * 1024
        n = (width - start).min(1024)
        src.set_global_buffer(scores + row * width + start)
        asc.data_copy_pad(data, src, asc.DataCopyExtParams(1, n * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.adds(data, data, 0.0 - high, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(data, data, count=n)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        total = high * 0.0
        chosen = row * 0 - 1
        for j in asc.range(n):
            mass = data.get_value(j)
            total += mass
            if chosen < 0 and mass > 0.0:
                token = start + j
                if total > target - before:
                    chosen = j
    answer = buf.get(asc.int64)[3584:]
    answer.set_value(0, token.cast(asc.int64))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, answer, asc.DataCopyExtParams(1, 8, 0, 0, 0))


def categorical_tokens(scores, mapping, temperatures, seeds, positions):
    rows, width = scores.shape
    tiles = (width + 1023) // 1024
    if scores.dtype != torch.float32 or not scores.is_contiguous() or not 0 < tiles <= 512:
        raise ValueError("Expected contiguous FP32 Qwen4 vocabulary rows")
    tokens = scores.new_empty((rows, ), dtype=torch.int64)
    chunk = 65535 // tiles
    for first in range(0, rows, chunk):
        x = scores[first:first + chunk]
        stats = scores.new_empty((len(x), tiles, 4))
        launch(_token_mass, len(x) * tiles, (x, stats), (), dimensions=(width, tiles))
        launch(_categorical, len(x),
               (x, stats, mapping[first:], temperatures, seeds, positions[first:], tokens[first:]), (),
               dimensions=(width, tiles))
    return tokens
