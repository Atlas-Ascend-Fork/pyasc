# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Speculative convolution and FP32 GDN verification on vLLM state pages."""

import asc
from asc.runtime import config
import torch

from .recurrent import _dot64x128, _norm128
from ..runtime.launch import launch


@asc.jit
def _address(state, slot, stride: asc.ConstExpr[int]):
    # Keep signed element offsets in range even for the large hybrid-cache page pitch.
    ptr = state
    for _ in asc.static_range(16):
        ptr = ptr + slot * (stride // 16)
    return ptr + slot * (stride % 16)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _conv(x: asc.GlobalAddress, cache: asc.GlobalAddress, taps: asc.GlobalAddress, slots: asc.GlobalAddress,
          starts: asc.GlobalAddress, accepted: asc.GlobalAddress, out: asc.GlobalAddress, pitch: int, time_stride: int,
          page_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int], dilation: asc.ConstExpr[int],
          capacity: asc.ConstExpr[int]):
    # One owner per request/channel tile (8192 = 32 tiles x 256 channels); 4-tap conv needs h = 3*dilation history.
    job = asc.get_block_idx()
    req, col = job // 32, job % 32 * 256
    h = 3 * dilation
    ids, offsets, counts = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids.set_global_buffer(slots)
    offsets.set_global_buffer(starts)
    counts.set_global_buffer(accepted)
    slot = ids.get_value(req * slot_stride).cast(asc.int32)
    first = offsets.get_value(req).cast(asc.int32)
    rows = offsets.get_value(req + 1).cast(asc.int32) - first
    offset = (counts.get_value(req).cast(asc.int32) - 1).max(0).min(capacity - h)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (24576 B): fp32 a[0..1024) (4 taps x 256), w[1024..2048), tmp[2048..2304);
    # bf16 at [5120..]: raw ((capacity+1)*256), coeff (4*256), result.
    pipe.init_buffer(buf, 24576)
    a = buf.get(asc.float32)
    w, tmp = a[1024:], a[2048:]
    raw = buf.get(asc.bfloat16)[5120:]
    coeff = raw[(capacity + 1) * 256:]
    result = coeff[1024:]
    st, src, weight, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    if rows > 0 and rows <= capacity - h + 1:
        if slot > 0:
            st.set_global_buffer(_address(cache, slot, page_stride) + col)
            src.set_global_buffer(x + first * pitch + col)
            weight.set_global_buffer(taps + col)
            for past in asc.static_range(h):
                asc.data_copy(raw[past * 256:], st[(offset + past) * time_stride:], count=256)
            for i in asc.range(rows):
                asc.data_copy(raw[(h + i) * 256:], src[i * pitch:], count=256)
            for tap in asc.static_range(4):
                asc.data_copy(coeff[tap * 256:], weight[tap * 8192:], count=256)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(w, coeff, asc.RoundMode.CAST_NONE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for i in asc.range(rows):
                for j in asc.static_range(4):
                    asc.cast(a[j * 256:], raw[(i + j * dilation) * 256:], asc.RoundMode.CAST_NONE, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(a, a, w, count=1024)
                for j in asc.static_range(1, 4):
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.add(a, a, a[j * 256:], count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(coeff, a, asc.RoundMode.CAST_RINT, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(a, coeff, asc.RoundMode.CAST_NONE, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(tmp, a, -1.0, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(tmp, tmp, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.adds(tmp, tmp, 1.0, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.div(a, a, tmp, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(result[i * 256:], a, asc.RoundMode.CAST_RINT, count=256)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            for i in asc.range(h + rows - 1):
                asc.data_copy(st[i * time_stride:], raw[(i + 1) * 256:], count=256)
        else:
            asc.duplicate(result.reinterpret_cast(asc.int32), 0, count=rows * 128)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        dst.set_global_buffer(out + first * 8192 + col)
        for i in asc.range(rows):
            asc.data_copy(dst[i * 8192:], result[i * 256:], count=256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _recurrent(mixed: asc.GlobalAddress, decay: asc.GlobalAddress, beta: asc.GlobalAddress, cache: asc.GlobalAddress,
               slots: asc.GlobalAddress, starts: asc.GlobalAddress, accepted: asc.GlobalAddress,
               output: asc.GlobalAddress, page_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int],
               width: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    req, head = job // 32, job % 32
    ids, offsets, counts = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids.set_global_buffer(slots + req * slot_stride)
    offsets.set_global_buffer(starts)
    counts.set_global_buffer(accepted)
    first = offsets.get_value(req).cast(asc.int32)
    end = offsets.get_value(req + 1).cast(asc.int32)
    rollback = (counts.get_value(req).cast(asc.int32) - 1).max(0).min(width - 1)
    slot = ids.get_value(rollback).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (112640 B = 28160 fp32; 32 V heads, head_dim=128 -> state=16384 fp32):
    #   state[0..16384), work[16384..24576) (64x128 dot scratch), q/k/v/out[24576..25088) (4x128),
    #   pred/delta/g/b/scratch/reduced/tmp/brc[25088..26144), raw at bf16[52288..] (Q/K/V/beta).
    pipe.init_buffer(buf, 112640)
    state = buf.get(asc.float32)
    work = state[16384:]
    q, k, v, out = state[24576:], state[24704:], state[24832:], state[24960:]
    pred, delta, g, b = state[25088:], state[25152:], state[25216:], state[25232:]
    scratch, reduced, tmp, brc = state[25248:], state[25376:], state[25504:], state[25632:]
    raw = buf.get(asc.bfloat16)[52288:]
    st, src, dst, dg, bg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                            asc.GlobalTensor())
    end = end.min(first + width)
    if end > first and slot > 0:
        st.set_global_buffer(_address(cache, slot, page_stride) + head * 16384)
        asc.data_copy(state, st, count=16384)
    for row in asc.range(first, end):
        target = ids.get_value(row - first).cast(asc.int32)
        dst.set_global_buffer(output + row * 4096 + head * 128)
        if slot > 0 and target > 0:
            # mixed row layout (8192 bf16): Q (16x128=2048), K (16x128=2048 at 2048), V (32x128=4096 at 4096).
            src.set_global_buffer(mixed + row * 8192)
            dg.set_global_buffer(decay + row * 32 + head // 8 * 8)
            bg.set_global_buffer(beta + row * 32 + head // 16 * 16)
            asc.data_copy(raw, src[head // 2 * 128:], count=128)
            asc.data_copy(raw[128:], src[2048 + head // 2 * 128:], count=128)
            asc.data_copy(raw[256:], src[4096 + head * 128:], count=128)
            asc.data_copy(raw[512:], bg, count=16)
            asc.data_copy(g, dg, count=8)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(q, raw, asc.RoundMode.CAST_NONE, count=128)
            asc.cast(k, raw[128:], asc.RoundMode.CAST_NONE, count=128)
            asc.cast(v, raw[256:], asc.RoundMode.CAST_NONE, count=128)
            asc.cast(b, raw[512:], asc.RoundMode.CAST_NONE, count=16)
            asc.exp(g, g, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _norm128(q, scratch, reduced, tmp)
            _norm128(k, scratch, reduced, tmp)
            # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
            asc.muls(q, q, 0.08838834764831845, count=128)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            rate = g.get_value(head % 8)
            gain = b.get_value(head % 16)
            for stripe in asc.static_range(2):
                tile = state[stripe * 8192:]
                asc.muls(tile, tile, rate, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _dot64x128(tile, k, work, pred)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.sub(delta, v[stripe * 64:], pred, count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(delta, delta, gain, count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.brcb(brc, delta, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for half in asc.static_range(2):
                    asc.mul_add_dst(tile[half * 64:], k[half * 64:], brc, mask=64, repeat_times=64,
                                    repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 0, 1))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _dot64x128(tile, q, work, out[stripe * 64:])
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, out, asc.RoundMode.CAST_RINT, count=128)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            st.set_global_buffer(_address(cache, target, page_stride) + head * 16384)
            asc.data_copy(st, state, count=16384)
        else:
            asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=64)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dst, raw, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _check(slots, starts, accepted, *, conv=False):
    table = slots.ndim == 2 and 2 <= slots.size(1) <= 4 and slots.stride(1) == 1
    if (not (table or conv and slots.ndim == 1) or len(slots) > 2047 or starts.shape != (len(slots) + 1, )
            or accepted.shape != (len(slots), ) or not starts.is_contiguous() or not accepted.is_contiguous()
            or any(x.dtype not in (torch.int32, torch.int64) for x in (slots, starts, accepted))):
        raise ValueError("Invalid Qwen4 speculative state metadata")


def decode_conv_spec(x, cache, taps, slots, starts, accepted, dilation=1):
    _check(slots, starts, accepted, conv=True)
    capacity = cache.size(1) if slots.ndim == 1 else 3 * dilation + slots.size(1) - 1
    if not 1 <= capacity - 3 * dilation <= 3:
        raise ValueError("Expected K=1..3")
    if (dilation not in (1, 3) or cache.shape[1] < capacity or cache.shape[2:] != (8192, ) or x.shape[1:] != (8192, )
            or x.stride(1) != 1 or cache.stride(2) != 1 or taps.shape != (4, 8192) or not taps.is_contiguous()
            or any(t.dtype != torch.bfloat16 for t in (x, cache, taps))):
        raise ValueError("Invalid Qwen4 speculative convolution layout")
    out = x.new_empty(x.shape)
    if len(slots):
        launch(_conv,
               len(slots) * 32, (x, cache, taps, slots, starts, accepted, out),
               (cache.stride(0), slots.stride(0), dilation, capacity), dimensions=(x.stride(0), cache.stride(1)))
    return out


def ple_conv_spec(x, cache, taps, slots, starts, accepted, dilation):
    capacity = cache.size(1) if slots.ndim == 1 else 3 * dilation + slots.size(1) - 1
    return decode_conv_spec(x, cache[:, -capacity:], taps, slots, starts, accepted, dilation)


def recurrent_spec(mixed, g, beta, cache, slots, starts, accepted):
    _check(slots, starts, accepted)
    if (mixed.shape[1:] != (8192, ) or not mixed.is_contiguous() or cache.shape[1:] != (32, 128, 128)
            or cache.stride()[1:] != (16384, 128, 1) or g.shape != beta.shape or g.shape != (len(mixed), 32)
            or cache.dtype != torch.float32 or g.dtype != torch.float32 or mixed.dtype != torch.bfloat16
            or beta.dtype != torch.bfloat16):
        raise ValueError("Expected contiguous QKV and FP32 [page, head, V, K] cache")
    out = mixed.new_empty((len(mixed), 32, 128))
    if len(slots):
        launch(_recurrent,
               len(slots) * 32, (mixed, g.contiguous(), beta.contiguous(), cache, slots, starts, accepted, out),
               (cache.stride(0), slots.stride(0), slots.size(1)))
    return out
