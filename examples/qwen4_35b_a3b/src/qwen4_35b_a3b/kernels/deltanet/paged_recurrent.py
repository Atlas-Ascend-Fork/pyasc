# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Move Qwen4 convolution and recurrent state by device-side scheduler slot."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config
from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _state(cache: asc.GlobalAddress, slots: asc.GlobalAddress, packed: asc.GlobalAddress, lookup: asc.GlobalAddress,
           page_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int], bf16: asc.ConstExpr[bool],
           write: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, head, stripe = job // 128, job // 4 % 32, job % 4
    index = asc.GlobalTensor()
    index.set_global_buffer(slots)
    slot = index.get_value(row * slot_stride).cast(asc.int32)
    addr = cache
    for _ in asc.static_range(16):
        addr = addr + slot * (page_stride // 16)
    page, x, ix = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    page.set_global_buffer(addr + slot * (page_stride % 16) + head * 16384 + stripe * 4096)
    x.set_global_buffer(packed + (row * 32 + head) * 16384 + stripe * 32)
    ix.set_global_buffer(lookup)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (57344 B; 32x128 = 4096-elem state stripe): fp32 a(4096) + b(4096), u32 indices[8192:] (4096),
    # bf16 raw[24576:] (4096 bf16 = 8192 B for BF16 state pages).
    pipe.init_buffer(buf, 57344)
    a = buf.get(asc.float32)
    b = a[4096:]
    indices = buf.get(asc.uint32)[8192:]
    raw = buf.get(asc.bfloat16)[24576:]
    asc.data_copy(indices.reinterpret_cast(asc.int32), ix, count=4096)
    if write:
        asc.data_copy(a, x, asc.DataCopyParams(128, 4, 12, 0))
    elif bf16:
        asc.data_copy(raw, page, count=4096)
    else:
        asc.data_copy(a, page, count=4096)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if not write and bf16:
        asc.cast(a, raw, asc.RoundMode.CAST_NONE, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(b, a, indices, 0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if write and bf16:
        asc.cast(raw, b, asc.RoundMode.CAST_RINT, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if write:
        if bf16:
            asc.data_copy(page, raw, count=4096)
        else:
            asc.data_copy(page, b, count=4096)
    else:
        asc.data_copy(x, b, asc.DataCopyParams(128, 4, 0, 12))


@lru_cache(maxsize=4)
def _indices(device, write):
    i = torch.arange(4096, dtype=torch.int32)
    index = (i % 128) * 32 + i // 128 if write else (i % 32) * 128 + i // 32
    return (index * 4).to(device=device)


def state_rows(cache, slots, values=None):
    write = values is not None
    if (cache.shape[1:] != (32, 128, 128) or cache.stride()[1:] != (16384, 128, 1)
            or cache.dtype not in (torch.float32, torch.bfloat16) or slots.ndim != 1):
        raise ValueError("Invalid paged Qwen4 recurrent state")
    result = cache.new_empty((len(slots), 32, 128, 128), dtype=torch.float32) if not write else values.contiguous()
    for start in range(0, len(slots), 511):
        take = min(511, len(slots) - start)
        launch(_state, take * 128, (cache, slots[start:], result[start:], _indices(cache.device, write)),
               (cache.stride(0), slots.stride(0), cache.dtype == torch.bfloat16, write))
    return result


@asc.jit
def _conv_row(x: asc.GlobalAddress, state: asc.GlobalAddress, slots: asc.GlobalAddress, taps: asc.GlobalAddress,
              out: asc.GlobalAddress, base: asc.GlobalAddress, gated: asc.GlobalAddress, x_stride: asc.ConstExpr[int],
              page_stride: asc.ConstExpr[int], time_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int],
              dilation: asc.ConstExpr[int], residual: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    row, column = job // 32, (job % 32) * 256
    indices = asc.GlobalTensor()
    indices.set_global_buffer(slots)
    slot = indices.get_value(row * slot_stride).cast(asc.int32)
    dst = asc.GlobalTensor()
    dst.set_global_buffer(out + row * 8192 + column)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16384 B for dilation=1, 20480 B for dilation=3): fp32 a(4x256)/w(4x256)/tmp(256),
    # bf16[5120:] raw ((3*dilation+1)*256 history+input) + coeff (4*256 taps + optional bias/gate).
    pipe.init_buffer(buf, 16384 if dilation == 1 else 20480)
    a = buf.get(asc.float32)
    w = a[1024:]
    tmp = w[1024:]
    raw = buf.get(asc.bfloat16)[5120:]
    coeff = raw[(3 * dilation + 1) * 256:]
    if slot < 0:
        asc.duplicate(coeff.reinterpret_cast(asc.int32), 0, count=128)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dst, coeff, count=256)
    else:
        addr = state
        for _ in asc.static_range(16):
            addr = addr + slot * (page_stride // 16)
        st, src, weight = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        st.set_global_buffer(addr + slot * (page_stride % 16) + column)
        src.set_global_buffer(x + row * x_stride + column)
        weight.set_global_buffer(taps + column)
        for t in asc.static_range(3 * dilation):
            asc.data_copy(raw[t * 256:], st[t * time_stride:], count=256)
        asc.data_copy(raw[3 * dilation * 256:], src, count=256)
        for t in asc.static_range(4):
            asc.data_copy(coeff[t * 256:], weight[t * 8192:], count=256)
        if residual:
            b, g = asc.GlobalTensor(), asc.GlobalTensor()
            b.set_global_buffer(base + row * 8192 + column)
            g.set_global_buffer(gated + row * 8192 + column)
            asc.data_copy(coeff[1024:], b, count=256)
            asc.data_copy(coeff[1280:], g, count=256)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        if dilation == 1:
            asc.cast(a, raw, asc.RoundMode.CAST_NONE, count=1024)
        else:
            for t in asc.static_range(4):
                asc.cast(a[t * 256:], raw[t * dilation * 256:], asc.RoundMode.CAST_NONE, count=256)
        asc.cast(w, coeff, asc.RoundMode.CAST_NONE, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(a, a, w, count=1024)
        for t in asc.static_range(1, 4):
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(a, a, a[t * 256:], count=256)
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
        asc.cast(coeff, a, asc.RoundMode.CAST_RINT, count=256)
        if residual:
            # Match the two BF16 additions in add_residual, including their order.
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(coeff, coeff[1280:], coeff, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(coeff, coeff[1024:], coeff, count=256)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        for t in asc.static_range(3 * dilation):
            asc.data_copy(st[t * time_stride:], raw[(t + 1) * 256:], count=256)
        asc.data_copy(dst, coeff, count=256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _conv(x: asc.GlobalAddress, state: asc.GlobalAddress, slots: asc.GlobalAddress, taps: asc.GlobalAddress,
          out: asc.GlobalAddress, x_stride: asc.ConstExpr[int], page_stride: asc.ConstExpr[int],
          time_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int], dilation: asc.ConstExpr[int]):
    _conv_row(x, state, slots, taps, out, x, x, x_stride, page_stride, time_stride, slot_stride, dilation, False)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _ple_conv(x: asc.GlobalAddress, state: asc.GlobalAddress, slots: asc.GlobalAddress, taps: asc.GlobalAddress,
              out: asc.GlobalAddress, base: asc.GlobalAddress, gated: asc.GlobalAddress, x_stride: asc.ConstExpr[int],
              page_stride: asc.ConstExpr[int], time_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int],
              dilation: asc.ConstExpr[int]):
    _conv_row(x, state, slots, taps, out, base, gated, x_stride, page_stride, time_stride, slot_stride, dilation, True)


def decode_conv(x, cache, slots, taps, dilation=1, *, residual=None):
    out = x.new_empty(x.shape)
    if (x.dtype != torch.bfloat16 or x.shape != (len(slots), 8192) or cache.dtype != x.dtype or cache.stride(-1) != 1
            or dilation not in (1, 3) or cache.shape[1] < 3 * dilation or cache.shape[2] != 8192
            or taps.shape != (4, 8192) or not taps.is_contiguous()):
        raise ValueError("Invalid Qwen4 paged convolution layout")
    if residual is not None:
        base, gated = residual
        if any(t.shape != x.shape or t.dtype != x.dtype or t.device != x.device for t in (base, gated)):
            raise ValueError("Expected BF16 residual rows matching the convolution input")
        base, gated = base.contiguous(), gated.contiguous()
    constants = (x.stride(0), cache.stride(0), cache.stride(1), slots.stride(0), dilation)
    for start in range(0, len(slots), 2047):
        blocks = min(2047, len(slots) - start) * 32
        tensors = (x[start:], cache, slots[start:], taps, out[start:])
        if residual is None:
            launch(_conv, blocks, tensors, constants)
        else:
            launch(_ple_conv, blocks, (*tensors, base[start:], gated[start:]), constants)
    return out
