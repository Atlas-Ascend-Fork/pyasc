# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3 residual update and weighted RMS normalization in one AIV launch."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit
def _normalize_row(a, b, w, scratch, reduced, residual, out, width: asc.ConstExpr[int]):
    asc.add(a, a, b, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(residual, a, asc.RoundMode.CAST_RINT, count=width)
    asc.mul(b, a, a, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(reduced, b, shared_tmp_buffer=scratch, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(reduced, reduced, 1.0 / width, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(reduced, reduced, 1e-6, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.rsqrt(reduced, reduced, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Broadcast the inverse RMS within the first 32-byte block. Reuse that
    # block for every vector repeat without a Vector-to-Scalar synchronization.
    asc.brcb(scratch, reduced, 1, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(a, a, scratch, 64, width // 64, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(a, a, w, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, a, asc.RoundMode.CAST_RINT, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def add_norm_kernel(x: asc.GlobalAddress, residual: asc.GlobalAddress, weight: asc.GlobalAddress,
                    out: asc.GlobalAddress, new_residual: asc.GlobalAddress, width: asc.ConstExpr[int], rows: int,
                    packed: asc.ConstExpr[bool]):
    offset = asc.get_block_idx() * width
    gx = asc.GlobalTensor()
    gr = asc.GlobalTensor()
    gw = asc.GlobalTensor()
    gy = asc.GlobalTensor()
    gs = asc.GlobalTensor()
    gx.set_global_buffer(x + offset)
    gr.set_global_buffer(residual + offset)
    gw.set_global_buffer(weight)
    if packed:
        gy.set_global_buffer(out + asc.get_block_idx() * 16)
    else:
        gy.set_global_buffer(out + offset)
    gs.set_global_buffer(new_residual + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 28 * width)
    a = buf.get(asc.float32)
    b = a[width:]
    w = a[2 * width:]
    scratch = a[3 * width:]
    reduced = a[4 * width:]
    raw = buf.get(gx.dtype)[10 * width:]
    asc.data_copy(raw, gx, count=width)
    asc.data_copy(raw[width:], gr, count=width)
    asc.data_copy(raw[2 * width:], gw, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(a, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.cast(b, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.cast(w, raw[2 * width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize_row(a, b, w, scratch, reduced, raw, raw[width:], width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(gs, raw, count=width)
    if packed:
        asc.data_copy(gy, raw[width:], asc.DataCopyParams(width // 16, 1, 0, rows - 1))
    else:
        asc.data_copy(gy, raw[width:], count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def norm_group_kernel(x: asc.GlobalAddress, r: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress,
                      residual: asc.GlobalAddress, rows: int, group: asc.ConstExpr[int]):
    width = 4096
    start = asc.get_block_idx() * group
    gx, gr, gw = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gy, gs = asc.GlobalTensor(), asc.GlobalTensor()
    gx.set_global_buffer(x + start * width)
    gr.set_global_buffer(r + start * width)
    gw.set_global_buffer(w)
    gy.set_global_buffer(y + start * 16)
    gs.set_global_buffer(residual + start * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, (16 + 6 * group) * width + 128)
    a = buf.get(asc.float32)
    b = a[width:]
    weight = b[width:]
    scratch = weight[width:]
    reduced = scratch[width:]
    # Four FP32 work rows and 128 bytes for the reduction precede three
    # BF16 tiles. Reuse the input tiles for normalized rows and residuals.
    raw = buf.get(asc.bfloat16)[8 * width + 64:]
    sums = raw[group * width:]
    nz = sums[group * width:]
    asc.data_copy(raw, gx, count=group * width)
    asc.data_copy(sums, gr, count=group * width)
    asc.data_copy(nz, gw, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(weight, nz, asc.RoundMode.CAST_NONE, count=width)
    params = asc.CopyRepeatParams(dst_stride=group, src_stride=1, dst_repeat_size=8 * group, src_repeat_size=8)
    for row in asc.static_range(group):
        src_x = raw[row * width:]
        src_r = sums[row * width:]
        asc.cast(a, src_x, asc.RoundMode.CAST_NONE, count=width)
        asc.cast(b, src_r, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _normalize_row(a, b, weight, scratch, reduced, src_r, src_x, width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.copy(nz[row * 16:].reinterpret_cast(asc.float16), src_x.reinterpret_cast(asc.float16), 128, width // 128,
                 params)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(gs, sums, count=group * width)
    asc.data_copy(gy, nz, asc.DataCopyParams(width // 16, group, 0, rows - group))


def supports_packed_norm(rows):
    return 128 <= rows <= 65535 and rows % 16 == 0


def fused_add_rmsnorm(x, residual, weight, *, packed_output=False):
    width = 4096
    if x.shape != residual.shape or x.shape[-1] != width or weight.shape != (width, ):
        raise ValueError("Expected matching Qwen3-8B hidden states and a 4096-element weight")
    if any(t.device != x.device or t.dtype != torch.bfloat16 for t in (x, residual, weight)) or x.device.type != "npu":
        raise ValueError("Expected BF16 inputs on the same NPU")
    rows = x.contiguous().view(-1, width)
    if packed_output and (x.ndim != 2 or not supports_packed_norm(len(rows))):
        raise ValueError("Packed normalization requires 128..65535 rows aligned to 16")
    residual = residual.contiguous().view_as(rows)
    weight = weight.contiguous()
    out, updated = torch.empty_like(rows), torch.empty_like(rows)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if packed_output:
        # One pair of input DMAs and one residual write serve four complete rows.
        norm_group_kernel[len(rows) // 4, stream](rows, residual, weight, out, updated, len(rows), 4)
        return out.view_as(x), updated.view_as(x)
    for a, r, y, s in zip(*(t.split(65535) for t in (rows, residual, out, updated))):
        if a.shape[0]:
            add_norm_kernel[a.shape[0], stream](a, r, weight, y, s, width, a.shape[0], packed_output)
    return out.view_as(x), updated.view_as(x)
