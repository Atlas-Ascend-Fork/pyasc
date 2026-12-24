# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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

from kernels import p6


@asc.jit
def _normalize_row(a, b, w, scratch, reduced, residual, out, width: asc.ConstExpr[int],
                   add_residual: asc.ConstExpr[bool], batch: asc.ConstExpr[int] = 1):
    # Concatenating independent 64-lane reductions preserves both FP32
    # reduction levels. Round the residual before squaring, even in pairs.
    size = width * batch
    if add_residual:
        asc.add(a, a, b, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(residual, a, asc.RoundMode.CAST_RINT, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(a, residual, asc.RoundMode.CAST_NONE, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(b, a, a, count=size)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # 64 fp32 lanes = 1 repeat (256 B); dst_rep_stride=1 (1 fp32), src_blk_stride=1 (32 B), src_rep_stride=8 (256 B).
    asc.whole_reduce_sum(scratch, b, mask=64, repeat_time=size // 64, dst_rep_stride=1, src_blk_stride=1,
                         src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(reduced, scratch, mask=width // 64, repeat_time=batch, dst_rep_stride=1, src_blk_stride=1,
                         src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(reduced, reduced, 1.0 / width, count=batch)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Qwen3 RMSNorm epsilon = 1e-6; scratch[8:] is a 32 B-aligned (8 fp32) slot separate from 1.0 at scratch[0:].
    asc.adds(reduced, reduced, 1e-6, count=batch)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(scratch[8:], reduced, count=batch)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(scratch, 1.0, count=batch)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(reduced, scratch, scratch[8:], count=batch)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Broadcast each inverse RMS within its own 32-byte block. Reuse that
    # block for every vector repeat without a Vector-to-Scalar synchronization.
    # BrcbRepeatParams(dst_blk_stride=1, dst_rep_stride=8 blocks), 1 repeat broadcasts up to 8 fp32 scalars.
    asc.brcb(scratch, reduced, 1, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # BinaryRepeatParams(1, 1, 0, 8, 8, 0): reuse the single 8-fp32 (32 B) broadcast block across all 64-lane repeats.
    for lane in asc.static_range(batch):
        vec = a[lane * width:]
        asc.mul(vec, vec, scratch[lane * 8:], 64, width // 64, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for lane in asc.static_range(batch):
        vec = a[lane * width:]
        asc.mul(vec, vec, w, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, a, asc.RoundMode.CAST_RINT, count=size)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def add_norm_kernel(x: asc.GlobalAddress, residual: asc.GlobalAddress, weight: asc.GlobalAddress,
                    out: asc.GlobalAddress, new_residual: asc.GlobalAddress, width: asc.ConstExpr[int], rows: int,
                    packed: asc.ConstExpr[bool], add_residual: asc.ConstExpr[bool] = True):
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
        # NZ layout [width/16, rows, 16]: each row occupies 16 bf16 (32 B) per C0 stripe.
        gy.set_global_buffer(out + asc.get_block_idx() * 16)
    else:
        gy.set_global_buffer(out + offset)
    gs.set_global_buffer(new_residual + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (28 * width B): fp32 a/b/w/scratch/reduced (5 * 4 * width = 20 * width B = 10 * width bf16),
    # bf16 raw[10*width..13*width) = 6 * width B (x, residual, weight), plus 2 * width B spare.
    pipe.init_buffer(buf, 28 * width)
    a = buf.get(asc.float32)
    b = a[width:]
    w = a[2 * width:]
    scratch = a[3 * width:]
    reduced = a[4 * width:]
    raw = buf.get(gx.dtype)[10 * width:]
    asc.data_copy(raw, gx, count=width)
    if add_residual:
        asc.data_copy(raw[width:], gr, count=width)
    asc.data_copy(raw[2 * width:], gw, count=width)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(a, raw, asc.RoundMode.CAST_NONE, count=width)
    if add_residual:
        asc.cast(b, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.cast(w, raw[2 * width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _normalize_row(a, b, w, scratch, reduced, raw, raw[width:], width, add_residual)
    # Sync V -> MTE3 on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if add_residual:
        asc.data_copy(gs, raw, count=width)
    if packed:
        # DataCopyParams(width//16 NZ stripes, 1 block = 16 bf16, src_stride=0, dst_stride=rows-1 blocks).
        asc.data_copy(gy, raw[width:], asc.DataCopyParams(width // 16, 1, 0, rows - 1))
    else:
        asc.data_copy(gy, raw[width:], count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def norm_group_kernel(x: asc.GlobalAddress, r: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress,
                      residual: asc.GlobalAddress, rows: int, group: asc.ConstExpr[int],
                      panel: asc.ConstExpr[bool] = False, add_residual: asc.ConstExpr[bool] = True,
                      batch: asc.ConstExpr[int] = 1, nd: asc.ConstExpr[bool] = False):
    # Qwen3-8B hidden_size = 4096.
    width = 4096
    start = asc.get_block_idx() * group
    gx, gr, gw = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gy, gs = asc.GlobalTensor(), asc.GlobalTensor()
    gx.set_global_buffer(x + start * width)
    gr.set_global_buffer(r + start * width)
    gw.set_global_buffer(w)
    if nd:
        gy.set_global_buffer(y + start * width)
    else:
        gy.set_global_buffer(y + start * 16)
    gs.set_global_buffer(residual + start * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Paired path: two FP32 pairs, weight, 160 scratch floats and
    # three BF16 tiles. At group=4 this uses 180864 of 196608 UB bytes.
    # work (fp32): batch=2 -> 5*w + 128 scratch + 32 reduced (20640 = 82560 B);
    # batch=1 -> 4*w + 32 reduced (16416 = 65664 B).
    # UB layout (4*work + 6*group*w B): fp32[0..work) (= bf16[0..2*work)), then 3 bf16 tiles (raw/sums/nz) of group*w.
    work = (2 * batch + 1) * width + 160 if batch == 2 else 4 * width + 32
    pipe.init_buffer(buf, 4 * work + 6 * group * width)
    a = buf.get(asc.float32)
    b = a[batch * width:]
    weight = b[batch * width:]
    scratch = weight[width:]
    reduced = a[work - 32:]
    raw = buf.get(asc.bfloat16)[2 * work:]
    sums = raw[group * width:]
    nz = sums[group * width:]
    asc.data_copy(raw, gx, count=group * width)
    if add_residual:
        asc.data_copy(sums, gr, count=group * width)
    asc.data_copy(nz, gw, count=width)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(weight, nz, asc.RoundMode.CAST_NONE, count=width)
    # Transpose each row into NZ [width/16, group, 16]: mask=128 fp16 lanes (8 blocks/repeat), width//128 repeats.
    params = asc.CopyRepeatParams(dst_stride=group, src_stride=1, dst_repeat_size=8 * group, src_repeat_size=8)
    for block in asc.static_range(group // batch):
        src_x = raw[block * batch * width:]
        src_r = sums[block * batch * width:]
        asc.cast(a, src_x, asc.RoundMode.CAST_NONE, count=batch * width)
        if add_residual:
            asc.cast(b, src_r, asc.RoundMode.CAST_NONE, count=batch * width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _normalize_row(a, b, weight, scratch, reduced, src_r, src_x, width, add_residual, batch)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if not nd:
            for lane in asc.static_range(batch):
                row = block * batch + lane
                asc.copy(nz[row * 16:].reinterpret_cast(asc.float16), raw[row * width:].reinterpret_cast(asc.float16),
                         128, width // 128, params)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Sync V -> MTE3 on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if add_residual:
        asc.data_copy(gs, sums, count=group * width)
    if nd:
        asc.data_copy(gy, raw, count=group * width)
    elif panel:
        # The outer 64-channel panel contains four 16-channel fractals for each 16-row tile.
        # K64 panel [width/64, rows/16, 4, 16, 16]: 16*64=1024 bf16/tile, 16*16=256 bf16/fractal.
        base = start // 16 * 16 * 64 + start % 16 * 16
        out = asc.GlobalTensor()
        out.set_global_buffer(y + base)
        # DataCopyParams(width//64 panels, group blocks, src_stride=3*group, dst_stride=rows*4-group blocks).
        for stripe in asc.static_range(4):
            asc.data_copy(out[stripe * 256:], nz[stripe * group * 16:],
                          asc.DataCopyParams(width // 64, group, 3 * group, rows * 4 - group))
    else:
        # DataCopyParams(width//16 NZ stripes, group blocks, src_stride=0, dst_stride=rows-group blocks).
        asc.data_copy(gy, nz, asc.DataCopyParams(width // 16, group, 0, rows - group))


def supports_packed_norm(rows):
    # 128-row threshold, 16-row Cube fractal alignment, and 16-bit max grid blockDim (65535).
    return 128 <= rows <= 65535 and rows % 16 == 0


def fused_add_rmsnorm(x, residual, weight, *, packed_output=False, panel=False):
    # Only the serving opt-in requests K64 panels for these verify buckets.
    # The standalone full-NZ path keeps its original 128-row threshold.
    small_panel = panel and x.ndim == 2 and len(x) in (64, 96)
    packed_output = packed_output or small_panel
    width = x.shape[-1]
    # Supported hidden_size: 1024 (Qwen3-0.6B draft), 4096 (Qwen3-8B target).
    if width not in (1024, 4096) or (packed_output and width != 4096):
        raise ValueError("Unsupported hidden width or packed normalization layout")
    add_residual = residual is not None
    if residual is None:
        residual = x
    if x.shape != residual.shape or x.shape[-1] != width or weight.shape != (width, ):
        raise ValueError("Expected matching Qwen3 hidden states and norm weight")
    if any(t.device != x.device or t.dtype != torch.bfloat16 for t in (x, residual, weight)) or x.device.type != "npu":
        raise ValueError("Expected BF16 inputs on the same NPU")
    rows = x.contiguous().view(-1, width)
    if packed_output and (x.ndim != 2 or not (small_panel or supports_packed_norm(len(rows)))):
        raise ValueError("Expected 128..65535 aligned rows or 64/96 rows for K64 panels")
    residual = residual.contiguous().view_as(rows)
    weight = weight.contiguous()
    out = torch.empty_like(rows)
    updated = torch.empty_like(rows) if add_residual else rows
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Paired P6 path (batch=2): group=4 rows/block for packed output (180864 B UB), group=2 for ND (131712 B UB).
    if p6.NORM and width == 4096 and 64 <= len(rows) <= 8192 and len(rows) % 16 == 0:
        group = 4 if packed_output else 2
        norm_group_kernel[len(rows) // group, stream](rows, residual, weight, out, updated, len(rows), group, panel,
                                                      add_residual, 2, not packed_output)
        return out.view_as(x), updated.view_as(x)
    if packed_output:
        # One pair of input DMAs and one residual write serve four complete rows.
        norm_group_kernel[len(rows) // 4, stream](rows, residual, weight, out, updated, len(rows), 4, panel,
                                                  add_residual)
        return out.view_as(x), updated.view_as(x)
    # Chunk launches to Ascend's 16-bit max grid blockDim (65535).
    for a, r, y, s in zip(*(t.split(65535) for t in (rows, residual, out, updated))):
        if a.shape[0]:
            add_norm_kernel[a.shape[0], stream](a, r, weight, y, s, width, a.shape[0], packed_output, add_residual)
    return out.view_as(x), updated.view_as(x)
