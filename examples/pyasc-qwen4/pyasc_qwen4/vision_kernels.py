# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Vector kernels for the BF16 Qwen4 vision tower on Ascend 950PR."""
import ctypes

import asc
import asc.runtime.config as config
import torch


def launch_rows(kernel, rows, x, *args):
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    for start in range(0, rows, 65535):
        kernel[min(rows - start, 65535), stream](x, *args, start)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def scale_scores(scores: asc.GlobalAddress, scale: float, tile: asc.ConstExpr[int], start: int):
    offset = (start + asc.get_block_idx()) * tile
    src = asc.GlobalTensor()
    src.set_global_buffer(scores + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 6)
    x = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[tile * 2:]
    asc.data_copy(raw, src, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, scale, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(src, raw, count=tile)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def vision_projection(a: asc.GlobalAddress, b: asc.GlobalAddress, dest: asc.GlobalAddress, bias: asc.GlobalAddress,
                      tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress):
    block = asc.get_block_idx()
    part = block // tiling.used_core_num
    block = block % tiling.used_core_num
    m_tiles = tiling.m.ceildiv(tiling.single_core_m)
    row = block % m_tiles * tiling.single_core_m
    col = block // m_tiles * tiling.single_core_n
    x, w, y, offset = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a + (part * tiling.m + row) * tiling.k_a)
    w.set_global_buffer(b + (part * tiling.n + col) * tiling.k_b)
    y.set_global_buffer(dest + (part * tiling.m + row) * tiling.n + col)
    bias_col = col
    if part > 0:
        bias_col += tiling.n
    offset.set_global_buffer(bias + bias_col)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x.dtype),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, w.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, y.dtype),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, offset.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    m = tiling.m - row
    n = tiling.n - col
    if m > tiling.single_core_m:
        m = tiling.single_core_m
    if n > tiling.single_core_n:
        n = tiling.single_core_n
    mm.set_tensor_a(x, False)
    mm.set_tensor_b(w, True)
    mm.set_bias(offset)
    mm.set_tail(m, n)
    mm.iterate_all(y)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def vision_norm(src: asc.GlobalAddress, weight: asc.GlobalAddress, bias: asc.GlobalAddress, dest: asc.GlobalAddress,
                eps: float, width: asc.ConstExpr[int], start: int):
    row = start + asc.get_block_idx()
    s, w, b, d = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    s.set_global_buffer(src + row * width)
    w.set_global_buffer(weight)
    b.set_global_buffer(bias)
    d.set_global_buffer(dest + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 22 + 32)
    x = buf.get(asc.float32)
    temp, scratch, gamma = x[width:], x[2 * width:], x[3 * width:]
    raw = buf.get(asc.bfloat16)[8 * width:]
    scalar = x[width * 22 // 4:]
    asc.data_copy(raw, s, count=width)
    asc.data_copy(raw[width:], w, count=width)
    asc.data_copy(raw[2 * width:], b, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.cast(gamma, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Fold 1152 channels to sixteen 64-lane registers in the 950PR LayerNorm order.
    asc.add(temp, x, x[1024:], count=128)
    asc.adds(temp[128:], x[128:], 0.0, count=896)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(scratch, temp, mask=64, repeat_time=16, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(scalar, scratch, mask=16, repeat_time=1, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.adds(x, x, scalar.get_value(0) * (-1.0 / width), count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(temp, x, x, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(temp, temp, temp[1024:], count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(scratch, temp, mask=64, repeat_time=16, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(scalar, scratch, mask=16, repeat_time=1, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(temp, scalar.get_value(0), count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(temp, temp, 1.0 / width, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(temp, temp, eps, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Compensated reciprocal square root used by the reference two-pass LayerNorm.
    r, y, t, corr, err, minus = scratch, scratch[8:], scratch[16:], scratch[24:], scratch[32:], scratch[40:]
    asc.duplicate(err, 1.0, count=8)
    asc.duplicate(corr, 1.5, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(r, err, temp, count=8)
    asc.muls(t, temp, -0.5, count=8)
    asc.muls(minus, temp, -1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(y, r, count=8)
    asc.mul_add_dst(err, minus, r, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(t, t, y, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(corr, t, y, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(scalar, y, corr, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(t, scalar, -1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(r, t, scalar, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul_add_dst(err, temp, r, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(err, err, scalar, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.axpy(scalar, err, 0.5, count=8)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.muls(x, x, scalar.get_value(0), count=width)
    asc.cast(temp, raw[2 * width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.fused_mul_add(x, gamma, temp, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(d, raw, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def vision_gelu(src: asc.GlobalAddress, dest: asc.GlobalAddress, approximate: asc.ConstExpr[bool],
                tile: asc.ConstExpr[int], start: int):
    offset = (start + asc.get_block_idx()) * tile
    s, d = asc.GlobalTensor(), asc.GlobalTensor()
    s.set_global_buffer(src + offset)
    d.set_global_buffer(dest + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 14)
    x = buf.get(asc.float32)
    a, t = x[tile:], x[2 * tile:]
    raw = buf.get(asc.bfloat16)[6 * tile:]
    asc.data_copy(raw, s, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if approximate:
        asc.mul(a, x, x, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(a, a, x, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.axpy(a, x, 1.0 / 0.044715, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(a, a, -1.595769121 * 0.044715, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(t, a, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(t, t, 1.0, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(x, x, t, count=tile)
    else:
        asc.muls(a, x, 0.7071067811865476, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adv.erf(t, a, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(t, t, 1.0, count=tile)
        asc.muls(x, x, 0.5, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, t, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(d, raw, count=tile)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def vision_residual(src: asc.GlobalAddress, update: asc.GlobalAddress, dest: asc.GlobalAddress,
                    width: asc.ConstExpr[int], start: int):
    offset = (start + asc.get_block_idx()) * width
    s, u, d = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    s.set_global_buffer(src + offset)
    u.set_global_buffer(update + offset)
    d.set_global_buffer(dest + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 12)
    x = buf.get(asc.float32)
    y = x[width:]
    raw = buf.get(asc.bfloat16)[4 * width:]
    asc.data_copy(raw, s, count=width)
    asc.data_copy(raw[width:], u, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.cast(y, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(x, x, y, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(d, raw, count=width)
