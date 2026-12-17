# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 Cube projection and independent head products for Qwen4's vision encoder."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from .routed_projection import _launch_cube, _plan, _workspace


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _normalize_pixels(src: asc.GlobalAddress, dst: asc.GlobalAddress, size: int, kind: asc.ConstExpr[int]):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (28672 B; 2048-elem tile): fp32 val/divisor (16384 B), fp16 half[8192:] (4096 B),
    # u8 raw[20480:] (2048 B), bf16 bf[11264:] (4096 B).
    pipe.init_buffer(buf, 28672)
    val = buf.get(asc.float32)
    divisor = val[2048:]
    half = buf.get(asc.float16)[8192:]
    raw = buf.get(asc.uint8)[20480:]
    bf = buf.get(asc.bfloat16)[11264:]
    for i in asc.range(asc.get_block_idx(), size.ceildiv(2048), asc.get_block_num()):
        start = i * 2048
        n = (size - start).min(2048)
        if kind == 0:
            asc.data_copy(raw, inp[start:], count=n)
        elif kind == 1:
            asc.data_copy(val, inp[start:], count=n)
        else:
            asc.data_copy(bf, inp[start:], count=n)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        if kind == 0:
            asc.cast(half, raw, asc.RoundMode.CAST_NONE, count=n)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(val, half, asc.RoundMode.CAST_NONE, count=n)
        elif kind == 2:
            asc.cast(val, bf, asc.RoundMode.CAST_NONE, count=n)
        asc.duplicate(divisor, 127.5, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(val, val, -127.5, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(val, val, divisor, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(bf, val, asc.RoundMode.CAST_RINT, count=n)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out[start:], bf, count=n)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def normalize_pixels(pixels):
    """Normalize packed RGB patches using the checkpoint's 0.5 channel mean and deviation."""
    kinds = (torch.uint8, torch.float32, torch.bfloat16)
    if pixels.dtype not in kinds or pixels.shape[-1] != 1536:
        raise ValueError("Expected raw RGB values in Qwen4's 1536-element patch layout")
    pixels = pixels.contiguous()
    result = pixels.new_empty(pixels.shape, dtype=torch.bfloat16)
    rows = pixels.view(-1, 1536)
    out = result.view_as(rows)
    for start in range(0, len(rows), 65536):
        part = rows[start:start + 65536]
        launch(_normalize_pixels, min(56, (part.numel() + 2047) // 2048), (part, out[start:]),
               (kinds.index(pixels.dtype), ), dimensions=(part.numel(), ))
    return result


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _cast_patches(src: asc.GlobalAddress, dst: asc.GlobalAddress, elements: int):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (6144*6 = 36864 B): fp32 pixels(6144 = 24576 B) + bf16 packed[12288:] (6144 = 12288 B).
    pipe.init_buffer(buf, 6144 * 6)
    pixels = buf.get(asc.float32)
    packed = buf.get(asc.bfloat16)[12288:]
    for tile in asc.range(asc.get_block_idx(), elements.ceildiv(6144), asc.get_block_num()):
        start = tile * 6144
        count = (elements - start).min(6144)
        asc.data_copy(pixels, inp[start:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(packed, pixels, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out[start:], packed, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def cast_patches(pixels, dtype):
    if (pixels.dtype != torch.float32 or dtype != torch.bfloat16 or pixels.numel() % 16 or pixels.numel() >= 1 << 31
            or pixels.device.type != "npu"):
        return pixels.to(dtype)
    pixels = pixels.contiguous()
    output = torch.empty_like(pixels, dtype=dtype)
    if pixels.numel():
        launch(_cast_patches, min(56, (pixels.numel() + 6143) // 6144), (pixels, output), (),
               dimensions=(pixels.numel(), ))
    return output


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _vision_product(x: asc.GlobalAddress, weight: asc.GlobalAddress, bias: asc.GlobalAddress, output: asc.GlobalAddress,
                    tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress, spec: asc.ConstExpr[tuple]):
    groups, short_rows, biased, transpose_b, strided_queries = spec
    a, b, c, offset = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(weight)
    c.set_global_buffer(output)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, transpose_b),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16),
        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    rows = short_rows if short_rows else tiling.m
    mt = (rows + tiling.single_core_m - 1) // tiling.single_core_m
    nt = tiling.n.ceildiv(tiling.single_core_n)
    for tile in asc.range(asc.get_block_idx(), groups * mt * nt, asc.get_block_num()):
        group = tile // (mt * nt)
        row = tile % mt * tiling.single_core_m
        col = tile // mt % nt * tiling.single_core_n
        pitch = tiling.n if strided_queries else rows
        a.set_global_buffer(x + (group * pitch + row) * tiling.k_a)
        if transpose_b:
            b.set_global_buffer(weight + (group * tiling.n + col) * tiling.k_b)
        else:
            b.set_global_buffer(weight + group * tiling.n * tiling.k_b + col)
        c.set_global_buffer(output + (group * rows + row) * tiling.n + col)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, transpose_b)
        if biased:
            offset.set_global_buffer(bias + col)
            mm.set_bias(offset)
        mm.set_tail((rows - row).min(tiling.single_core_m).cast(asc.int32), (tiling.n - col).min(tiling.single_core_n))
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def product(x, weight, bias=None, *, transpose_b=True):
    groups, rows, depth = x.shape
    columns = weight.size(1 if transpose_b else 2)
    strided_queries = (not x.is_contiguous() and x.stride() == (columns * depth, depth, 1))
    if not strided_queries:
        x = x.contiguous()
    result = x.new_empty((groups, rows, columns))
    if not result.numel():
        return result
    current = stream_id(x.device)
    tile, blob = _plan(columns, depth, max(16, rows), 28, x.device, current, biased=bias is not None,
                       transpose_b=transpose_b)
    mt = (rows + tile.single_core_m - 1) // tile.single_core_m
    nt = (columns + tile.single_core_n - 1) // tile.single_core_n
    _launch_cube(_vision_product, min(28, groups * mt * nt),
                 (x, weight.contiguous(), bias if bias is not None else x, result), tile, blob,
                 _workspace(x.device, current),
                 (groups, rows if rows < 16 else 0, bias is not None, transpose_b, strided_queries))
    return result
