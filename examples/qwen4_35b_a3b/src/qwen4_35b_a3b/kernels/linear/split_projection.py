# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shape-dependent BF16 projection with ordered FP32 split-K accumulation on 950PR."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from .routed_projection import _launch_cube, _plan, _workspace
from .stream_linear import streamed
from .vision_projection import product


def k_partitions(rows, columns, depth):
    # MatMulV3's CANN 9.2.2 ND split-K policy for BF16 on 28 Cube cores.
    # A large grid can mix full-K tiles with split-K tail tiles.
    m_tiles = (rows + 255) // 256
    n_tiles = (columns + 255) // 256
    tiles = m_tiles * n_tiles
    if ((depth + 255) // 256) * 256 < 4096:
        return 1
    if tiles <= 14:
        m_tiles = 14 if 9 < m_tiles < 14 else m_tiles
        n_tiles = 14 if 9 < n_tiles < 14 else n_tiles
        return 28 // (m_tiles * n_tiles)
    if rows % 256 == 0 and columns % 256 == 0 and tiles >= 28 and 0 < tiles % 28 <= 14:
        return None
    return 1


def _tail_tiles(rows, columns):
    height, width = rows // 256, columns // 256
    tail = (height * width) % 28
    window = min(4, height)
    last_window = height // window - 1
    for i in range(height * width - tail, height * width):
        band = min(i // (window * width), last_window)
        band_height = height - band * window if band == last_window else window
        local = i - band * window * width
        row = band * window + local % band_height
        col = local // band_height
        yield row * 256, (width - 1 - col if band % 2 else col) * 256


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _split_projection(x: asc.GlobalAddress, weight: asc.GlobalAddress, bias: asc.GlobalAddress,
                      output: asc.GlobalAddress, tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress,
                      spec: asc.ConstExpr[tuple]):
    depth, part_size, parts, short_rows, biased = spec
    a, b, c, offset = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(weight)
    c.set_global_buffer(output)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    rows = short_rows if short_rows else tiling.m
    mt = (rows + tiling.single_core_m - 1) // tiling.single_core_m
    nt = tiling.n.ceildiv(tiling.single_core_n)
    for job in asc.range(asc.get_block_idx(), parts * mt * nt, asc.get_block_num()):
        part = job // (mt * nt)
        row = job % mt * tiling.single_core_m
        col = job // mt % nt * tiling.single_core_n
        begin = part * part_size
        a.set_global_buffer(x + row * depth + begin)
        b.set_global_buffer(weight + col * depth + begin)
        c.set_global_buffer(output + (part * rows + row) * tiling.n + col)
        mm.set_org_shape(rows, tiling.n, depth, depth, tiling.n)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        if biased:
            if part == 0:
                offset.set_global_buffer(bias + col)
                mm.set_bias(offset)
            else:
                mm.disable_bias()
        mm.set_tail((rows - row).min(tiling.single_core_m).cast(asc.int32), (tiling.n - col).min(tiling.single_core_n),
                    (depth - begin).min(part_size).cast(asc.int32))
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _sum_splits(src: asc.GlobalAddress, dst: asc.GlobalAddress, elements: int, row_stride: int,
                parts: asc.ConstExpr[int], strided: asc.ConstExpr[bool]):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (20480 B; 2048-elem reduction tile): fp32 total/next_part (2x2048 = 16384 B), bf16 raw[8192:] (4096 B).
    pipe.init_buffer(buf, 20480)
    total = buf.get(asc.float32)
    next_part = total[2048:]
    raw = buf.get(asc.bfloat16)[8192:]
    for tile in asc.range(asc.get_block_idx(), elements.ceildiv(2048), asc.get_block_num()):
        pos = tile * 2048
        count = (elements - pos).min(2048)
        asc.data_copy(total, inp[pos:], count=count)
        for part in asc.static_range(1, parts):
            asc.data_copy(next_part, inp[part * elements + pos:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.add(total, total, next_part, count=count)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        asc.cast(raw, total, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        if strided:
            # A 2048-element vector tile spans eight rows of a 256-wide output tile.
            asc.data_copy(out[pos // 256 * row_stride:], raw,
                          asc.DataCopyParams(8, 16, 0, ((row_stride - 256) // 16).cast(asc.uint16)))
        else:
            asc.data_copy(out[pos:], raw, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def linear(self, x):
    rows = x.reshape(-1, self.in_features).contiguous()
    columns, depth = self.weight.shape
    parts = k_partitions(len(rows), columns, depth) if len(rows) else 1
    if rows.numel() >= 1 << 31 or rows.size(0) * columns * (parts or 1) >= 1 << 31:
        return type(self).forward(self, x)
    result = project_rows(rows, self.weight, getattr(self, "pyasc_bias", None), parts)
    return result.view(*x.shape[:-1], columns)


def project_rows(rows, weight, bias, parts):
    if bias is None and parts == 1:
        result = streamed(rows, weight)
        if result is not None:
            return result
    columns = weight.size(0)
    if parts is None:
        # Most tiles use a full dot product. Replace the final partially occupied
        # grid wave with its split-K result directly in the same output buffer.
        result = product(rows.unsqueeze(0), weight.unsqueeze(0), bias)[0]
        tail = ((len(rows) // 256) * (columns // 256)) % 28
        for row, col in _tail_tiles(len(rows), columns):
            split_product(rows[row:row + 256], weight[col:col + 256], None if bias is None else bias[col:col + 256],
                          28 // tail, result[row:row + 256, col:col + 256])
    elif parts == 1:
        result = product(rows.unsqueeze(0), weight.unsqueeze(0), bias)[0]
    else:
        result = split_product(rows, weight, bias, parts)
    return result


def project_partials(x, weight, bias, parts):
    rows, depth = x.shape
    columns = weight.size(0)
    step = (depth + parts - 1) // parts
    current = stream_id(x.device)
    tile, blob = _plan(columns, step, max(16, rows), max(1, 28 // parts), x.device, current, biased=bias is not None,
                       fp32_output=True)
    mt = (rows + tile.single_core_m - 1) // tile.single_core_m
    nt = (columns + tile.single_core_n - 1) // tile.single_core_n
    tmp = torch.empty((parts, rows, columns), dtype=torch.float32, device=x.device)
    _launch_cube(_split_projection, min(28, mt * nt * parts), (x, weight, x if bias is None else bias, tmp), tile, blob,
                 _workspace(x.device, current), (depth, step, parts, rows if rows < 16 else 0, bias is not None))
    return tmp


def split_product(x, weight, bias, parts, out=None):
    tmp = project_partials(x, weight, bias, parts)
    if out is None:
        out = x.new_empty(tmp.shape[1:])
    launch(_sum_splits, min(56, (out.numel() + 2047) // 2048), (tmp, out), (parts, not out.is_contiguous()),
           dimensions=(out.numel(), out.stride(0)))
    return out
