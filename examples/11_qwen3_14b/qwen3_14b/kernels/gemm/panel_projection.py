# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 NZ and panel projections for Ascend 910B."""
from functools import lru_cache

import asc
from asc.runtime.config import KernelType
import torch

from qwen3_14b.kernels.gemm.cube import packed_tile
from qwen3_14b.kernels.launch import launch


def pack_weight(w, panel):
    n, k = w.shape
    if n % panel or panel % 16 or k % 16:
        raise ValueError("unaligned weight panel")
    return w.view(n // panel, panel, k // 16, 16).transpose(1, 2).contiguous().view(n, k)


def pack_weight_nz_cpu(weight):
    if weight.device.type != 'cpu' or weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError('NZ packing requires a CPU BF16 OI matrix')
    n, k = weight.shape
    if n % 16 or k % 16:
        raise ValueError('NZ weight dimensions must be 16-aligned')
    return weight.reshape(n, k // 16, 16).permute(1, 0, 2).contiguous().reshape(n, k)


@lru_cache(maxsize=None)
def _vocabulary_order(columns, inner, device):
    # Each selected hidden row is an independent request position. The 910B3 BF16
    # single-row MatMulV2 divides this vocabulary into 20 stripes on 128-column tiles.
    width, cores, group = 128, 20, 256
    span = (columns + cores * width - 1) // (cores * width) * width
    active = cores - 2 if columns % span else cores
    shift = (inner // group // (cores // 2)) * group
    metadata = []
    for col in range(0, columns, width):
        stripe = col // span
        if stripe >= active:
            metadata.extend((0, width))
        else:
            origin = ((stripe // 2) * shift - (stripe % 2) * group) % inner
            metadata.extend((origin, -group if stripe % 2 else width))
    return torch.tensor(metadata, dtype=torch.int32, device=device)


def vocabulary_projection(x, head):
    from qwen3_14b.kernels.gemm.ordered_matmul import ordered_kernel
    if (x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != 5120 or head.shape != (151936, 5120) or x.dtype != torch.bfloat16
            or head.dtype != x.dtype or x.device.type != "npu" or head.device != x.device or not x.is_contiguous()
            or not head.is_contiguous()):
        raise ValueError("Expected contiguous BF16 hidden rows and packed vocabulary weights on one NPU")
    m, k = x.shape
    n = head.shape[0]
    tm = 16 if m <= 16 else 32
    order = _vocabulary_order(n, k, x.device)
    y = x.new_empty((m, n))
    tiles_n = n // 128
    limit = (65535 // tiles_n) * tm
    for offset in range(0, m, limit):
        rows = min(limit, m - offset)
        work = ((rows + tm - 1) // tm) * tiles_n
        launch(ordered_kernel, work, x.device, x[offset:], head, y[offset:], order, rows, n, k, tm, 128, 128, 128, 1,
               False, 0, False, False, True)
    return y


@asc.jit(kernel_type=KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def _mlp_panel(a: asc.GlobalAddress, w: asc.GlobalAddress, out: asc.GlobalAddress, m: int, n: int, k: int,
               output_nz: asc.ConstExpr[bool], input_nz: asc.ConstExpr[bool], panel: asc.ConstExpr[int],
               column_map: asc.ConstExpr[int], pieces: asc.ConstExpr[int]):
    block = asc.get_block_idx()
    mt = m // 128
    row, group = block % mt * 128, block // mt // 2
    sub = block // mt % 2 * 256
    x, b, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    if column_map == 1:
        local = group % 20
        group = group // 20 * 34 + local
        if local >= 7:
            group += 14
    if column_map == 2 and group >= 2:
        group += 6
    if input_nz:
        x.set_global_buffer(a + row * 16)
    else:
        x.set_global_buffer(a + row * k)
    col = group * 512 + sub
    b.set_global_buffer(w + (col // panel) * panel * k + (col % panel) * 16)
    if output_nz:
        y.set_global_buffer(out + col * m + row * 16)
    else:
        y.set_global_buffer(out + row * n + col)
    packed_tile(x, b, y, m, n, k, panel, input_nz, output_nz, pieces)


def mlp_panel(x, weight, *, output_nz=False):
    result = x.new_empty((x.shape[0], weight.shape[0]))
    panel_columns(x, weight, result, 512, weight.shape[0] // 512, input_nz=True, output_nz=output_nz)
    return result


def panel_columns(x, weight, output, panel, groups, *, input_nz, output_nz=False, column_map=0):
    m, k = x.shape
    if m % 128 or k % 128 or panel % 512:
        raise ValueError("Expected aligned prompt rows, reduction depth and weight panels")
    launch(_mlp_panel, (m // 128) * groups * 2, x.device, x, weight, output, m, output.shape[1], k, output_nz, input_nz,
           panel, column_map, 4 if k % 256 == 0 else 2)
