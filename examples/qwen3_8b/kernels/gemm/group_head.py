# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Store each 128-output vocabulary panel contiguously and stream the complete K dimension."""
import ctypes
from functools import lru_cache

import asc
import torch
from .prefill_matmul import device_plan, generate_tiling

PANEL = 128


def pack_head(weight):
    n, k = weight.shape
    if n % PANEL or k % 16:
        raise ValueError("Expected an aligned vocabulary projection")
    return weight.reshape(n // PANEL, PANEL, k // 16, 16).transpose(1, 2).contiguous().view(n, k)


@asc.jit(matmul_cube_only=True)
def head_kernel(a: asc.GlobalAddress, w: asc.GlobalAddress, output: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
                workspace: asc.GlobalAddress, m: int, n: int, k: int, panel: asc.ConstExpr[int],
                row_tile: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    col = job % (n // panel)
    row = job // (n // panel) * row_tile
    live = m - row
    if live > row_tile:
        live = row_tile + job * 0
    src, weight, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a + row * k)
    weight.set_global_buffer(w + col * panel * k)
    dst.set_global_buffer(output + row * n + col * panel)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, src.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, weight.dtype, True),
                        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, dst.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_org_shape(m, panel, k, k, n)
    mm.set_tail(live, panel, k)
    mm.set_tensor_a(src, False)
    mm.set_tensor_b(weight, True)
    mm.iterate_all(dst)
    mm.end()


@lru_cache(maxsize=64)
def _plan(rows, k, dtype):
    p = generate_tiling.__wrapped__(rows, PANEL, k, dtype, True, False, False)
    p.single_core_m = max(16, rows)
    p.single_core_n = PANEL
    return p


def head(x, w):
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or w.shape[0] % PANEL:
        raise ValueError("Expected [M,K] and a grouped, aligned [N,K] vocabulary head")
    n, k = w.shape
    m = x.size(0)
    if 0 < m <= 32 and (n, k) == (151936, 4096) and x.dtype == w.dtype == torch.bfloat16:
        from .raw_decode import direct

        return direct(x.contiguous(), w, n, 64, 256, True, PANEL)
    out = x.new_empty((m, n))
    if not m:
        return out
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # A launch owns whole rows in the output, even across the 65535-block grid limit.
    row_tile = 16 if m <= 16 else 32 if m <= 32 else 128
    rows_per_launch = 65535 // (n // PANEL) * row_tile
    p = device_plan(_plan(row_tile, k, x.dtype), x.device)
    scratch = x.new_empty(16 << 20, dtype=torch.uint8)
    for first in range(0, m, rows_per_launch):
        count = min(rows_per_launch, m - first)
        blocks = (count + row_tile - 1) // row_tile * (n // PANEL)
        head_kernel[blocks, stream](x[first:].contiguous(), w, out[first:], p, scratch, count, n, k, PANEL, row_tile)
    return out
