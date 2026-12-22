# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Overlap 14B gate/up Cube tiles with BF16 SwiGLU on each Cube's two Vector subcores."""
import asc
from asc.runtime.config import KernelType

from qwen3_14b.kernels.gemm.ordered_matmul import short_gate_bands
from qwen3_14b.kernels.gemm.cube import packed_tile
from qwen3_14b.kernels.launch import launch


@asc.jit
def _activate(projected: asc.GlobalAddress, out: asc.GlobalAddress, panel_id: int, m: int, top: int,
              tile_rows: asc.ConstExpr[int], panel: asc.ConstExpr[int], n: asc.ConstExpr[int]):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(projected)
    dst.set_global_buffer(out)
    size = tile_rows * 16
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, size)
    up_bf16 = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 2 * size, size)
    x = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * size, size)
    y = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * size, size)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * size, size)
    for fragment in asc.range(asc.get_sub_block_idx(), panel // 16, 2):
        base = (panel_id * panel + fragment * 16) * m + top * 16
        asc.data_copy(raw, src[base:], count=size)
        asc.data_copy(up_bf16, src[base + n * m:], count=size)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=size)
        asc.cast(y, up_bf16, asc.RoundMode.CAST_NONE, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(denominator, x, -1., count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1., count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(x, x, denominator, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, y, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=size)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(dst[base:], raw, count=size)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def gate_with_activation(x: asc.GlobalAddress, w: asc.GlobalAddress, middle: asc.GlobalAddress,
                         activated: asc.GlobalAddress, m: int, k: asc.ConstExpr[int], n: asc.ConstExpr[int],
                         tile_rows: asc.ConstExpr[int], panel_width: asc.ConstExpr[int], short: asc.ConstExpr[bool]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(middle)
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    row_tiles = m // tile_rows
    column_tiles = 20 if short else n // panel_width
    count = row_tiles * column_tiles
    pairs = (count + 2 * cores - 1) // (2 * cores)
    if asc.ascend_is_aic():
        for pair in asc.range(pairs):
            for slot in asc.static_range(2):
                job = (2 * pair + slot) * cores + core
                if job < count:
                    if pair > 0:
                        asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    top = job % row_tiles * tile_rows
                    column = job // row_tiles
                    if short and column >= 7:
                        column += 14
                    for half in asc.static_range(2):
                        offset = half * n + column * panel_width
                        for sub in asc.static_range(2):
                            packed_tile(a[top * 16:], b[offset * k + sub * 256 * 16:],
                                        c[(offset + sub * 256) * m + top * 16:], m, 2 * n, k, panel_width, True, True,
                                        4)
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                    asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
    if asc.ascend_is_aiv():
        for pair in asc.range(pairs):
            for slot in asc.static_range(2):
                job = (2 * pair + slot) * cores + core
                if job < count:
                    top = job % row_tiles * tile_rows
                    column = job // row_tiles
                    # Ordered panels are ready at entry. Activate one while the
                    # Cube computes this job's gate and up in natural K order.
                    if short and column < 14:
                        _activate(middle, activated, column + 7, m, top, tile_rows, panel_width, n)
                    if short and column >= 7:
                        column += 14
                    asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    _activate(middle, activated, column, m, top, tile_rows, panel_width, n)
                    if job + 2 * cores < count:
                        asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def project_activated_gate(x, weight, short):
    m, k = x.shape
    n = weight.shape[0] // 2
    middle = x.new_empty((m, 2 * n))
    result = x.new_empty((m, n))
    if short:
        short_gate_bands(x, weight, middle, True)
    launch(gate_with_activation, 20, x.device, x, weight, middle, result, m, k, n, 128, 512, short)
    return result
