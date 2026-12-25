# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 prefill with two GM-to-L0 operand slots and FP32 Cube accumulation."""

import ctypes
import os

import asc
import asc.runtime.config as config
import torch

# Read once before graph capture. The vocabulary head, draft and full-NZ
# checkpoints have different layouts and must never be inferred from M.
PREFILL_GEMM = os.environ.get("PYASC_PREFILL_GEMM", "baseline")
if PREFILL_GEMM not in ("baseline", "opt", "a", "c_panel"):
    raise ValueError("PYASC_PREFILL_GEMM must be baseline, opt, a or c_panel")

# Qwen3-8B (N, K): QKV, O, gate+up, down, and separate gate/up.
PANEL_SHAPES = frozenset({(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288),
                          (12288, 4096),  # Separate gate or up, if already stored with panel=256.
                          })

# 910B4, 36 independent panel-256 weights. Index by (N, K, NZ output)
# and tuned M. Large full tiles share the 4096 plans (see _plan_rows).
# Each plan specifies the kernel, K staged in L1 and column group.
# Tuple format: (kernel family, k_l1, group); group=0 sweeps all rows before advancing N.
_A128 = ("a2", 128, 4)
_C64 = ("c", 64, 4)
_C128 = ("c", 128, 4)
_C256 = ("c", 256, 4)
PANEL_TILES = {
    (6144, 4096, False): {
        64: _A128,
        96: _A128,
        128: _A128,
        192: _C256,
        256: _C64,
        1024: _C256,
        3136: _C256,
        4096: ("c", 256, 8),
    },
    (4096, 4096, False): {1024: _C256, 3136: _C256, 4096: _C256},
    (24576, 4096, True): {
        64: _C128,
        96: _C128,
        128: _C64,
        192: _C256,
        256: _C256,
        1024: _C256,
        3136: _C256,
        4096: _C256,
    },
    (4096, 12288, False): {
        64: _C128,
        192: ("c", 64, 0),
        256: ("c", 64, 0),
        1024: _C256,
        3136: ("c", 256, 8),
        4096: ("c", 256, 8),
    },
}

# O sources have distinct physical layouts even when the shape is identical.
O_ND_DEPTH = {64: 128, 96: 128, 128: 128, 1024: 256, 3136: 256, 4096: 256}
# Include the actual attention store when selecting a dense producer.
# At 4096 rows ND -> C.k256 edged out NZ -> C.k256 in the paired graph.
O_NZ_DEPTH = {1024: 64, 3136: 256}


def optimized_rows(rows):
    # 64/96 are 16-aligned verify buckets; 128..8192 covers tuned prefill shapes.
    return rows in (64, 96) or (128 <= rows <= 8192 and rows % 16 == 0)


def _plan_rows(rows):
    # C stages K256 and processes 128 rows per tile. Its g8 grouping is
    # along N only. Keep measured 1024 plans and the 3136 partial tile.
    if 1024 < rows <= 8192 and rows % 128 == 0:
        return 4096
    return rows


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False)
def direct_prefill_kernel(
    a: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    columns: asc.ConstExpr[int],
    inputs: asc.ConstExpr[int],
    nz_output: asc.ConstExpr[bool],
    group: asc.ConstExpr[int],
    tm: asc.ConstExpr[int],
):
    # A is [K/64, M/16, 4, 16, 16]. B is [N/256, K/16, 256, 16].
    tn, tk = 256, 64
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(output)
    # A2/B2: 32768 bf16 (64 KiB) = 2x16384 (32 KiB) ping-pong slots; CO1: tm*tn fp32 (4*tm*tn B, max 128 KiB).
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    sums = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tm * tn)
    row_tiles = (rows + tm - 1) // tm
    for job in asc.range(asc.get_block_idx(), row_tiles * (columns // tn), asc.get_block_num()):
        local_job = job % (group * row_tiles)
        row = local_job // group * tm
        tile = job // (group * row_tiles) * group + local_job % group
        live = rows - row
        if live > tm:
            live = tm + job * 0
        for step in asc.range(inputs // tk):
            slot = step % 2
            offset = slot * 16384
            if step >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE2, slot)
            # LoadData2DParams: contiguous (src_stride=1) 16x16 BF16 (256-elem) fractals directly from GM to L0.
            asc.load_data(a2[offset:], x[(step * rows + row) * tk:],
                          asc.LoadData2DParams(0, live * tk // 256, 1, 0, 0, False, 0))
            asc.load_data(b2[offset:], w[(tile * inputs + step * tk) * tn:],
                          asc.LoadData2DParams(0, tn * tk // 256, 1, 0, 0, False, 0))
            asc.set_flag(asc.HardEvent.MTE2_M, slot)
            asc.wait_flag(asc.HardEvent.MTE2_M, slot)
            asc.mmad(
                sums, a2[offset:], b2[offset:],
                asc.MmadParams(m=live, n=tn, k=tk, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(step == 0)))
            if step + 2 < inputs // tk:
                asc.set_flag(asc.HardEvent.M_MTE2, slot)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        if nz_output:
            # NZ output [N/16, M, 16]: each row in a 16-col stripe holds 16 bf16 (32 B).
            asc.fixpipe(
                y[tile * tn * rows + row * 16:], sums,
                asc.FixpipeParamsV220(n_size=tn, m_size=live, src_stride=live, dst_stride=rows,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
        else:
            asc.fixpipe(
                y[row * columns + tile * tn:], sums,
                asc.FixpipeParamsV220(n_size=tn, m_size=live, src_stride=live, dst_stride=columns,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def direct_prefill_baseline(x, weight, *, packed_output=False):
    rows, inputs = x.shape
    columns, weight_inputs = weight.shape
    # 1024 = 4 * 256 ensures complete column-swizzle groups (group=4, tn=256).
    if rows % 16 or inputs != weight_inputs or inputs % 64 or columns % 1024:
        raise ValueError("Expected complete 16-row activation tiles and 256-column weight panels")
    output = x.new_empty((rows, columns))
    if rows:
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        tm, group = (32, 2) if rows in (16, 32) else (128, 4)
        jobs = ((rows + tm - 1) // tm) * (columns // 256)
        # Cap launch grid at the 20 AIC (Cube) cores on Ascend 910B4.
        direct_prefill_kernel[min(20, jobs), stream](x, weight, output, rows, columns, inputs, packed_output, group, tm)
    return output


def direct_prefill(x, weight, *, packed_output=False, mode=PREFILL_GEMM):
    """Panel activations only. Keep the original launch available for A/B and tails."""
    rows = x.size(0)
    if mode == "baseline" or not optimized_rows(rows) or tuple(weight.shape) not in PANEL_SHAPES:
        return direct_prefill_baseline(x, weight, packed_output=packed_output)
    from .prefill_opt import a2_prefill, l1_nd_pingpong, l1_reuse_pingpong

    if mode == "opt":
        tile = PANEL_TILES.get((*weight.shape, packed_output), {}).get(_plan_rows(rows))
        if tile is None:
            return direct_prefill_baseline(x, weight, packed_output=packed_output)
        family, depth, group = tile
        if family == "a2":
            return a2_prefill(x, weight, packed_output=packed_output, k_l1=depth)
        return l1_nd_pingpong(x, weight, packed_output=packed_output, input_layout="panel", k_l1=depth, group=group)
    if mode == "a":
        return l1_reuse_pingpong(x, weight, packed_output=packed_output)
    if mode == "c_panel":
        return l1_nd_pingpong(x, weight, packed_output=packed_output, input_layout="panel")
    raise ValueError(f"Unknown prefill GEMM mode {mode!r}")


def o_prefill(x, weight, *, mode=PREFILL_GEMM):
    """Token-major attention output. Full NZ is handled separately by projection()."""
    from .pack_activation_panels import pack_activation_panels

    if mode == "opt" and tuple(weight.shape) == (4096, 4096):
        from .prefill_opt import a2_prefill, l1_nd_pingpong, verify_bucket

        depth = O_ND_DEPTH.get(_plan_rows(len(x)))
        if depth is not None:
            return l1_nd_pingpong(x.contiguous(), weight, input_layout="nd", k_l1=depth)
        if len(x) == 192:
            return verify_bucket(pack_activation_panels(x.contiguous()), weight)
        if len(x) == 256:
            return a2_prefill(pack_activation_panels(x.contiguous()), weight)
    return direct_prefill(pack_activation_panels(x.contiguous()), weight, mode=mode)
