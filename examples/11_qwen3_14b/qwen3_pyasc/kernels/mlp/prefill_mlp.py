# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Mixed MLP with the native prefill's four ordered FP32 down bands.

The decode kernel remains unchanged. Prefill keeps its fully normalized BF16
input, four independent down GEMMs, residual-first additions and BF16 carry.
"""
import torch

import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _workspace
from qwen3_pyasc.kernels.tensor_ops import pad_rows

_TILE = 256
_COPY_TILE = 4096
_WORKSPACE_HALF = 8 * 1024 * 1024


@asc.jit
def _prefill_activate(gate: asc.GlobalAddress, up: asc.GlobalAddress, activated: asc.GlobalAddress, elements: int,
                      core: int, cores: int):
    g, u, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    g.set_global_buffer(gate)
    u.set_global_buffer(up)
    out.set_global_buffer(activated)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, _TILE)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, _TILE)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3072, _TILE)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 4096, _TILE)
    for offset in asc.range(core * _TILE, elements, cores * _TILE):
        asc.data_copy(a, g[offset:], count=_TILE)
        asc.data_copy(b, u[offset:], count=_TILE)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.muls(denominator, a, -1.0, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1.0, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.duplicate(result, 1.0, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(denominator, result, denominator, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result, a, denominator, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result, result, b, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, result, asc.RoundMode.CAST_RINT, count=_TILE)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out[offset:], rounded, count=_TILE)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _prefill_pack_band(activated: asc.GlobalAddress, packed: asc.GlobalAddress, band: int, rows: int, padded: int,
                       intermediate: asc.ConstExpr[int], width: asc.ConstExpr[int], core: int, cores: int):
    a, out = asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(activated)
    out.set_global_buffer(packed)
    local = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, _COPY_TILE)
    for row in asc.range(core, padded, cores):
        for column in asc.range(0, width, _COPY_TILE):
            count = (width - column).min(_COPY_TILE)
            if row < rows:
                asc.data_copy(local, a[row * intermediate + band * width + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                asc.duplicate(local, 0.0, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(out[row * width + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _prefill_accumulate(partial: asc.GlobalAddress, residual: asc.GlobalAddress, output: asc.GlobalAddress, band: int,
                        elements: int, core: int, cores: int):
    p, r, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    p.set_global_buffer(partial)
    r.set_global_buffer(residual)
    out.set_global_buffer(output)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, _TILE)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, _TILE)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 2048, _TILE)
    for offset in asc.range(core * _TILE, elements, cores * _TILE):
        if band == 0:
            asc.data_copy(a, r[offset:], count=_TILE)
        else:
            asc.data_copy(a, out[offset:], count=_TILE)
        asc.data_copy(b, p[offset:], count=_TILE)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.add(a, a, b, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if band == 3:
            asc.cast(rounded, a, asc.RoundMode.CAST_RINT, count=_TILE)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(a, rounded, asc.RoundMode.CAST_NONE, count=_TILE)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out[offset:], a, count=_TILE)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _fused_prefill_mlp_kernel(x: asc.GlobalAddress, wg: asc.GlobalAddress, wu: asc.GlobalAddress, wd: asc.GlobalAddress,
                              residual: asc.GlobalAddress, gate: asc.GlobalAddress, up: asc.GlobalAddress,
                              activated: asc.GlobalAddress, packed: asc.GlobalAddress, partial: asc.GlobalAddress,
                              output: asc.GlobalAddress, workspace: asc.GlobalAddress, tg: asc.adv.TCubeTiling,
                              td: asc.adv.TCubeTiling, rows: asc.ConstExpr[int], padded: asc.ConstExpr[int],
                              hidden: asc.ConstExpr[int], intermediate: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    pipe = asc.TPipe()
    a, g, u, d = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gg, ug, ag, bg, pg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                          asc.GlobalTensor())
    a.set_global_buffer(x)
    g.set_global_buffer(wg)
    u.set_global_buffer(wu)
    d.set_global_buffer(wd)
    gg.set_global_buffer(gate)
    ug.set_global_buffer(up)
    ag.set_global_buffer(activated)
    bg.set_global_buffer(packed)
    pg.set_global_buffer(partial)
    mm_config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                     enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                     enable_mix_dual_master=True)
    gate_mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
                             b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, g.dtype,
                                                  False), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                               gg.dtype),
                             bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                     asc.float32), matmul_config=mm_config)
    down_mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bg.dtype, False),
                             b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, d.dtype,
                                                  False), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                               pg.dtype),
                             bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                     asc.float32), matmul_config=mm_config)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, workspace, gate_mm, tg)
        if core < tg.used_core_num:
            mb = tg.m.ceildiv(tg.single_core_m)
            for projection in asc.range(2):
                for tile in asc.range(core, mb * tg.n.ceildiv(tg.single_core_n), tg.used_core_num):
                    mi, ni = tile % mb, tile // mb
                    gate_mm.set_org_shape(tg.m, tg.n, tg.k_a, tg.k_b)
                    gate_mm.set_tensor_a(a[mi * tg.k_a * tg.single_core_m:], False)
                    gate_mm.set_tail((tg.m - mi * tg.single_core_m).min(tg.single_core_m),
                                     (tg.n - ni * tg.single_core_n).min(tg.single_core_n))
                    if projection == 0:
                        gate_mm.set_tensor_b(g[ni * tg.single_core_n:], False)
                        gate_mm.iterate_all(gg[mi * tg.n * tg.single_core_m + ni * tg.single_core_n:])
                    else:
                        gate_mm.set_tensor_b(u[ni * tg.single_core_n:], False)
                        gate_mm.iterate_all(ug[mi * tg.n * tg.single_core_m + ni * tg.single_core_n:])
        gate_mm.end()
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            _prefill_activate(gate, up, activated, padded * intermediate, core, cores)
    asc.sync_all(is_aiv_only=False)
    # The current compiler may merge identical Matmul constructors. Do not
    # initialize the down tiling until gate/up have finished and released it.
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, workspace + _WORKSPACE_HALF, down_mm, td)
    for band in asc.range(4):
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                _prefill_pack_band(activated, packed, band, rows, padded, intermediate, width, core, cores)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if core < td.used_core_num:
                mb_down = td.m.ceildiv(td.single_core_m)
                for tile_down in asc.range(core, mb_down * td.n.ceildiv(td.single_core_n), td.used_core_num):
                    mi_down, ni_down = tile_down % mb_down, tile_down // mb_down
                    down_mm.set_org_shape(td.m, td.n, td.k_a, td.k_b)
                    down_mm.set_tensor_a(bg[mi_down * td.k_a * td.single_core_m:], False)
                    down_mm.set_tensor_b(d[band * width * hidden + ni_down * td.single_core_n:], False)
                    down_mm.set_tail((td.m - mi_down * td.single_core_m).min(td.single_core_m),
                                     (td.n - ni_down * td.single_core_n).min(td.single_core_n))
                    down_mm.iterate_all(pg[mi_down * td.n * td.single_core_m + ni_down * td.single_core_n:])
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                _prefill_accumulate(partial, residual, output, band, rows * hidden, core, cores)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        down_mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def fused_prefill_mlp_bf16(x, w_gate, w_up, w_down, residual):
    """Return FP32(BF16((((residual + D0) + D1) + D2) + D3))."""
    rows, hidden = x.shape
    intermediate = w_gate.shape[1]
    if rows < 1 or hidden % 256 or intermediate % 256:
        raise ValueError('prefill MLP requires H/I multiples of 256 and positive M')
    if w_gate.shape != (hidden, intermediate) or w_up.shape != w_gate.shape:
        raise ValueError('gate/up must be IO [H,I]')
    if w_down.shape != (intermediate, hidden) or residual.shape != x.shape:
        raise ValueError('down/residual shape mismatch')
    operands = [(x, torch.bfloat16), (w_gate, torch.bfloat16), (w_up, torch.bfloat16), (w_down, torch.bfloat16),
                (residual, torch.float32)]
    if any(t.dtype != dt or t.device != x.device or not t.is_contiguous() for t, dt in operands):
        raise ValueError('all operands must be contiguous on one device with the specified dtypes')
    padded = (rows + 15) // 16 * 16
    width = intermediate // 4
    xp = x if padded == rows else pad_rows(x, padded)
    gate = torch.empty((padded, intermediate), dtype=torch.float32, device=x.device)
    up = torch.empty_like(gate)
    activated = torch.empty((padded, intermediate), dtype=torch.bfloat16, device=x.device)
    packed = torch.empty((padded, width), dtype=torch.bfloat16, device=x.device)
    partial = torch.empty((padded, hidden), dtype=torch.float32, device=x.device)
    output = torch.empty_like(residual)
    tg = _build_tiling(padded, intermediate, hidden, False, False, torch.float32)
    td = _build_tiling(padded, hidden, width, False, False, torch.float32)
    readonly_launch_argument(tg)
    readonly_launch_argument(td)
    launch(_fused_prefill_mlp_kernel, max(tg.used_core_num, td.used_core_num),
           x.device, xp, w_gate, w_up, w_down, residual, gate, up, activated, packed, partial, output,
           _workspace(x.device), tg, td, rows, padded, hidden, intermediate, width)
    return output
