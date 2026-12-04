# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen BF16 gate/up, SwiGLU, down and residual in one mixed device launch.

Request scheduling and norm preparation remain outside this kernel. This is
an optional operator, not an assertion that the entire model is fused.
"""

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _offsets
from qwen3_pyasc.kernels.tensor_ops import pad_rows

_TILE = 256
_WORKSPACE_BYTES = 16 * 1024 * 1024


@asc.jit
def _cube_io_phase(pipe, x: asc.GlobalAddress, weight: asc.GlobalAddress, out: asc.GlobalAddress,
                   workspace: asc.GlobalAddress, tiling: asc.adv.TCubeTiling, core: int):
    x_gm, weight_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    weight_gm.set_global_buffer(weight)
    out_gm.set_global_buffer(out)
    matmul = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x_gm.dtype,
                             False), b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, weight_gm.dtype, False),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                             out_gm.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
        matmul_config=asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                           enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                           enable_mix_dual_master=True))
    asc.adv.register_matmul(pipe, workspace, matmul, tiling)
    tiles = tiling.m.ceildiv(tiling.single_core_m) * tiling.n.ceildiv(tiling.single_core_n)
    for tile_id in asc.range(core, tiles, tiling.used_core_num):
        a_off, b_off, c_off, bias_off, tail_m, tail_n = _offsets(tiling, tile_id, False)
        matmul.set_org_shape(tiling.m, tiling.n, tiling.k_a, tiling.k_b)
        matmul.set_tensor_a(x_gm[a_off:], False)
        matmul.set_tensor_b(weight_gm[b_off:], False)
        matmul.set_tail(tail_m, tail_n)
        matmul.iterate_all(out_gm[c_off:])
    matmul.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _activate_phase(gate: asc.GlobalAddress, up: asc.GlobalAddress, inverse: asc.GlobalAddress,
                    activated: asc.GlobalAddress, rows: asc.ConstExpr[int], padded_rows: asc.ConstExpr[int],
                    intermediate: asc.ConstExpr[int], deferred: asc.ConstExpr[bool]):
    gate_gm, up_gm, inv_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate_gm.set_global_buffer(gate)
    up_gm.set_global_buffer(up)
    inv_gm.set_global_buffer(inverse)
    out_gm.set_global_buffer(activated)
    if deferred:
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, inv_gm)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, _TILE)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, _TILE)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3072, _TILE)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 4096, _TILE)
    for offset in asc.range(asc.get_block_idx() * _TILE, padded_rows * intermediate,
                            asc.get_block_num() * asc.get_task_ratio() * _TILE):
        row = offset // intermediate
        asc.data_copy(a, gate_gm[offset:], count=_TILE)
        asc.data_copy(b, up_gm[offset:], count=_TILE)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        if deferred:
            if row < rows:
                factor = inv_gm.get_value(row * 8)
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
                asc.muls(a, a, factor, count=_TILE)
                asc.muls(b, b, factor, count=_TILE)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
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
        asc.data_copy(out_gm[offset:], rounded, count=_TILE)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _residual_phase(down: asc.GlobalAddress, residual: asc.GlobalAddress, out: asc.GlobalAddress,
                    elements: asc.ConstExpr[int], round_output: asc.ConstExpr[bool]):
    down_gm, residual_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    down_gm.set_global_buffer(down)
    residual_gm.set_global_buffer(residual)
    out_gm.set_global_buffer(out)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, _TILE)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, _TILE)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 2048, _TILE)
    for offset in asc.range(asc.get_block_idx() * _TILE, elements, asc.get_block_num() * asc.get_task_ratio() * _TILE):
        asc.data_copy(a, down_gm[offset:], count=_TILE)
        asc.data_copy(b, residual_gm[offset:], count=_TILE)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.add(a, a, b, count=_TILE)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if round_output:
            asc.cast(rounded, a, asc.RoundMode.CAST_RINT, count=_TILE)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(a, rounded, asc.RoundMode.CAST_NONE, count=_TILE)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], a, count=_TILE)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _fused_mlp_kernel(x: asc.GlobalAddress, w_gate: asc.GlobalAddress, w_up: asc.GlobalAddress,
                      w_down: asc.GlobalAddress, residual: asc.GlobalAddress, inverse: asc.GlobalAddress,
                      gate: asc.GlobalAddress, up: asc.GlobalAddress, activated: asc.GlobalAddress,
                      down: asc.GlobalAddress, out: asc.GlobalAddress, workspace: asc.GlobalAddress,
                      gate_tiling: asc.adv.TCubeTiling, down_tiling: asc.adv.TCubeTiling, rows: asc.ConstExpr[int],
                      padded_rows: asc.ConstExpr[int], hidden: asc.ConstExpr[int], intermediate: asc.ConstExpr[int],
                      deferred: asc.ConstExpr[bool], round_output: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    pipe = asc.TPipe()
    if asc.ascend_is_aic():
        if core < gate_tiling.used_core_num:
            _cube_io_phase(pipe, x, w_gate, gate, workspace, gate_tiling, core)
            _cube_io_phase(pipe, x, w_up, up, workspace, gate_tiling, core)
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        _activate_phase(gate, up, inverse, activated, rows, padded_rows, intermediate, deferred)
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        if core < down_tiling.used_core_num:
            _cube_io_phase(pipe, activated, w_down, down, workspace, down_tiling, core)
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        _residual_phase(down, residual, out, rows * hidden, round_output)


def fused_mlp_bf16(x, w_gate, w_up, w_down, residual, inverse=None, *, round_output=True, return_intermediates=False):
    """IO BF16 weights; optional inverse[T,8] scales FP32 gate/up after GEMM."""
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError('x must be nonempty [T,H]')
    rows, hidden = x.shape
    if w_gate.ndim != 2 or w_gate.shape[0] != hidden or w_up.shape != w_gate.shape:
        raise ValueError('gate/up must be IO [H,I]')
    intermediate = w_gate.shape[1]
    if hidden % 256 or intermediate < 256 or intermediate % 256:
        raise ValueError('H and I must be positive multiples of 256')
    if w_down.shape != (intermediate, hidden) or residual.shape != x.shape:
        raise ValueError('down must be [I,H] and residual must be [T,H]')
    values = [(x, torch.bfloat16), (w_gate, torch.bfloat16), (w_up, torch.bfloat16), (w_down, torch.bfloat16),
              (residual, torch.float32)]
    if inverse is not None:
        if inverse.shape != (rows, 8):
            raise ValueError('inverse must have shape [T,8]')
        values.append((inverse, torch.float32))
    if any(t.dtype != dtype or t.device != x.device or not t.is_contiguous() for t, dtype in values):
        raise ValueError('all operands must be contiguous on one device with specified dtypes')
    if any(t.data_ptr() % 32 for t, _ in values):
        raise ValueError('all operand base addresses must be 32-byte aligned')
    padded_rows = (rows + 15) // 16 * 16
    xp = x if padded_rows == rows else pad_rows(x, padded_rows)
    gate = torch.empty((padded_rows, intermediate), dtype=torch.float32, device=x.device)
    up = torch.empty_like(gate)
    activated = torch.empty((padded_rows, intermediate), dtype=torch.bfloat16, device=x.device)
    down = torch.empty((padded_rows, hidden), dtype=torch.float32, device=x.device)
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    workspace = torch.empty((_WORKSPACE_BYTES, ), dtype=torch.uint8, device=x.device)
    inv = torch.empty((8, ), dtype=torch.float32, device=x.device) if inverse is None else inverse
    tg = _build_tiling(padded_rows, intermediate, hidden, False, False, torch.float32)
    td = _build_tiling(padded_rows, hidden, intermediate, False, False, torch.float32)
    from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
    readonly_launch_argument(tg)
    readonly_launch_argument(td)
    launch(_fused_mlp_kernel, max(tg.used_core_num, td.used_core_num), x.device, xp, w_gate, w_up, w_down, residual,
           inv, gate, up, activated, down, out, workspace, tg, td, rows, padded_rows, hidden, intermediate, inverse
           is not None, round_output)
    if return_intermediates:
        return out, gate[:rows], up[:rows], activated[:rows], down[:rows]
    return out
