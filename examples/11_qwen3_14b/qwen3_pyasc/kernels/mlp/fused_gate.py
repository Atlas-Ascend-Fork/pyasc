# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Overlap 14B gate/up Cube tiles with BF16 SwiGLU on each Cube's two Vector subcores."""
import asc
from asc.runtime.config import KernelType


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
                         activated: asc.GlobalAddress, scratch: asc.GlobalAddress, tiling: asc.adv.TCubeTiling, m: int,
                         k: asc.ConstExpr[int], n: asc.ConstExpr[int], tile_rows: asc.ConstExpr[int],
                         panel_width: asc.ConstExpr[int]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(middle)
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    row_tiles = m // tile_rows
    column_tiles = n // panel_width
    count = row_tiles * column_tiles
    pairs = (count + 2 * cores - 1) // (2 * cores)
    pipe = asc.TPipe()
    cfg = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                               enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                               enable_mix_dual_master=True)
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, asc.bfloat16, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, asc.bfloat16, True),
                        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, asc.bfloat16), matmul_config=cfg)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, scratch, mm, tiling)
        for pair in asc.range(pairs):
            for slot in asc.static_range(2):
                job = (2 * pair + slot) * cores + core
                if job < count:
                    if pair > 0:
                        asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    top = job % row_tiles * tile_rows
                    column = job // row_tiles
                    for half in asc.static_range(2):
                        offset = half * n + column * panel_width
                        mm.set_org_shape(m, panel_width, k, k, n * 2)
                        mm.set_tail(tile_rows, panel_width, k)
                        mm.set_tensor_a(a[top * 16:], False)
                        mm.set_tensor_b(b[offset * k:], True)
                        mm.iterate_all(c[offset * m + top * 16:])
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                    asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        mm.end()
    if asc.ascend_is_aiv():
        for pair in asc.range(pairs):
            for slot in asc.static_range(2):
                job = (2 * pair + slot) * cores + core
                if job < count:
                    top = job % row_tiles * tile_rows
                    column = job // row_tiles
                    asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    _activate(middle, activated, column, m, top, tile_rows, panel_width, n)
                    if job + 2 * cores < count:
                        asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def project_activated_gate(x, weight):
    """Use the paired 512-column weight panels and the existing NZ activation buffers."""
    import asc.lib.runtime as rt
    import torch
    from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
    from qwen3_pyasc.kernels.gemm.panel_mlp import plan
    from qwen3_pyasc.kernels.hf_bf16_ops import _output
    from qwen3_pyasc.runtime.decode_buffers import decode_empty
    from qwen3_pyasc.runtime.launch import launch
    from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument

    rows, width = x.shape
    intermediate = 17408
    if (width != 5120 or rows < 256 or rows % 256 or weight.shape != (2 * intermediate, width)
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError('Expected complete 256-row BF16 NZ tiles and packed Qwen3-14B gate/up weights')
    projected = decode_empty(('linear_nz', 'gate_up'), (rows, 2 * intermediate), dtype=x.dtype, device=x.device)
    activated = _output('swiglu', 'layer.swiglu', (rows, intermediate), x.device, avoid=(projected, x))
    tiling = plan(rows, width, 256, 512, True, True, rt.get_soc_version(), rt.current_device())
    launch(gate_with_activation, 20, x.device, x, weight, projected, activated, _workspace(x.device),
           readonly_launch_argument(tiling), rows, width, intermediate, 256, 512)
    return activated
