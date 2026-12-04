# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Serial Cube groups in one launch, with unchanged per-matrix tiling."""
import torch
import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _offsets, _workspace
from qwen3_pyasc.kernels.tensor_ops import pad_rows


@asc.jit
def cube_phase(pipe, x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress, scratch: asc.GlobalAddress,
               t: asc.adv.TCubeTiling, core: int, ax: int, bw: int, cy: int, trans: asc.ConstExpr[bool]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(y)
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype,
                             False), b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, b.dtype, trans),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                             c.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
        matmul_config=asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                           enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                           enable_mix_dual_master=True))
    asc.adv.register_matmul(pipe, scratch, mm, t)
    tiles = t.m.ceildiv(t.single_core_m) * t.n.ceildiv(t.single_core_n)
    for tile in asc.range(core, tiles, t.used_core_num):
        ao, bo, co, unused, tm, tn = _offsets(t, tile, trans)
        mm.set_org_shape(t.m, t.n, t.k_a, t.k_b)
        mm.set_tensor_a(a[ax + ao:], False)
        mm.set_tensor_b(b[bw + bo:], trans)
        mm.set_tail(tm, tn)
        mm.iterate_all(c[cy + co:])
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _grouped_projection_kernel(x: asc.GlobalAddress, w0: asc.GlobalAddress, w1: asc.GlobalAddress,
                               w2: asc.GlobalAddress, y0: asc.GlobalAddress, y1: asc.GlobalAddress,
                               y2: asc.GlobalAddress, scratch: asc.GlobalAddress, t0: asc.adv.TCubeTiling,
                               t1: asc.adv.TCubeTiling, t2: asc.adv.TCubeTiling, groups: asc.ConstExpr[int]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    pipe = asc.TPipe()
    for group in asc.range(groups):
        if asc.ascend_is_aic():
            if group == 0:
                if core < t0.used_core_num:
                    cube_phase(pipe, x, w0, y0, scratch, t0, core, 0, 0, 0, False)
            elif group == 1:
                if core < t1.used_core_num:
                    cube_phase(pipe, x, w1, y1, scratch, t1, core, 0, 0, 0, False)
            else:
                if core < t2.used_core_num:
                    cube_phase(pipe, x, w2, y2, scratch, t2, core, 0, 0, 0, False)
        asc.sync_all(is_aiv_only=False)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _batched_linear_kernel(x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress, scratch: asc.GlobalAddress,
                           t: asc.adv.TCubeTiling, groups: asc.ConstExpr[int], xs: int, ws: int, ys: int, wo: int,
                           trans: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    pipe = asc.TPipe()
    for group in asc.range(groups):
        if asc.ascend_is_aic():
            if core < t.used_core_num:
                cube_phase(pipe, x, w, y, scratch, t, core, group * xs, wo + group * ws, group * ys, trans)
        asc.sync_all(is_aiv_only=False)


def project_group(x, weights):
    rows, k = x.shape
    m = (rows + 15) // 16 * 16
    xp = pad_rows(x, m) if m != rows else x
    out = [torch.empty((m, w.shape[1]), dtype=torch.float32, device=x.device) for w in weights]
    tiles = [_build_tiling(m, w.shape[1], k, False, False, torch.float32) for w in weights]
    for t in tiles:
        readonly_launch_argument(t)
    w = list(weights)
    if len(w) == 2:
        w.append(w[-1])
        out.append(out[-1])
        tiles.append(tiles[-1])
    launch(_grouped_projection_kernel, max(t.used_core_num for t in tiles), x.device, xp, *w, *out,
           _workspace(x.device), *tiles, len(weights))
    return tuple(y[:rows] for y in out[:len(weights)])


def batched_linear(x, weights, n, k, *, trans, weight_offset=0):
    groups, m, _ = x.shape
    output = torch.empty((groups, m, n), dtype=torch.float32, device=x.device)
    t = _build_tiling(m, n, k, False, trans, torch.float32)
    readonly_launch_argument(t)
    launch(_batched_linear_kernel, t.used_core_num, x.device, x, weights, output, _workspace(x.device), t, groups,
           x.stride(0), weights.stride(0), m * n, weight_offset, trans)
    return output
