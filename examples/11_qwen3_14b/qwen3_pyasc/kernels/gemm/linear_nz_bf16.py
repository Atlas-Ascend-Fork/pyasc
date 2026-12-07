# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 projections with weights prepacked on the CPU in Cube NZ layout.

Packing preserves every BF16 bit and is performed once while loading weights.
The execution path uses PyAsc Cube Matmul, including true M=1/M=4 tails.
"""
from functools import lru_cache

import torch
import asc
import asc.lib.host as host
import asc.lib.runtime as rt
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace


@asc.jit
def cube_nz_phase(pipe, x: asc.GlobalAddress, weight: asc.GlobalAddress, out: asc.GlobalAddress,
                  workspace: asc.GlobalAddress, t: asc.adv.TCubeTiling, core: int):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(weight)
    c.set_global_buffer(out)
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype,
                             False), b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, b.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                             c.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
        matmul_config=asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                           enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                           enable_mix_dual_master=True))
    asc.adv.register_matmul(pipe, workspace, mm, t)
    mb = t.m.ceildiv(t.single_core_m)
    for tile in asc.range(core, mb * t.n.ceildiv(t.single_core_n), t.used_core_num):
        mi, ni = tile % mb, tile // mb
        mm.set_org_shape(t.m, t.n, t.k_a, t.k_b)
        mm.set_tensor_a(a[mi * t.single_core_m * t.k_a:], False)
        mm.set_tensor_b(b[ni * t.single_core_n * 16:], True)
        mm.set_tail((t.m - mi * t.single_core_m).min(t.single_core_m),
                    (t.n - ni * t.single_core_n).min(t.single_core_n))
        mm.iterate_all(c[mi * t.single_core_m * t.n + ni * t.single_core_n:])
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def pack_weight_nz_cpu(weight):
    if weight.device.type != 'cpu' or weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError('NZ packing requires a CPU BF16 OI matrix')
    n, k = weight.shape
    if n % 16 or k % 16:
        raise ValueError('NZ weight dimensions must be 16-aligned')
    return weight.reshape(n, k // 16, 16).permute(1, 0, 2).contiguous().reshape(n, k)


@asc.jit(matmul_cube_only=True)
def _linear_nz_kernel(x: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress,
                      workspace: asc.GlobalAddress, t: asc.adv.TCubeTiling):
    if asc.ascend_is_aic():
        a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        a.set_global_buffer(x)
        b.set_global_buffer(weight)
        c.set_global_buffer(output)
        pipe = asc.TPipe()
        mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
                            b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, b.dtype, True),
                            c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                 c.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                                   asc.float32))
        asc.adv.register_matmul(pipe, workspace, mm, t)
        mb = t.m.ceildiv(t.single_core_m)
        for tile in asc.range(asc.get_block_idx(), mb * t.n.ceildiv(t.single_core_n), t.used_core_num):
            mi, ni = tile % mb, tile // mb
            mm.set_org_shape(t.m, t.n, t.k_a, t.k_b)
            mm.set_tensor_a(a[mi * t.single_core_m * t.k_a:], False)
            mm.set_tensor_b(b[ni * t.single_core_n * 16:], True)
            mm.set_tail((t.m - mi * t.single_core_m).min(t.single_core_m),
                        (t.n - ni * t.single_core_n).min(t.single_core_n))
            mm.iterate_all(c[mi * t.single_core_m * t.n + ni * t.single_core_n:])
        mm.end()
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=128)
def nz_tiling(m, n, k, dtype, device, soc, cores, base_n=0, base_k=0):
    if min(m, n, k, cores) < 1 or n % 16 or k % 16:
        raise ValueError('NZ tiling needs positive dimensions and 16-aligned N and K')
    builder = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    builder.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    builder.set_b_type(host.TPosition.GM, host.CubeFormat.NZ, host.DataType.DT_BF16, True)
    cd = host.DataType.DT_FLOAT if dtype == torch.float32 else host.DataType.DT_BF16
    builder.set_c_type(host.TPosition.GM, host.CubeFormat.ND, cd)
    builder.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    # The Cube loader transfers NZ fragments in blocks of 16. A split such
    # as ceil(17408 / 20) = 871 starts some cores inside a fragment and can
    # read past the last packed K plane. Split only at full fragment boundaries.
    n_fragments = n // 16
    # For the measured small-M Q/O and vocabulary projections a 128x128
    # base tile uses more bandwidth. Round the final core's start as well:
    # an incomplete group of 128-column tiles is still a valid final panel.
    small_bf16 = (not base_n and dtype == torch.bfloat16 and m in (1, 4) and k == 5120 and n in (5120, 34816, 151936)
                  and cores == 20)
    prefill_tile = None
    if not base_n and dtype == torch.bfloat16 and cores == 20:
        if (n, k) == (17408, 5120):
            prefill_tile = {
                256: (128, 128, 128, 64), 512: (128, 512, 256, 64), 1024: (128, 256, 128, 64), 2048:
                (128, 256, 128, 64), 4096: (256, 512, 128, 128)
            }.get(m)
        elif (n, k) == (34816, 5120) and m in (128, 256, 512, 1024, 2048, 4096):
            prefill_tile = (128, 512, 256, 64)
        elif (n, k) == (1024, 5120):
            prefill_tile = {2048: (256, 512, 128, 128), 4096: (256, 1024, 256, 64)}.get(m)
    split_count = cores if small_bf16 or prefill_tile else next(
        count for count in range(min(cores, n_fragments), 0, -1) if n_fragments % count == 0)
    builder.set_dim(split_count)
    builder.set_org_shape(m, n, k)
    builder.set_shape(m, n, k)
    builder.enable_bias(False)
    builder.set_buffer_space(-1, -1, -1)
    if small_bf16:
        columns_per_core = ((n + cores * 128 - 1) // (cores * 128)) * 128
        builder.set_single_shape(16 if n == 34816 else -1, columns_per_core, -1)
        builder.set_fix_split(16, 128, 256 if n == 34816 else 128)
    elif prefill_tile:
        rows, columns, base_columns, base_inner = prefill_tile
        builder.set_single_shape(rows, columns, -1)
        builder.set_fix_split(128, base_columns, base_inner)
    elif base_n:
        builder.set_fix_split(16 if m <= 16 else 128, base_n, base_k)
    t = asc.adv.TCubeTiling()
    if builder.get_tiling(t) != 0 or t.used_core_num < 1:
        raise RuntimeError('NZ BF16 tiling failed for %s' % ((m, n, k, base_n, base_k), ))
    # The planner may split the cores across M as well as N. Even a core
    # count dividing N/16 can then yield a fractional NZ panel for a tail M.
    if not base_n and (t.single_core_n % 16 or t.base_n % 16):
        panel = 128 if n % 128 == 0 else 16
        rows = 16 if m < 128 else 128
        builder.set_single_shape(rows, panel, -1)
        builder.set_fix_split(rows, panel, 64 if k % 64 == 0 else 16)
        t = asc.adv.TCubeTiling()
        if builder.get_tiling(t) != 0 or t.used_core_num < 1:
            raise RuntimeError(f'Could not construct aligned NZ panels for M={m}, N={n}, K={k}')
    if t.single_core_n <= 0 or t.single_core_n % 16 or t.base_n <= 0 or t.base_n % 16:
        raise RuntimeError(f'Unaligned NZ projection tile N={n}, '
                           f'singleCoreN={t.single_core_n}, baseN={t.base_n}')
    if small_bf16:
        allowed_k = (64, 128, 256, 512) if n == 34816 else (128, )
        if (t.base_n != 128 or t.base_k not in allowed_k or k % t.base_k or t.single_core_n % 128
                or t.single_core_k != k or t.used_core_num > cores):
            raise RuntimeError('Unsupported aligned small-M projection geometry')
    if prefill_tile and (t.single_core_n % t.base_n or n % t.base_n or t.single_core_k != k or t.base_k <= 0
                         or k % t.base_k or t.used_core_num > cores):
        raise RuntimeError('Unsupported aligned prefill projection geometry')
    return t


def projection_tiling(m, n, k, dtype, packed=False):
    if not packed:
        from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling
        return _build_tiling(m, n, k, False, False, dtype)
    cores = max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
    return nz_tiling(m, n, k, dtype, rt.current_device(), rt.get_soc_version(), cores)


def linear_nz_bf16(x, weight, *, output_dtype=torch.bfloat16, name='projection', base_n=0, base_k=0):
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1] or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16):
        raise ValueError('Expected BF16 x[M,K] and prepacked NZ weight[N,K]')
    if (x.device.type != 'npu' or weight.device != x.device or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError('NZ projection inputs must be contiguous on the same NPU')
    if weight.shape[0] % 16 or weight.shape[1] % 16 or x.shape[0] < 1:
        raise ValueError('NZ weight dimensions must be 16-aligned and M positive')
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError('NZ output must be BF16 or FP32')
    m, k = x.shape
    n = weight.shape[0]
    out = decode_empty(('linear_nz', name), (m, n), dtype=output_dtype, device=x.device)
    if (m in (2, 4, 8, 16, 32) and n == k == 5120 and name == 'o' and output_dtype == torch.bfloat16
            and not (base_n or base_k)):
        from qwen3_pyasc.kernels.gemm.panel_mlp import direct_kernel
        # Each Cube reads four 64-wide K pieces from the original full NZ weight.
        launch(direct_kernel, n // 256, x.device, x, weight, out, m, n, k, (m + 15) // 16 * 16, 256, 64, n, 4)
        return out
    if (m in (8, 16, 32) and n == k == 5120 and name == 'q' and output_dtype == torch.bfloat16
            and not (base_n or base_k)):
        from qwen3_pyasc.kernels.gemm.panel_mlp import direct_kernel
        # Each core reads a 128-column strip of the existing full NZ weight.
        launch(direct_kernel, n // 128, x.device, x, weight, out, m, n, k, (m + 15) // 16 * 16, 128, 128, 0)
        return out
    cores = max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
    t = nz_tiling(m, n, k, output_dtype, rt.current_device(), rt.get_soc_version(), cores, base_n, base_k)
    readonly_launch_argument(t)
    launch(_linear_nz_kernel, t.used_core_num, x.device, x, weight, out, _workspace(x.device), t)
    return out
