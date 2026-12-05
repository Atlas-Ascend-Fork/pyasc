# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes
from functools import lru_cache
from typing import Tuple

import torch

import asc

import asc.lib.host as host
from asc.runtime.device_struct import DeviceStruct

USE_CORE_NUM = 20
IS_TRANS_A = False
IS_TRANS_B = True


@asc.jit(matmul_cube_only=True)
def matmul_kernel(
    a: asc.GlobalAddress,
    b: asc.GlobalAddress,
    c: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    nz: asc.ConstExpr[bool],
    activation_nz: asc.ConstExpr[bool] = False,
    output_nz: asc.ConstExpr[bool] = False,
):
    offset_a, offset_b, offset_c, tail_m, tail_n = calc_offsets(tiling, IS_TRANS_A, IS_TRANS_B)
    a_global = asc.GlobalTensor()
    b_global = asc.GlobalTensor()
    c_global = asc.GlobalTensor()
    if activation_nz:
        offset_a = offset_a // tiling.k_a * 16
    a_global.set_global_buffer(a + offset_a)
    if nz:
        offset_b = offset_b // tiling.k_b * 16
    b_global.set_global_buffer(b + offset_b)
    if output_nz:
        offset_c = (offset_c // tiling.n) * 16 + (offset_c % tiling.n) * tiling.m
    c_global.set_global_buffer(c + offset_c)
    pipe = asc.TPipe()
    matmul = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if activation_nz else asc.CubeFormat.ND,
                             a_global.dtype, IS_TRANS_A),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if nz else asc.CubeFormat.ND, b_global.dtype,
                             IS_TRANS_B),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if output_nz else asc.CubeFormat.ND, c_global.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, matmul, tiling)
    if asc.get_block_idx() < tiling.used_core_num:
        matmul.set_tensor_a(a_global, IS_TRANS_A)
        matmul.set_tensor_b(b_global, IS_TRANS_B)
        matmul.set_tail(tail_m, tail_n)
        matmul.iterate_all(c_global)
        matmul.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def calc_offsets(tiling: asc.adv.TCubeTiling, is_trans_a: bool = False,
                 is_trans_b: bool = False) -> Tuple[int, int, int, int, int]:
    block_idx = asc.get_block_idx()
    m_single_blocks = tiling.m.ceildiv(tiling.single_core_m)
    m_index = block_idx % m_single_blocks
    n_index = block_idx // m_single_blocks
    offset_a = m_index * tiling.k_a * tiling.single_core_m
    if is_trans_a:
        offset_a = m_index * tiling.single_core_m
    offset_b = n_index * tiling.single_core_n
    if is_trans_b:
        offset_b = n_index * tiling.k_b * tiling.single_core_n
    offset_c = m_index * tiling.n * tiling.single_core_m + n_index * tiling.single_core_n
    tail_m = tiling.m - m_index * tiling.single_core_m
    if tail_m >= tiling.single_core_m:
        tail_m = tiling.single_core_m
    tail_n = tiling.n - n_index * tiling.single_core_n
    if tail_n >= tiling.single_core_n:
        tail_n = tiling.single_core_n
    return offset_a, offset_b, offset_c, tail_m, tail_n


@lru_cache(maxsize=128)
def generate_tiling(m, n, k, dtype, nz=False, activation_nz=False, output_nz=False):
    input_type = host.DataType.DT_BF16 if dtype == torch.bfloat16 else host.DataType.DT_FLOAT16
    matmul_tiling = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    matmul_tiling.set_a_type(host.TPosition.GM, host.CubeFormat.NZ if activation_nz else host.CubeFormat.ND, input_type,
                             IS_TRANS_A)
    matmul_tiling.set_b_type(host.TPosition.GM, host.CubeFormat.NZ if nz else host.CubeFormat.ND, input_type,
                             IS_TRANS_B)
    matmul_tiling.set_c_type(host.TPosition.GM, host.CubeFormat.NZ if output_nz else host.CubeFormat.ND, input_type)
    matmul_tiling.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)

    matmul_tiling.set_double_buffer(True, True, False, False)
    matmul_tiling.set_dim(USE_CORE_NUM)
    matmul_tiling.set_org_shape(m, n, k)
    matmul_tiling.set_shape(m, n, k)
    matmul_tiling.enable_bias(False)
    matmul_tiling.set_buffer_space(-1, -1, -1)

    tiling = asc.adv.TCubeTiling()
    if matmul_tiling.get_tiling(tiling) < 0:
        raise RuntimeError(f"Unsupported projection dimensions {(m, n, k)}")

    if nz and 1 <= m <= 32 and k == 4096 and n in (6144, 24576) and not (activation_nz or output_nz):
        # QKV fits in one wave of twenty Cubes; gate/up streams several waves.
        tiling.single_core_m = max(16, m)
        width = 320 if n == 6144 else 256
        tiling.single_core_n = width
        tiling.used_core_num = (n + width - 1) // width

    if nz and not (activation_nz or output_nz) and m == 256 and k == n == 4096:
        # Cover this token-major attention output in one wave of 16 Cubes.
        tiling.single_core_m = 128
        tiling.single_core_n = 512
        tiling.used_core_num = 16

    if nz and m >= 512 and (k, n) in ((4096, 6144), (4096, 4096), (4096, 24576), (12288, 4096)):
        # Schedule several waves of aligned rectangles on the twenty Cubes.
        # Appending decode rows to a full prompt then adds only a short strip
        # of blocks; the other rectangles keep their original sizes.
        sm = 256 if n == 24576 else 128
        sn = 256 if k == 12288 else 512
        # Mixed chunks append up to 32 decode rows. Their narrow final strip
        # changes the balance across the twenty Cube cores.
        if m == 3072 and n in (4096, 6144):
            sm, sn = 512, 256
        elif n == 4096 and (m == 3088 or (m == 4096 and k == 4096)):
            sm, sn = 256, 256
        elif 1024 <= m <= 2080 and k == n == 4096:
            sm, sn = (128, 768) if m % 1024 == 0 else (256, 1024)
        elif 2048 <= m <= 2080 and k == 12288 and n == 4096:
            sm, sn = (128 if m == 2048 else 256), 384
        elif m >= 2048 and k == 4096 and n == 6144:
            sm, sn = 256, 512
        blocks = ((m + sm - 1) // sm) * ((n + sn - 1) // sn)
        if blocks <= 65535:
            tiling.single_core_m = sm
            tiling.single_core_n = sn
            tiling.used_core_num = blocks

    return tiling


@lru_cache(maxsize=None)
def device_plan(tiling, device):
    return DeviceStruct(tiling, device)


def pack_nz(weight):
    """Pack [N,K] BF16 checkpoint weights in physical [K/16,N,16] order."""
    n, k = weight.shape
    return weight.view(n, k // 16, 16).transpose(0, 1).contiguous().view(n, k)


def prefill_matmul(a, weight, *, nz=False, packed_input=False, packed_output=False):
    """Compute token-major activations times a row-major [out, in] BF16 weight."""
    if a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]:
        raise ValueError("Expected [M,K] times [N,K] weights")
    if a.dtype != torch.bfloat16 or weight.dtype != a.dtype or a.device != weight.device or a.device.type != "npu":
        raise ValueError("Expected BF16 inputs on the same NPU")
    m, k = a.shape
    n = weight.shape[0]
    if not m:
        return a.new_empty((0, n))
    if k % 16 or n % 16:
        raise ValueError("Expected 16-aligned projection dimensions")
    # Small ND activations and ND outputs allow an exact Cube tail. NZ
    # activations use full 16-row blocks in physical memory.
    native_tail = nz and m < 128 and not (packed_input or packed_output)
    padded = m if native_tail else (m + 15) // 16 * 16
    if m != padded:
        if packed_input or packed_output:
            raise ValueError("Packed activations require a multiple of 16 rows")
        storage = a.new_zeros((padded, k))
        storage[:m].copy_(a)
        a = storage
    out = a.new_empty((padded, n))
    # The Cube can read these short attention outputs directly in token order.
    direct_input = padded in (128, 256) and k == n == 4096 and not packed_output
    activation_nz = packed_input or (nz and m >= 128 and not direct_input)
    if activation_nz and not packed_input:
        a = pack_nz(a)
    plan = generate_tiling(padded, n, k, a.dtype, nz, activation_nz, packed_output)
    scratch = a.new_empty(16 << 20, dtype=torch.uint8)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    matmul_kernel[plan.used_core_num, stream](a.contiguous(), weight.contiguous(), out, device_plan(plan, a.device),
                                              scratch, nz, activation_nz, packed_output)
    return out[:m]
