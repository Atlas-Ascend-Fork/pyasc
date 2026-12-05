# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3 Cube matmul shared by the independent and vLLM Qwen4 frontends."""
import ctypes
from functools import lru_cache

import asc
import asc.lib.host as host
import asc.runtime.config as config
import torch

from .request_rows import logical_input


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def matmul_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
                  workspace: asc.GlobalAddress):
    block = asc.get_block_idx()
    batch = block // tiling.used_core_num
    block = block % tiling.used_core_num
    m_tiles = tiling.m.ceildiv(tiling.single_core_m)
    row = block % m_tiles * tiling.single_core_m
    col = block // m_tiles * tiling.single_core_n
    aa, bb, cc = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    aa.set_global_buffer(a + (batch * tiling.m + row) * tiling.k_a)
    bb.set_global_buffer(b + (batch * tiling.n + col) * tiling.k_b)
    cc.set_global_buffer(c + (batch * tiling.m + row) * tiling.n + col)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, aa.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bb.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, cc.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    m = tiling.m - row
    n = tiling.n - col
    if m > tiling.single_core_m:
        m = tiling.single_core_m
    if n > tiling.single_core_n:
        n = tiling.single_core_n
    mm.set_tensor_a(aa, False)
    mm.set_tensor_b(bb, True)
    mm.set_tail(m, n)
    mm.iterate_all(cc)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=128)
def plan(m, n, k, dtype=torch.bfloat16, output_dtype=torch.float32, *, with_bias=False):
    operand = host.DataType.DT_FLOAT if dtype == torch.float32 else host.DataType.DT_BF16
    result = host.DataType.DT_BF16 if output_dtype == torch.bfloat16 else host.DataType.DT_FLOAT
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    tiler.set_a_type(host.TPosition.GM, host.CubeFormat.ND, operand, False)
    tiler.set_b_type(host.TPosition.GM, host.CubeFormat.ND, operand, True)
    tiler.set_c_type(host.TPosition.GM, host.CubeFormat.ND, result)
    tiler.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    tiler.set_double_buffer(True, True, False, False)
    tiler.set_dim(20)
    tiler.set_org_shape(m, n, k)
    tiler.set_shape(m, n, k)
    tiler.enable_bias(with_bias)
    tiler.set_buffer_space(-1, -1, -1)
    t = asc.adv.TCubeTiling()
    if tiler.get_tiling(t) < 0:
        raise RuntimeError(f"Unsupported Qwen4 projection {(m, n, k)}")
    return t


# Native MatMulV3 split-K widths observed for every row count from 1 to 128
# on the 28-Cube-core 950PR. Keep the unaligned partition boundaries.
WIDE_SPLIT_K = {(4, 8192): 293, (256, 8192): 293, (2048, 4096): 1366}

# Measured native MatMulV3 singleCoreK by full prefill length.
PREFILL_SPLIT_K = {
    1024: {(4, 8192): 1171, (256, 8192): 1171, (2048, 4096): 586},
    1169: {(4, 8192): 1639, (256, 8192): 1639, (2048, 4096): 4096},
    2078: {(4, 8192): 2731, (256, 8192): 2731, (2048, 4096): 4096},
    4096: {(4, 8192): 8192, (256, 8192): 8192, (2048, 4096): 4096},
}


@lru_cache(maxsize=8)
def _validated_wide_device(device):
    from torch_npu.npu.utils import get_cann_version

    properties = torch.npu.get_device_properties(device)
    return (properties.name.startswith("Ascend950PR") and properties.cube_core_num == 28
            and get_cann_version() == "9.2.2")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def sum_k_partials(partials: asc.GlobalAddress, output: asc.GlobalAddress, stride: int, parts: int,
                   tile: asc.ConstExpr[int]):
    offset = asc.get_block_idx() * tile
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(partials + offset)
    dst.set_global_buffer(output + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 10)
    total = buf.get(asc.float32)
    term = total[tile:]
    rounded = buf.get(asc.bfloat16)[tile * 4:]
    asc.data_copy(total, src, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for part in asc.range(1, parts):
        asc.data_copy(term, src[part * stride:], count=tile)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.add(total, total, term, count=tile)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(rounded, total, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, rounded, count=tile)


def _pack_k_parts(matrix, width, parts):
    rows, k = matrix.shape
    full = torch.nn.functional.pad(matrix, (0, parts * width - k)) if parts * width != k else matrix
    slabs = full.reshape(rows, parts, width).transpose(0, 1)
    return torch.nn.functional.pad(slabs, (0, -width % 16, 0, -rows % 16)).contiguous()


def wide_projection(x, weight, *, row_offset=0, logical_rows=None):
    n, k = weight.shape
    if k == 0 or x.shape[-1:] != (k, ):
        return torch.nn.functional.linear(x, weight)
    rows = x.numel() // k
    reference_rows = rows if logical_rows is None else logical_rows
    if (x.device.type != "npu" or x.device != weight.device or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not _validated_wide_device(x.device)):
        if logical_rows is not None and rows != logical_rows:
            reference = logical_input(x.reshape(rows, k), row_offset, logical_rows)
            return torch.nn.functional.linear(reference, weight)[row_offset:row_offset + rows]
        return torch.nn.functional.linear(x, weight)
    width = PREFILL_SPLIT_K.get(reference_rows, {}).get((n, k), k)
    if not torch.are_deterministic_algorithms_enabled():
        if 0 < reference_rows <= 256:
            width = WIDE_SPLIT_K.get((n, k), k)
        elif (n, k) in ((4, 8192), (256, 8192)) and 257 <= reference_rows <= 1152:
            width = (586, 911, 1171, 1639)[(reference_rows - 257) // 256]
    else:
        width = k
    if width == k:
        return projection(x, weight)
    if (reference_rows, n, k) == (1024, 2048, 4096):
        # The first 28 tiles (4 row tiles × 7 column tiles) finish on separate
        # cores. MatMulV3 splits K only for the four remaining 256-column tiles.
        full = projection(x, weight[:1792])
        tail = _split_k_projection(x, weight[1792:], width)
        return torch.cat((full, tail), dim=-1)
    return _split_k_projection(x, weight, width)


def _split_k_projection(x, weight, width):
    n, k = weight.shape
    rows = x.numel() // k
    parts = (k + width - 1) // width
    a = _pack_k_parts(x.reshape(-1, k), width, parts)
    b = _pack_k_parts(weight, width, parts)
    m, padded_k = a.shape[1:]
    padded_n = b.size(1)
    partials = x.new_empty((parts, m, padded_n), dtype=torch.float32)
    t = plan(m, padded_n, padded_k)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    workspace = x.new_empty(16 << 20, dtype=torch.uint8)
    matmul_kernel[parts * t.used_core_num, stream](a, b, partials, t, workspace)
    result = x.new_empty((rows, padded_n))
    tile = min(256, padded_n)
    sum_k_partials[rows * padded_n // tile, stream](partials, result, m * padded_n, parts, tile)
    return result[:, :n].reshape(*x.shape[:-1], n)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def round_cube_tiles(src: asc.GlobalAddress, dest: asc.GlobalAddress, start: int):
    offset = (start + asc.get_block_idx()) * 256
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + offset)
    out.set_global_buffer(dest + offset)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1536)
    x = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[512:]
    asc.data_copy(x, inp, count=256)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=256)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=256)


def projection(x, weight, *, cube_bf16_output=False):
    columns, k = weight.shape
    if x.shape[-1] != k or x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("Expected compatible BF16 projection inputs")
    rows = x.reshape(-1, k).contiguous()
    if k % 16 or columns % 16:
        weight = torch.nn.functional.pad(weight, (0, -k % 16, 0, -columns % 16))
        rows = torch.nn.functional.pad(rows, (0, -k % 16))
    n, k = weight.shape
    m = len(rows)
    padded = (m + 15) // 16 * 16
    if padded != m:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, padded - m))
    # Both modes submit the entire K dimension to one Cube matmul. Compare
    # BF16 writeback with staging through FP32 GM and a separate device cast.
    out = x.new_empty((padded, n), dtype=x.dtype if cube_bf16_output else torch.float32)
    if m:
        t = plan(padded, n, k, output_dtype=out.dtype)
        workspace = x.new_empty(16 << 20, dtype=torch.uint8)
        weight = weight.contiguous()
        stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
        matmul_kernel[t.used_core_num, stream](rows, weight, out, t, workspace)
    if out.dtype != x.dtype:
        rounded = x.new_empty(out.shape)
        tiles = out.numel() // 256
        for start in range(0, tiles, 65535):
            round_cube_tiles[min(tiles - start, 65535), stream](out, rounded, start)
        out = rounded
    return out[:m, :columns].reshape(*x.shape[:-1], columns)


def chunk_matmul(a, b):
    """Batched FP32 matmul for 64-token DeltaNet chunks with aligned dimensions."""
    bs, m, k = a.reshape(-1, *a.shape[-2:]).shape
    n = b.shape[-1]
    aa = a.contiguous().reshape(bs, m, k)
    bb = b.transpose(-2, -1).contiguous().reshape(bs, n, k)
    out = a.new_empty((bs, m, n))
    t = plan(m, n, k, torch.float32)
    per_launch = max(1, 65535 // t.used_core_num)
    stream = ctypes.c_void_p(torch.npu.current_stream(a.device).npu_stream)
    workspace = a.new_empty(16 << 20, dtype=torch.uint8)
    for begin in range(0, bs, per_launch):
        jobs = min(bs - begin, per_launch) * t.used_core_num
        matmul_kernel[jobs, stream](aa[begin:], bb[begin:], out[begin:], t, workspace)
    return out.view(*a.shape[:-1], n)
