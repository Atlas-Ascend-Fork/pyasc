# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Small-batch BF16 projections with register accumulation or a split-K reduction."""

import ctypes
from functools import lru_cache

import asc
import asc.lib.host as host
import asc.runtime.config as config
import torch
from .prefill_matmul import device_plan, prefill_matmul


@asc.jit(kernel_type=config.KernelType.AIC_ONLY)
def small_nz_matmul(a: asc.GlobalAddress, b: asc.GlobalAddress, out: asc.GlobalAddress, m: int, n: int, k: int,
                    tile_m: asc.ConstExpr[int], tile_n: asc.ConstExpr[int], tile_k: asc.ConstExpr[int],
                    splits: asc.ConstExpr[int] = 1):
    block = asc.get_block_idx()
    depth = k // splits
    x, weight, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    if splits == 1:
        col = block * tile_n
        x.set_global_buffer(a)
        weight.set_global_buffer(b + col * 16)
        y.set_global_buffer(out + col)
    else:
        columns = n // tile_n
        part = block // columns
        col = block % columns * tile_n
        x.set_global_buffer(a + part * depth)
        weight.set_global_buffer(b + part * depth * n + col * 16)
        y.set_global_buffer(out + part * m * n + col)

    # A1 and B1 share one byte-addressed L1. Each input has two slots.
    a_size = tile_m * tile_k
    b_size = tile_n * tile_k
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_size)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_size, 2 * b_size)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * tile_n)
    steps = depth // tile_k
    for step in asc.range(steps):
        slot = step % 2
        a_offset = slot * a_size
        b_offset = slot * b_size
        if step >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.data_copy(a1[a_offset:], x[step * tile_k:], asc.Nd2NzParams(1, m, tile_k, 0, k, tile_m, 1, 0))
        asc.data_copy(b1[b_offset:], weight[step * tile_k * n:], asc.DataCopyParams(tile_k // 16, tile_n, n - tile_n,
                                                                                    0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if step >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, slot)
        for group in asc.static_range(tile_m // 16):
            asc.load_data(a2[a_offset + group * tile_k * 16:], a1[a_offset + group * 256:],
                          asc.LoadData2DParams(0, tile_k // 16, tile_m // 16, 0, 0, False, 0))
        asc.load_data(b2[b_offset:], b1[b_offset:], asc.LoadData2DParams(0, b_size // 256, 1, 0, 0, False, 0))
        if step + 2 < steps:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        # MMAD always sees whole 16-row blocks, including for one token.
        # Only the m live rows are written back by Fixpipe.
        asc.mmad(
            acc, a2[a_offset:], b2[b_offset:],
            asc.MmadParams(m=tile_m, n=tile_n, k=tile_k, unit_flag=0, cmatrix_source=False,
                           cmatrix_init_val=(step == 0)))
        if step + 2 < steps:
            asc.set_flag(asc.HardEvent.M_MTE1, slot)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    conversion = asc.QuantModes.NoQuant if splits > 1 else asc.QuantModes.F322BF16
    asc.fixpipe(y, acc,
                asc.FixpipeParamsV220(n_size=tile_n, m_size=m, src_stride=tile_m, dst_stride=n, quant_pre=conversion),
                asc.FixpipeConfig.cfg_row_major())


@asc.jit(matmul_cube_only=True)
def partial(a: asc.GlobalAddress, b: asc.GlobalAddress, out: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
            workspace: asc.GlobalAddress, m: int, n: int, k: int, part_k: asc.ConstExpr[int],
            tile_n: asc.ConstExpr[int], nz: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    col = block % (n // tile_n) * tile_n
    split = block // (n // tile_n)
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a + split * part_k)
    if nz:
        w.set_global_buffer(b + split * part_k * n + col * 16)
    else:
        w.set_global_buffer(b + col * k + split * part_k)
    y.set_global_buffer(out + split * m * n + col)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x.dtype, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if nz else asc.CubeFormat.ND, w.dtype,
                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, y.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_org_shape(m, n, k, k)
    mm.set_tail(m, tile_n, part_k)
    mm.set_tensor_a(x, False)
    mm.set_tensor_b(w, True)
    mm.iterate_all(y)
    mm.end()


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def reduce_parts(src: asc.GlobalAddress, dst: asc.GlobalAddress, stride: int, splits: asc.ConstExpr[int],
                 width: asc.ConstExpr[int]):
    off = asc.get_block_idx() * width
    x, y = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src + off)
    y.set_global_buffer(dst + off)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 10)
    acc = buf.get(asc.float32)
    tmp = acc[width:]
    raw = buf.get(y.dtype)[4 * width:]
    asc.data_copy(acc, x, count=width)
    for s in asc.static_range(1, splits):
        asc.data_copy(tmp, x[s * stride:], count=width)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.add(acc, acc, tmp, count=width)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(y, raw, count=width)


@lru_cache(maxsize=64)
def plan(m, n, k, nz):
    t = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    for setter, trans, dtype in [(t.set_a_type, False, host.DataType.DT_BF16),
                                 (t.set_b_type, True, host.DataType.DT_BF16)]:
        setter(host.TPosition.GM, host.CubeFormat.NZ if trans and nz else host.CubeFormat.ND, dtype, trans)
    t.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    t.set_dim(1)
    t.set_org_shape(m, n, k)
    t.set_shape(m, n, k)
    t.enable_bias(False)
    t.set_buffer_space(-1, -1, -1)
    result = asc.adv.TCubeTiling()
    if t.get_tiling(result) < 0:
        raise ValueError(f"Unsupported small-M projection {m,n,k}")
    return result


def decode_matmul(x, weight, *, nz=False, one_row_partitions=False):
    if x.ndim != 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[-1]:
        raise ValueError("Expected [M,K] activations and [N,K] weights")
    m, k = x.shape
    n = weight.size(0)
    if not 1 <= m <= 64 or n % 128 or k % 64:
        raise ValueError("Expected 1..64 rows and aligned Qwen3 dimensions")
    if any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
           for t in (x, weight)) or x.device.type != "npu":
        raise ValueError("Expected contiguous BF16 NPU operands")
    partition_rows = 1 if one_row_partitions else m
    direct = (k == 4096 and n in (4096, 6144, 24576)) or (partition_rows >= 8 and k == 12288 and n == 4096)
    if nz and m <= 32 and direct:
        if n == 6144:
            tile_n, tile_k = 384, 32
        elif n == 24576:
            tile_n, tile_k = 64, 256
        else:
            tile_n, tile_k = 256, 64
        out = x.new_empty((m, n))
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        tile_m = (m + 15) // 16 * 16
        small_nz_matmul[n // tile_n, stream](x, weight, out, m, n, k, tile_m, tile_n, tile_k)
        return out
    # The packed Qwen3 projections keep the Cubes busy across output columns
    # even for a single token. Splitting K would add an FP32 write and merge.
    full_k = ((k == 4096 and n in (4096, 6144, 24576, 151936)) or (m >= 4 and n == 151936)
              or (partition_rows >= 8 and n in (4096, 6144, 24576)))
    if nz and full_k:
        return prefill_matmul(x, weight, nz=True)
    splits, width = 4, 128
    if nz:
        splits = 2
        if n % 256 == 0:
            width = 256
            if n % 512 == 0 and ((m == 1 and k == 4096 and n <= 6144) or
                                 (m > 1 and k == 12288 and not one_row_partitions)):
                splits, width = 4, 512
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    tmp = x.new_empty((splits, m, n), dtype=torch.float32)
    out = x.new_empty((m, n))
    if nz and partition_rows < 8 and m <= 32 and (n, k) == (4096, 12288):
        # Keep the same FP32 partials and reduction order for the narrow MLP down projection.
        tile_n, tile_k = 512, 32
        small_nz_matmul[n // tile_n * splits, stream](x, weight, tmp, m, n, k, (m + 15) // 16 * 16, tile_n, tile_k,
                                                      splits)
    else:
        work = x.new_empty(16 << 20, dtype=torch.uint8)
        tiling = plan(m, width, k // splits, nz)
        partial[n // width * splits, stream](x, weight, tmp, device_plan(tiling, x.device), work, m, n, k, k // splits,
                                             width, nz)
    reduce_width = 128
    for begin in range(0, m * n, 65535 * reduce_width):
        blocks = min((m * n - begin) // reduce_width, 65535)
        reduce_parts[blocks, stream](tmp.view(-1)[begin:], out.view(-1)[begin:], m * n, splits, reduce_width)
    return out
