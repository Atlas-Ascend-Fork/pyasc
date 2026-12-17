# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""QSA Cube products that directly address shared KV heads and ragged score rows."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from ..linear.routed_projection import _launch_cube, _plan, _workspace
from ..linear.split_projection import _sum_splits


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _attention_product(x: asc.GlobalAddress, kv: asc.GlobalAddress, output: asc.GlobalAddress,
                       tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress, rows: int, keys: int, pitch: int,
                       kv_stride: int, x_stride: int, kv_row: int, x_row: int, spec: asc.ConstExpr[tuple]):
    groups, heads_per_kv, scores, parts = spec
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(kv)
    c.set_global_buffer(output)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, scores),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, c.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    columns = keys if scores else 256
    target_pitch = pitch if scores else 256
    depth = 256 if scores else keys
    step = (depth + parts - 1) // parts
    row_tiles = rows.ceildiv(tiling.single_core_m)
    col_tiles = (columns + tiling.single_core_n - 1) // tiling.single_core_n
    grid = row_tiles * col_tiles
    for job in asc.range(asc.get_block_idx(), groups * grid * parts, asc.get_block_num()):
        part = job // (grid * groups)
        group = job // grid % groups
        row = job % row_tiles * tiling.single_core_m
        col = job // row_tiles % col_tiles * tiling.single_core_n
        begin = part * step
        if scores:
            a.set_global_buffer(x + group * x_stride + row * x_row)
            b.set_global_buffer(kv + (group // heads_per_kv) * kv_stride + col * kv_row)
            mm.set_org_shape(rows, keys, x_row, kv_row, pitch)
        else:
            a.set_global_buffer(x + group * x_stride + row * x_row + begin)
            b.set_global_buffer(kv + (group // heads_per_kv) * kv_stride + begin * kv_row + col)
            mm.set_org_shape(rows, kv_row, x_row, keys, 256)
        c.set_global_buffer(output + ((part * groups + group) * rows + row) * target_pitch + col)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, scores)
        mm.set_tail((rows - row).min(tiling.single_core_m).cast(asc.int32),
                    (columns - col).min(tiling.single_core_n).cast(asc.int32),
                    (depth - begin).min(step).cast(asc.int32))
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _qsa_qk_cube(q: asc.GlobalAddress, k: asc.GlobalAddress, out: asc.GlobalAddress, rows: int, keys: int, pitch: int,
                 k_stride: int, q_stride: int, k_row: int, q_row: int, groups: asc.ConstExpr[int],
                 heads_per_kv: asc.ConstExpr[int]):
    """Low-level FIX_M-pipelined QK^T BF16 Cube product for head_dim=256."""
    # Cube SRAM (m_tile=128, n_tile=256, head_dim=256, k_step=64):
    #   A1 [0..4*a_slab B) + B1 [4*a_slab B..) double-buffered slabs; A2/B2 double-buffered k_step; CO1 = 128x256 fp32.
    m_tile, n_tile, k_step = 128, 256, 64
    a_slab = m_tile * 256
    b_slab = n_tile * 256
    a_step = m_tile * k_step
    b_step = n_tile * k_step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_step)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_tile * n_tile)

    mt = rows.ceildiv(m_tile)
    nt = keys.ceildiv(n_tile)
    total = groups * mt * nt
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    ag, bg, cg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        if heads_per_kv > 1:
            # Group all Q heads sharing a KV head and key tile to maximize L2 reuse of K.
            sub_h = job % heads_per_kv
            rem = job // heads_per_kv
            ti = rem % mt
            rem = rem // mt
            tj = rem % nt
            kv_g = rem // nt
            g = kv_g * heads_per_kv + sub_h
        else:
            g = job // (mt * nt)
            rem = job % (mt * nt)
            ti = rem // nt
            tj = rem % nt
            kv_g = g
        row = ti * m_tile
        col = tj * n_tile
        height = (rows - row).min(m_tile)
        width = (keys - col).min(n_tile)
        padded_m = height.ceildiv(16) * 16
        padded_n = width.ceildiv(16) * 16
        bank = ji % 2
        ao = bank * a_slab
        bo = bank * b_slab
        ag.set_global_buffer(q + g * q_stride + row * q_row)
        bg.set_global_buffer(k + kv_g * k_stride + col * k_row)
        cg.set_global_buffer(out + (g * rows + row) * pitch + col)
        if ji >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], ag, asc.Nd2NzParams(1, height, 256, 0, q_row, padded_m, 1, 0))
        asc.data_copy(b1[bo:], bg, asc.Nd2NzParams(1, width, 256, 0, k_row, padded_n, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        for s in asc.static_range(4):
            l0 = s % 2
            if ji > 0 or s >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, l0 + 4)
            asc.load_data(a2[l0 * a_step:], a1[ao + s * padded_m * k_step:],
                          asc.LoadData2DParams(0, (padded_m * k_step) // 256, 1, 0, 0, False, 0))
            asc.load_data(b2[l0 * b_step:], b1[bo + s * padded_n * k_step:],
                          asc.LoadData2DParams(0, (padded_n * k_step) // 256, 1, 0, 0, False, 0))
            if s == 3 and ji + 2 < n_jobs:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, l0)
            asc.wait_flag(asc.HardEvent.MTE1_M, l0)
            if s == 0:
                if ji > 0:
                    asc.wait_flag(asc.HardEvent.FIX_M, 0)
            asc.mmad(
                acc, a2[l0 * a_step:], b2[l0 * b_step:],
                asc.MmadParams(m=padded_m, n=padded_n, k=k_step, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=(s == 0)))
            if ji + 1 < n_jobs or s + 2 < 4:
                asc.set_flag(asc.HardEvent.M_MTE1, l0 + 4)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(
            cg, acc,
            asc.FixpipeParamsV220(n_size=padded_n, m_size=height, src_stride=padded_m, dst_stride=pitch,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 1 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def attention_product(x, kv, *, scores):
    groups, rows = x.shape[:2]
    kv_groups, keys = kv.shape[:2]
    pitch = (keys + 15) // 16 * 16 if scores else x.size(-1)
    columns = keys if scores else 256
    if kv.stride(-1) != 1 or kv.stride(1) < 256:
        kv = kv.contiguous()
    if x.stride(-1) != 1 or x.stride(1) < x.size(-1):
        x = x.contiguous()
    k_row = max(256, kv.stride(1))
    q_row = max(x.size(-1), x.stride(1))
    if (scores and kv.size(-1) == 256 and x.size(-1) == 256 and x.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
            and rows >= 16 and keys >= 256 and k_row <= 65535 and q_row <= 65535 and k_row % 16 == 0 and q_row % 16 == 0
            and groups % kv_groups == 0 and groups * rows * pitch < (1 << 31)
            and (groups - 1) * x.stride(0) + rows * q_row < (1 << 31)
            and (kv_groups - 1) * kv.stride(0) + keys * k_row < (1 << 31)):
        output = x.new_empty((groups, rows, pitch))
        tiles = groups * ((rows + 127) // 128) * ((keys + 255) // 256)
        launch(_qsa_qk_cube, min(28, tiles), (x, kv, output), (groups, groups // kv_groups),
               dimensions=(rows, keys, pitch, kv.stride(0), x.stride(0), k_row, q_row))
        return output
    # Reproduce the long-K batched MatMul reduction on the 28-core 950PR.
    tiles = groups * ((rows + 255) // 256)
    parts = 28 // tiles if not scores and keys > 3840 and tiles <= 14 else 1
    depth = 256 if scores else (keys + parts - 1) // parts
    output = x.new_empty((groups, rows, pitch if scores else 256))
    dest = x.new_empty((parts, *output.shape), dtype=torch.float32) if parts > 1 else output
    current = stream_id(x.device)
    cores = max(1, 28 // (groups * parts))
    # Cache plans by length bucket. Logical dimensions travel with each submission.
    tiling, blob = _plan((columns + 127) // 128 * 128, (depth + 127) // 128 * 128, max(16, rows), cores, x.device,
                         current, fp32_output=parts > 1, transpose_b=scores)
    row_tiles = (rows + tiling.single_core_m - 1) // tiling.single_core_m
    col_tiles = (columns + tiling.single_core_n - 1) // tiling.single_core_n
    blocks = min(28, groups * parts * row_tiles * col_tiles)
    _launch_cube(_attention_product, blocks, (x, kv, dest), tiling, blob, _workspace(x.device, current),
                 (groups, groups // kv_groups, scores, parts),
                 dimensions=(rows, keys, pitch, kv.stride(0), x.stride(0), k_row, q_row))
    if parts > 1:
        launch(_sum_splits, min(56, (output.numel() + 2047) // 2048), (dest, output), (parts, False),
               dimensions=(output.numel(), 256))
    return output
