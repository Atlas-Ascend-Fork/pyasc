# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compute QSA compressed-key scores and reduce the four index heads in FP32."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _bf16_index_gemm(
    q_ptr: asc.GlobalAddress,
    k_ptr: asc.GlobalAddress,
    dst_ptr: asc.GlobalAddress,
    batches: int,
    rows: int,
    strip_cols: int,
    strip_pitch: int,
    q_bstride: int,
    k_bstride: int,
    k_col_off: int,
    m_tile: asc.ConstExpr[int],
):
    # Index head_dim=128, N-tile=128 compressed keys; a_frags = (m_tile // 16) * (128 // 16) 16x16 fractal blocks.
    a_tile = m_tile * 128
    a_frags = (m_tile // 16) * 8
    # Cube SRAM layout (BF16):
    #   A1 [0..131072 B): 65536 bf16 (up to 4 resident 128x128 Q M-tiles)
    #   B1 [131072..196608 B): 32768 bf16 (2 ping-pong 128x128 K tiles of 16384 bf16)
    #   A2/B2: double-buffered L0 tiles; CO1 acc0/acc1: m_tile x 128 fp32 (4 * a_tile B each).
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 65536)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 131072, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_tile)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, a_tile)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 4 * a_tile, a_tile)

    m_tiles = rows.ceildiv(m_tile)
    n_tiles = strip_cols.ceildiv(128)
    total_nt = batches * n_tiles
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total_nt - bid).ceildiv(bnum) if total_nt > bid else bid * 0
    total_steps = n_jobs * m_tiles

    qg, kg, cg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    loaded_b = bid * 0 - 1
    step_id = bid * 0

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        b_idx = job // n_tiles
        nt = job % n_tiles
        col = nt * 128
        n_valid = (strip_cols - col).min(128)

        if b_idx != loaded_b:
            if loaded_b >= 0:
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            for mt in asc.range(m_tiles):
                r0 = mt * m_tile
                m_v = (rows - r0).min(m_tile)
                qg.set_global_buffer(q_ptr + b_idx * q_bstride + r0 * 128)
                asc.data_copy(a1[mt * a_tile:], qg, asc.Nd2NzParams(1, m_v, 128, 0, 128, m_tile, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
            loaded_b = b_idx

        k_bank = ji % 2
        if ji >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, k_bank)
        kg.set_global_buffer(k_ptr + b_idx * k_bstride + (k_col_off + col) * 128)
        asc.data_copy(b1[k_bank * 16384:], kg, asc.Nd2NzParams(1, n_valid, 128, 0, 128, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, k_bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, k_bank)

        if ji >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, k_bank + 6)
        asc.load_data(b2[k_bank * 16384:], b1[k_bank * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, k_bank)

        for mt in asc.range(m_tiles):
            s_bank = step_id % 2
            r0 = mt * m_tile
            m_v = (rows - r0).min(m_tile)
            if step_id >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            asc.load_data(a2[s_bank * a_tile:], a1[mt * a_tile:], asc.LoadData2DParams(0, a_frags, 1, 0, 0, False, 0))
            asc.set_flag(asc.HardEvent.MTE1_M, s_bank)
            asc.wait_flag(asc.HardEvent.MTE1_M, s_bank)
            if step_id >= 2:
                asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
            if s_bank == 0:
                asc.mmad(
                    acc0, a2, b2[k_bank * 16384:],
                    asc.MmadParams(m=m_tile, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            else:
                asc.mmad(
                    acc1, a2[a_tile:], b2[k_bank * 16384:],
                    asc.MmadParams(m=m_tile, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            if step_id + 2 < total_steps:
                asc.set_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            if mt + 1 == m_tiles and ji + 2 < n_jobs:
                asc.set_flag(asc.HardEvent.M_MTE1, k_bank + 6)
            asc.set_flag(asc.HardEvent.M_FIX, s_bank)
            asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
            cg.set_global_buffer(dst_ptr + (b_idx * rows + r0) * strip_pitch + col)
            if s_bank == 0:
                asc.fixpipe(
                    cg, acc0,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_v, src_stride=m_tile, dst_stride=strip_pitch,
                                          relu_en=True), asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    cg, acc1,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_v, src_stride=m_tile, dst_stride=strip_pitch,
                                          relu_en=True), asc.FixpipeConfig.cfg_row_major())
            if step_id + 2 < total_steps:
                asc.set_flag(asc.HardEvent.FIX_M, s_bank)
            step_id = step_id + 1
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _fp32_index_gemm(
    q_ptr: asc.GlobalAddress,
    k_ptr: asc.GlobalAddress,
    dst_ptr: asc.GlobalAddress,
    batches: int,
    rows: int,
    strip_cols: int,
    strip_pitch: int,
    q_bstride: int,
    k_bstride: int,
    k_col_off: int,
):
    # Cube SRAM layout (FP32, M-tile=64, N-tile=128, K=128 split into two 64-K substeps):
    #   A1 [0..229376 B): 57344 fp32 (up to 7 resident 64x128 Q M-tiles of 8192 fp32)
    #   B1 [262144..393216 B): 32768 fp32 (2 ping-pong 128x128 K tiles of 16384 fp32)
    #   A2: 8192 fp32 (2 ping-pong 64x64 K-halves); B2: 16384 fp32 (2 x 64x128 K-halves)
    #   CO1 acc0/acc1: 64x128 = 8192 fp32 (32768 B each).
    a1 = asc.LocalTensor(asc.float32, asc.TPosition.A1, 0, 57344)
    b1 = asc.LocalTensor(asc.float32, asc.TPosition.B1, 262144, 32768)
    a2 = asc.LocalTensor(asc.float32, asc.TPosition.A2, 0, 8192)
    b2 = asc.LocalTensor(asc.float32, asc.TPosition.B2, 0, 16384)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 8192)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 32768, 8192)

    m_tiles = rows.ceildiv(64)
    n_tiles = strip_cols.ceildiv(128)
    total_nt = batches * n_tiles
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total_nt - bid).ceildiv(bnum) if total_nt > bid else bid * 0
    total_steps = n_jobs * m_tiles

    qg, kg, cg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    loaded_b = bid * 0 - 1
    step_id = bid * 0
    ksub_id = bid * 0

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        b_idx = job // n_tiles
        nt = job % n_tiles
        col = nt * 128
        n_valid = (strip_cols - col).min(128)

        if b_idx != loaded_b:
            if loaded_b >= 0:
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            for mt in asc.range(m_tiles):
                r0 = mt * 64
                m_v = (rows - r0).min(64)
                qg.set_global_buffer(q_ptr + b_idx * q_bstride + r0 * 128)
                asc.data_copy(a1[mt * 8192:], qg, asc.Nd2NzParams(1, m_v, 128, 0, 128, 64, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
            loaded_b = b_idx

        k_bank = ji % 2
        if ji >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, k_bank)
        kg.set_global_buffer(k_ptr + b_idx * k_bstride + (k_col_off + col) * 128)
        asc.data_copy(b1[k_bank * 16384:], kg, asc.Nd2NzParams(1, n_valid, 128, 0, 128, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, k_bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, k_bank)

        if ji >= 1:
            asc.wait_flag(asc.HardEvent.M_MTE1, 6)
        asc.load_data(b2, b1[k_bank * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        asc.load_data(b2[8192:], b1[k_bank * 16384 + 8192:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, k_bank)

        for mt in asc.range(m_tiles):
            s_bank = step_id % 2
            r0 = mt * 64
            m_v = (rows - r0).min(64)
            if step_id >= 2:
                asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
            for ks in asc.static_range(2):
                sub_b = ksub_id % 2
                if ksub_id >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sub_b + 4)
                asc.load_data(a2[sub_b * 4096:], a1[mt * 8192 + ks * 4096:],
                              asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, sub_b)
                asc.wait_flag(asc.HardEvent.MTE1_M, sub_b)
                if s_bank == 0:
                    asc.mmad(
                        acc0, a2[sub_b * 4096:], b2[ks * 8192:],
                        asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(ks == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sub_b * 4096:], b2[ks * 8192:],
                        asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(ks == 0)))
                if ksub_id + 2 < total_steps * 2:
                    asc.set_flag(asc.HardEvent.M_MTE1, sub_b + 4)
                ksub_id = ksub_id + 1
            if mt + 1 == m_tiles and ji + 1 < n_jobs:
                asc.set_flag(asc.HardEvent.M_MTE1, 6)
            asc.set_flag(asc.HardEvent.M_FIX, s_bank)
            asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
            cg.set_global_buffer(dst_ptr + (b_idx * rows + r0) * strip_pitch + col)
            if s_bank == 0:
                asc.fixpipe(
                    cg, acc0,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_v, src_stride=64, dst_stride=strip_pitch, relu_en=True),
                    asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    cg, acc1,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_v, src_stride=64, dst_stride=strip_pitch, relu_en=True),
                    asc.FixpipeConfig.cfg_row_major())
            if step_id + 2 < total_steps:
                asc.set_flag(asc.HardEvent.FIX_M, s_bank)
            step_id = step_id + 1
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _combine_strip(
    src: asc.GlobalAddress,
    dest: asc.GlobalAddress,
    total_q: int,
    strip_cols: int,
    strip_pitch: int,
    out_cols: int,
    col_off: int,
):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    out.set_global_buffer(dest)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (32768 B = 8192 fp32): 2 ping-pong banks x 4 index heads x 1024 columns (4096 fp32/bank).
    pipe.init_buffer(buf, 32768)
    data = buf.get(asc.float32)
    tiles = strip_cols.ceildiv(1024)
    total_jobs = total_q * tiles
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total_jobs - bid).ceildiv(bnum) if total_jobs > bid else bid * 0
    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        bank = ji % 2
        d = data[bank * 4096:]
        row = job // tiles
        col = (job % tiles) * 1024
        width = (strip_cols - col).min(1024)
        aligned = width.ceildiv(8) * 8
        if ji >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        for h in asc.static_range(4):
            asc.data_copy(d[h * 1024:], inp[(row * 4 + h) * strip_pitch + col:], count=aligned)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        # ReLU is applied in hardware Fixpipe; reduce the four heads by pairing opposite heads.
        asc.add(d, d, d[2048:], count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(d, d, d[1024:], count=aligned)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # Scale by 1 / sqrt(128) = 0.08838834764831845 (index head_dim=128).
        asc.muls(d, d, 0.08838834764831845, count=width)
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy_pad(out[row * out_cols + col_off + col:], d, asc.DataCopyExtParams(1, width * 4, 0, 0, 0))
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def index_scores(query, keys):
    batch, length = query.shape[:2]
    columns = keys.size(1)
    output = torch.empty((batch, length, columns), dtype=torch.float32, device=query.device)
    if batch == 0 or length == 0 or columns == 0:
        return output
    use_bf16 = query.dtype == torch.bfloat16 and keys.dtype == torch.bfloat16
    if not use_bf16:
        query, keys = query.float(), keys.float()
    if keys.stride()[1:] != (128, 1):
        keys = keys.contiguous()
    if query.stride()[1:] != (512, 128, 1):
        query = query.contiguous()
    # q_chunk: 128 queries (512 rows = 4x128 in BF16 A1) or 112 queries (448 rows = 7x64 in FP32 A1).
    q_chunk = 128 if use_bf16 else 112
    # Keep the 4-head FP32 intermediate strip within 28 MiB (1835008 * 4 heads * 4 B = 28 MiB) for L2 residency.
    eff_q = min(length, q_chunk)
    strip_size = max(4096, min(columns, (1835008 // max(1, batch * eff_q)) // 128 * 128))
    max_pitch = (min(columns, strip_size) + 127) // 128 * 128
    buf = torch.empty((batch, eff_q, 4, max_pitch), dtype=torch.float32, device=query.device)
    for q0 in range(0, length, q_chunk):
        q1 = min(q0 + q_chunk, length)
        q_len = q1 - q0
        q_sub = query[:, q0:q1]
        rows = q_len * 4
        out_sub = output[:, q0:q1] if (q0 == 0 and q1 == length) else output.new_empty((batch, q_len, columns))
        m_tile = 16 if rows <= 16 else (64 if rows <= 64 else 128)
        for col_off in range(0, columns, strip_size):
            scols = min(strip_size, columns - col_off)
            spitch = (scols + 127) // 128 * 128
            nb = min(28, batch * ((scols + 127) // 128))
            if use_bf16:
                launch(_bf16_index_gemm, nb, (q_sub, keys, buf), (m_tile, ),
                       dimensions=(batch, rows, scols, spitch, q_sub.stride(0), keys.stride(0), col_off))
            else:
                launch(_fp32_index_gemm, nb, (q_sub, keys, buf), (),
                       dimensions=(batch, rows, scols, spitch, q_sub.stride(0), keys.stride(0), col_off))
            nc = min(56, batch * q_len * ((scols + 1023) // 1024))
            launch(_combine_strip, nc, (buf, out_sub), (), dimensions=(batch * q_len, scols, spitch, columns, col_off))
        if not (q0 == 0 and q1 == length):
            output[:, q0:q1].copy_(out_sub)
    return output
