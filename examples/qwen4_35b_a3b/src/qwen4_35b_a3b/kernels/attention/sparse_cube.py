# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compute QSA on the selected keys with explicit L1, L0, MMAD and Fixpipe operations."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from .long_selection import _offsets
from .sparse_softmax import compact_weights
from .selection_merge import merge_groups, merge_groups_with_runs
from .paged_rows import cache_address
from ..runtime.launch import launch


@lru_cache(maxsize=4)
def _zero_slab(device):
    return torch.zeros(16 * 256, dtype=torch.bfloat16, device=device)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _direct_qk(
    q_ptr: asc.GlobalAddress,
    k_ptr: asc.GlobalAddress,
    groups_ptr: asc.GlobalAddress,
    pages_ptr: asc.GlobalAddress,
    dst_ptr: asc.GlobalAddress,
    queries: int,
    start: int,
    q_h_stride: int,
    q_r_stride: int,
    head_pitch: int,
    row_pitch: int,
    page_stride: int,
    page_size: asc.ConstExpr[int],
):
    """Gather selected four-token keys directly into L1 with same-page run coalescing."""
    # Each sub-tile holds 64 K tokens x 256 head_dim = 16384 bf16 elems (32 KiB); 2048 keys = 32 sub-tiles.
    # On-chip Cube buffers:
    #   A1: [16, 256] bf16 = 4096 elems (8 KiB at L1 byte 0) — 8 GQA query heads padded to 16 rows
    #   B1: 2 ping-pong slabs of (2 * 16384) bf16 = 128 KiB starting at L1 byte 8192 (after A1)
    #   A2: [16, 256] bf16 = 4096 elems (8 KiB); B2: 2 banks of [64, 256] bf16 = 32768 elems (64 KiB)
    #   CO1: acc0/acc1 each [16, 64] fp32 = 1024 elems (4 KiB; acc1 at CO1 byte 4096)
    subs_per_slab = 2
    slab_elems = subs_per_slab * 16384
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 2 * slab_elems)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 1024)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 4096, 1024)

    ag, bg, cg, table, grp = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                              asc.GlobalTensor())
    table.set_global_buffer(pages_ptr)

    # 32 sub-tiles of 64 keys cover 2048 selected tokens; 2 KV heads per query -> queries * 2 jobs.
    n_slabs_base = 32 // subs_per_slab
    total_jobs = queries * 2
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    total_slabs = bid * 0
    total_subs = bid * 0
    for j0 in asc.range(bid, total_jobs, bnum):
        has_tail = (((start + j0 // 2 + 1) % 4) > 0).cast(asc.int32)
        total_slabs = total_slabs + n_slabs_base + has_tail
        total_subs = total_subs + 32 + has_tail
    g_slab = bid * 0
    g_sub = bid * 0

    for job in asc.range(bid, total_jobs, bnum):
        row = job // 2
        head = job % 2
        # groups_ptr row stride is 514 int32: 512 selected group IDs + 2 header/pad entries.
        grp.set_global_buffer(groups_ptr + row * 514)
        if job > bid:
            asc.wait_flag(asc.HardEvent.M_MTE1, 6)
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, 2)
        # Load 8 GQA query heads (1 row x 256 bf16 each) into 16-row NZ matrix A1 (dst_c0_stride=16).
        for h in asc.static_range(8):
            ag.set_global_buffer(q_ptr + (head * 8 + h) * q_h_stride + row * q_r_stride)
            asc.data_copy(a1[h * 16:], ag, asc.Nd2NzParams(1, 1, 256, 0, 256, 16, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
        # Load 16 fractal blocks (16x16 each = 16x256) from A1 into A2.
        asc.load_data(a2, a1, asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
        if job + bnum < total_jobs:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, 2)
        asc.set_flag(asc.HardEvent.MTE1_M, 2)
        asc.wait_flag(asc.HardEvent.MTE1_M, 2)

        for slab in asc.range(n_slabs_base):
            bank = g_slab % 2
            bo = bank * slab_elems
            if g_slab >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            for sub in asc.static_range(subs_per_slab):
                ct = slab * subs_per_slab + sub
                sub_bo = bo + sub * 16384
                g_start = bid * 0
                tok_start = grp.get_value(ct * 16) * 4
                run_len = bid * 0 + 1
                for g in asc.range(1, 16):
                    tok = grp.get_value(ct * 16 + g) * 4
                    same_run = (tok == tok_start + run_len * 4)
                    if page_size:
                        same_run = same_run and ((tok // page_size) == (tok_start // page_size))
                    if same_run:
                        run_len = run_len + 1
                    else:
                        base = cache_address(k_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride,
                                             page_size)
                        bg.set_global_buffer(base)
                        asc.data_copy(b1[sub_bo + g_start * 64:], bg,
                                      asc.Nd2NzParams(1, run_len * 4, 256, 0, row_pitch, 64, 1, 0))
                        g_start = g
                        tok_start = tok
                        run_len = bid * 0 + 1
                base = cache_address(k_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride, page_size)
                bg.set_global_buffer(base)
                asc.data_copy(b1[sub_bo + g_start * 64:], bg,
                              asc.Nd2NzParams(1, run_len * 4, 256, 0, row_pitch, 64, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)

            for sub in asc.static_range(subs_per_slab):
                ct = slab * subs_per_slab + sub
                sub_bo = bo + sub * 16384
                s_bank = g_sub % 2
                s_off = s_bank * 16384
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, s_bank + 4)
                asc.load_data(b2[s_off:], b1[sub_bo:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                if sub + 1 == subs_per_slab and g_slab + 2 < total_slabs:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, s_bank)
                asc.wait_flag(asc.HardEvent.MTE1_M, s_bank)
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
                if s_bank == 0:
                    asc.mmad(
                        acc0, a2, b2,
                        asc.MmadParams(m=16, n=64, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                else:
                    asc.mmad(
                        acc1, a2, b2[16384:],
                        asc.MmadParams(m=16, n=64, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                if g_sub + 2 < total_subs:
                    asc.set_flag(asc.HardEvent.M_MTE1, s_bank + 4)
                asc.set_flag(asc.HardEvent.M_FIX, s_bank)
                asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
                cg.set_global_buffer(dst_ptr + (row * 16 + head * 8) * 2064 + ct * 64)
                if s_bank == 0:
                    asc.fixpipe(
                        cg, acc0,
                        asc.FixpipeParamsV220(n_size=64, m_size=8, src_stride=16, dst_stride=2064,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                else:
                    asc.fixpipe(
                        cg, acc1,
                        asc.FixpipeParamsV220(n_size=64, m_size=8, src_stride=16, dst_stride=2064,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                if g_sub + 2 < total_subs:
                    asc.set_flag(asc.HardEvent.FIX_M, s_bank)
                g_sub = g_sub + 1
            g_slab = g_slab + 1

        stop = start + row + 1
        tail = stop % 4
        if tail > 0:
            bank = g_slab % 2
            bo = bank * slab_elems
            if g_slab >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            base = cache_address(k_ptr, table, stop - tail, head, head_pitch, row_pitch, page_stride, page_size)
            bg.set_global_buffer(base)
            asc.data_copy(b1[bo:], bg, asc.Nd2NzParams(1, tail, 256, 0, row_pitch, 16, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            s_bank = g_sub % 2
            s_off = s_bank * 16384
            if g_sub >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            asc.load_data(b2[s_off:], b1[bo:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
            if g_slab + 2 < total_slabs:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, s_bank)
            asc.wait_flag(asc.HardEvent.MTE1_M, s_bank)
            if g_sub >= 2:
                asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
            if s_bank == 0:
                asc.mmad(acc0, a2, b2,
                         asc.MmadParams(m=16, n=16, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            else:
                asc.mmad(acc1, a2, b2[16384:],
                         asc.MmadParams(m=16, n=16, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            if g_sub + 2 < total_subs:
                asc.set_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            asc.set_flag(asc.HardEvent.M_FIX, s_bank)
            asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
            cg.set_global_buffer(dst_ptr + (row * 16 + head * 8) * 2064 + 2048)
            if s_bank == 0:
                asc.fixpipe(
                    cg, acc0,
                    asc.FixpipeParamsV220(n_size=16, m_size=8, src_stride=16, dst_stride=2064,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    cg, acc1,
                    asc.FixpipeParamsV220(n_size=16, m_size=8, src_stride=16, dst_stride=2064,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            if g_sub + 2 < total_subs:
                asc.set_flag(asc.HardEvent.FIX_M, s_bank)
            g_sub = g_sub + 1
            g_slab = g_slab + 1
        if job + bnum < total_jobs:
            asc.set_flag(asc.HardEvent.M_MTE1, 6)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _direct_qk_runs(
    q_ptr: asc.GlobalAddress,
    k_ptr: asc.GlobalAddress,
    qk_runs: asc.GlobalAddress,
    pages_ptr: asc.GlobalAddress,
    dst_ptr: asc.GlobalAddress,
    queries: int,
    start: int,
    q_h_stride: int,
    q_r_stride: int,
    head_pitch: int,
    row_pitch: int,
    page_stride: int,
    page_size: asc.ConstExpr[int],
):
    """Gather selected four-token keys directly into L1 using pre-coalesced 1-int32 run descriptors."""
    # Same Cube buffer layout as _direct_qk (A1=8 KiB, B1=128 KiB, A2=8 KiB, B2=64 KiB, CO1=2x4 KiB).
    subs_per_slab = 2
    slab_elems = subs_per_slab * 16384
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 2 * slab_elems)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 1024)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 4096, 1024)

    ag, bg, cg, table, rg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                             asc.GlobalTensor())
    table.set_global_buffer(pages_ptr)

    n_slabs_base = 32 // subs_per_slab
    total_jobs = queries * 2
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    total_slabs = bid * 0
    total_subs = bid * 0
    for j0 in asc.range(bid, total_jobs, bnum):
        has_tail = (((start + j0 // 2 + 1) % 4) > 0).cast(asc.int32)
        total_slabs = total_slabs + n_slabs_base + has_tail
        total_subs = total_subs + 32 + has_tail
    g_slab = bid * 0
    g_sub = bid * 0

    for job in asc.range(bid, total_jobs, bnum):
        row = job // 2
        head = job % 2
        if job > bid:
            asc.wait_flag(asc.HardEvent.M_MTE1, 6)
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, 2)
        for h in asc.static_range(8):
            ag.set_global_buffer(q_ptr + (head * 8 + h) * q_h_stride + row * q_r_stride)
            asc.data_copy(a1[h * 16:], ag, asc.Nd2NzParams(1, 1, 256, 0, 256, 16, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
        asc.load_data(a2, a1, asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
        if job + bnum < total_jobs:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, 2)
        asc.set_flag(asc.HardEvent.MTE1_M, 2)
        asc.wait_flag(asc.HardEvent.MTE1_M, 2)

        for slab in asc.range(n_slabs_base):
            bank = g_slab % 2
            bo = bank * slab_elems
            if g_slab >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            for sub in asc.static_range(subs_per_slab):
                ct = slab * subs_per_slab + sub
                sub_bo = bo + sub * 16384
                # qk_runs layout: [queries, 32 sub-tiles, 17 int32] (32 * 17 = 544); entry 0 is run count nr,
                # entries 1..nr pack: bits[0:19]=group_id (mod 524288=2^19), bits[19:25]=g_start, bits[25:]=run_len-1.
                rg.set_global_buffer(qk_runs + row * 544 + ct * 17)
                nr = rg.get_value(0)
                for ri in asc.range(nr):
                    v = rg.get_value(1 + ri)
                    tok_start = (v % 524288) * 4
                    rem = v // 524288
                    g_start = rem % 64
                    run_len = (rem // 64) + 1
                    base = cache_address(k_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride, page_size)
                    bg.set_global_buffer(base)
                    # Each 4-token group occupies 4 * 16 = 64 bf16 elems along the N=64 NZ column stride.
                    asc.data_copy(b1[sub_bo + g_start * 64:], bg,
                                  asc.Nd2NzParams(1, run_len * 4, 256, 0, row_pitch, 64, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)

            for sub in asc.static_range(subs_per_slab):
                ct = slab * subs_per_slab + sub
                sub_bo = bo + sub * 16384
                s_bank = g_sub % 2
                s_off = s_bank * 16384
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, s_bank + 4)
                asc.load_data(b2[s_off:], b1[sub_bo:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                if sub + 1 == subs_per_slab and g_slab + 2 < total_slabs:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, s_bank)
                asc.wait_flag(asc.HardEvent.MTE1_M, s_bank)
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
                if s_bank == 0:
                    asc.mmad(
                        acc0, a2, b2,
                        asc.MmadParams(m=16, n=64, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                else:
                    asc.mmad(
                        acc1, a2, b2[16384:],
                        asc.MmadParams(m=16, n=64, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                if g_sub + 2 < total_subs:
                    asc.set_flag(asc.HardEvent.M_MTE1, s_bank + 4)
                asc.set_flag(asc.HardEvent.M_FIX, s_bank)
                asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
                cg.set_global_buffer(dst_ptr + (row * 16 + head * 8) * 2064 + ct * 64)
                if s_bank == 0:
                    asc.fixpipe(
                        cg, acc0,
                        asc.FixpipeParamsV220(n_size=64, m_size=8, src_stride=16, dst_stride=2064,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                else:
                    asc.fixpipe(
                        cg, acc1,
                        asc.FixpipeParamsV220(n_size=64, m_size=8, src_stride=16, dst_stride=2064,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                if g_sub + 2 < total_subs:
                    asc.set_flag(asc.HardEvent.FIX_M, s_bank)
                g_sub = g_sub + 1
            g_slab = g_slab + 1

        stop = start + row + 1
        tail = stop % 4
        if tail > 0:
            bank = g_slab % 2
            bo = bank * slab_elems
            if g_slab >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            base = cache_address(k_ptr, table, stop - tail, head, head_pitch, row_pitch, page_stride, page_size)
            bg.set_global_buffer(base)
            asc.data_copy(b1[bo:], bg, asc.Nd2NzParams(1, tail, 256, 0, row_pitch, 16, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            s_bank = g_sub % 2
            s_off = s_bank * 16384
            if g_sub >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            asc.load_data(b2[s_off:], b1[bo:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
            if g_slab + 2 < total_slabs:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, s_bank)
            asc.wait_flag(asc.HardEvent.MTE1_M, s_bank)
            if g_sub >= 2:
                asc.wait_flag(asc.HardEvent.FIX_M, s_bank)
            if s_bank == 0:
                asc.mmad(acc0, a2, b2,
                         asc.MmadParams(m=16, n=16, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            else:
                asc.mmad(acc1, a2, b2[16384:],
                         asc.MmadParams(m=16, n=16, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            if g_sub + 2 < total_subs:
                asc.set_flag(asc.HardEvent.M_MTE1, s_bank + 4)
            asc.set_flag(asc.HardEvent.M_FIX, s_bank)
            asc.wait_flag(asc.HardEvent.M_FIX, s_bank)
            cg.set_global_buffer(dst_ptr + (row * 16 + head * 8) * 2064 + 2048)
            if s_bank == 0:
                asc.fixpipe(
                    cg, acc0,
                    asc.FixpipeParamsV220(n_size=16, m_size=8, src_stride=16, dst_stride=2064,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    cg, acc1,
                    asc.FixpipeParamsV220(n_size=16, m_size=8, src_stride=16, dst_stride=2064,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            if g_sub + 2 < total_subs:
                asc.set_flag(asc.HardEvent.FIX_M, s_bank)
            g_sub = g_sub + 1
            g_slab = g_slab + 1
        if job + bnum < total_jobs:
            asc.set_flag(asc.HardEvent.M_MTE1, 6)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _compact_pv(w_ptr: asc.GlobalAddress, v_ptr: asc.GlobalAddress, sel_ptr: asc.GlobalAddress,
                pages_ptr: asc.GlobalAddress, dst_ptr: asc.GlobalAddress, zeros_ptr: asc.GlobalAddress, queries: int,
                start: int, head_pitch: int, row_pitch: int, page_stride: int, page_size: asc.ConstExpr[int],
                n_tile: asc.ConstExpr[int], use_runs: asc.ConstExpr[bool]):
    """Compact 2048+tail PV directly from paged V cache (pre-coalesced 1-int32 runs or group list)."""
    # 2048 selected tokens = 8 K-slabs x 256 tokens (64 four-token groups/slab), computed in 4 x 64-token L0 steps.
    # Output head_dim=256 is split into n_halves tiles of width n_tile (128 or 256).
    k_slab, k_step = 256, 64
    groups_per_slab = 64
    n_slabs_base = 8
    slots_per_slab = 4
    n_halves = 256 // n_tile

    # Cube buffer layout (bf16 = 2 B, fp32 = 4 B):
    #   A1: 2 banks x [16, k_slab=256] bf16 (2 * a_slab * 2 B = 4 * a_slab B = 16 KiB at L1 byte 0)
    #   B1: 2 banks x [k_slab=256, n_tile] bf16 starting at L1 byte 4 * a_slab
    #   A2/B2: 2 banks x k_step=64 slices; CO1: acc0/acc1 each [16, n_tile] fp32 (64 * n_tile B each)
    a_slab = 16 * k_slab
    b_slab = n_tile * k_slab
    a_step = 16 * k_step
    b_step = n_tile * k_step

    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_step)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * n_tile)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 64 * n_tile, 16 * n_tile)

    total_jobs = queries * 2 * n_halves
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total_jobs - bid).ceildiv(bnum) if total_jobs > bid else bid * 0

    total_parts = bid * 0
    total_subs = bid * 0
    for j0 in asc.range(n_jobs):
        job0 = bid + j0 * bnum
        r0 = job0 // (2 * n_halves)
        has_tail = (((start + r0 + 1) % 4) > 0).cast(asc.int32)
        total_parts = total_parts + n_slabs_base + has_tail
        total_subs = total_subs + 32 + has_tail

    ag, bg, cg, table, sel, zg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                  asc.GlobalTensor(), asc.GlobalTensor())
    table.set_global_buffer(pages_ptr)
    zg.set_global_buffer(zeros_ptr)

    g_part = bid * 0
    g_sub = bid * 0

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        acc_b = ji % 2
        row = job // (2 * n_halves)
        head = (job // n_halves) % 2
        col = (job % n_halves) * n_tile

        # Weights layout: [queries, 16 Q heads, 2064] (2048 selected + 16-aligned tail); output: [queries, 16, 256].
        ag.set_global_buffer(w_ptr + (row * 16 + head * 8) * 2064)
        cg.set_global_buffer(dst_ptr + (row * 16 + head * 8) * 256 + col)
        if not use_runs:
            sel.set_global_buffer(sel_ptr + row * 514)

        for slab in asc.range(n_slabs_base):
            bank = g_part % 2
            ao = bank * a_slab
            bo = bank * b_slab
            if g_part >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            # Load [8 GQA heads, k_slab=256] weights (src stride 2064) into 16-row NZ A1 (dst_c0_stride=16).
            asc.data_copy(a1[ao:], ag[slab * k_slab:], asc.Nd2NzParams(1, 8, k_slab, 0, 2064, 16, 1, 0))
            if use_runs:
                # pv_runs layout: [queries, 8 slabs, 65 int32] (8 * 65 = 520); entry 0 is nr, entries 1..nr are
                # bit-packed runs identical to _direct_qk_runs (group_id mod 524288=2^19, g_start, run_len-1).
                sel.set_global_buffer(sel_ptr + row * 520 + slab * 65)
                nr = sel.get_value(0)
                for ri in asc.range(nr):
                    v = sel.get_value(1 + ri)
                    tok_start = (v % 524288) * 4
                    rem = v // 524288
                    g_start = rem % 64
                    run_len = (rem // 64) + 1
                    base = cache_address(v_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride, page_size)
                    bg.set_global_buffer(base + col)
                    asc.data_copy(b1[bo + g_start * 64:], bg,
                                  asc.Nd2NzParams(1, run_len * 4, n_tile, 0, row_pitch, k_slab, 1, 0))
            else:
                g_base = slab * groups_per_slab
                g_start = bid * 0
                tok_start = sel.get_value(g_base) * 4
                run_len = bid * 0 + 1
                for g in asc.range(1, groups_per_slab):
                    tok = sel.get_value(g_base + g) * 4
                    same_run = tok == tok_start + run_len * 4
                    if page_size:
                        same_run = same_run and ((tok // page_size) == (tok_start // page_size))
                    if same_run:
                        run_len = run_len + 1
                    else:
                        base = cache_address(v_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride,
                                             page_size)
                        bg.set_global_buffer(base + col)
                        asc.data_copy(b1[bo + g_start * 64:], bg,
                                      asc.Nd2NzParams(1, run_len * 4, n_tile, 0, row_pitch, k_slab, 1, 0))
                        g_start = g
                        tok_start = tok
                        run_len = bid * 0 + 1
                base = cache_address(v_ptr, table, tok_start, head, head_pitch, row_pitch, page_stride, page_size)
                bg.set_global_buffer(base + col)
                asc.data_copy(b1[bo + g_start * 64:], bg,
                              asc.Nd2NzParams(1, run_len * 4, n_tile, 0, row_pitch, k_slab, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)

            for slot in asc.static_range(slots_per_slab):
                isub = slab * slots_per_slab + slot
                s_idx = g_sub % 2
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, s_idx + 4)
                asc.load_data(a2[s_idx * a_step:], a1[ao + slot * a_step:],
                              asc.LoadData2DParams(0, k_step // 16, 1, 0, 0, False, 0))
                for st in asc.static_range(4):
                    asc.load_data(b2[s_idx * b_step + st * n_tile * 16:], b1[bo + (slot * 4 + st) * 256:],
                                  asc.LoadData2DParams(0, n_tile // 16, k_slab // 16, 0, 0, True, 0))
                if slot + 1 == slots_per_slab and g_part + 2 < total_parts:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, s_idx)
                asc.wait_flag(asc.HardEvent.MTE1_M, s_idx)
                if isub == 0 and ji >= 2:
                    asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[s_idx * a_step:], b2[s_idx * b_step:],
                        asc.MmadParams(m=16, n=n_tile, k=k_step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(isub == 0)))
                else:
                    asc.mmad(
                        acc1, a2[s_idx * a_step:], b2[s_idx * b_step:],
                        asc.MmadParams(m=16, n=n_tile, k=k_step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(isub == 0)))
                if g_sub + 2 < total_subs:
                    asc.set_flag(asc.HardEvent.M_MTE1, s_idx + 4)
                g_sub = g_sub + 1
            g_part = g_part + 1

        # Causal tail (1..3 tokens after the 2048 selected keys) sits in the 16-aligned weight slot ag[2048:2064].
        stop = start + row + 1
        tail = stop % 4
        if tail > 0:
            bank = g_part % 2
            ao = bank * a_slab
            bo = bank * b_slab
            if g_part >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            # Load [8 GQA heads, 16 tail weights] from ag[2048:] (row stride 2064) into 16-row NZ A1;
            # zero-fill the 16 x n_tile B1 slot first, then overwrite the first `tail` rows with paged V.
            asc.data_copy(a1[ao:], ag[2048:], asc.Nd2NzParams(1, 8, 16, 0, 2064, 16, 1, 0))
            asc.data_copy(b1[bo:], zg, count=16 * n_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_MTE2)
            base = cache_address(v_ptr, table, stop - tail, head, head_pitch, row_pitch, page_stride, page_size)
            bg.set_global_buffer(base + col)
            asc.data_copy(b1[bo:], bg, asc.Nd2NzParams(1, tail, n_tile, 0, row_pitch, 16, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            s_idx = g_sub % 2
            if g_sub >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, s_idx + 4)
            asc.load_data(a2[s_idx * a_step:], a1[ao:], asc.LoadData2DParams(0, 1, 1, 0, 0, False, 0))
            asc.load_data(b2[s_idx * b_step:], b1[bo:], asc.LoadData2DParams(0, n_tile // 16, 1, 0, 0, True, 0))
            if g_part + 2 < total_parts:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, s_idx)
            asc.wait_flag(asc.HardEvent.MTE1_M, s_idx)
            if acc_b == 0:
                asc.mmad(
                    acc0, a2[s_idx * a_step:], b2[s_idx * b_step:],
                    asc.MmadParams(m=16, n=n_tile, k=16, unit_flag=0, cmatrix_source=False, cmatrix_init_val=False))
            else:
                asc.mmad(
                    acc1, a2[s_idx * a_step:], b2[s_idx * b_step:],
                    asc.MmadParams(m=16, n=n_tile, k=16, unit_flag=0, cmatrix_source=False, cmatrix_init_val=False))
            if g_sub + 2 < total_subs:
                asc.set_flag(asc.HardEvent.M_MTE1, s_idx + 4)
            g_sub = g_sub + 1
            g_part = g_part + 1

        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                cg, acc0,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=8, src_stride=16, dst_stride=256,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                cg, acc1,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=8, src_stride=16, dst_stride=256,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def supports_compact_qsa(q, k, v, start, scale, pages=None):
    if (start < 16384 or scale != 1 / 16 or q.ndim != 4 or k.ndim != 4 or q.shape[:2] != (1, 16) or q.size(2) == 0
            or q.size(-1) != 256 or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or k.shape != v.shape or k.stride() != v.stride() or k.stride(-1) != 1 or q.stride(-1) != 1):
        return False
    key_end = start + q.size(2)
    if pages is None:
        if k.shape[:2] != (1, 2) or k.size(-1) != 256 or key_end > k.size(2):
            return False
        row_pitch = k.stride(2)
        if (k.size(2) - 1) * row_pitch + k.stride(1) + 255 >= 1 << 31:
            return False
    else:
        if (k.shape[2:] != (2, 256) or k.size(1) % 16 or pages.ndim != 1 or pages.stride(0) != 1
                or pages.dtype not in (torch.int32, torch.int64) or key_end > pages.numel() * k.size(1)):
            return False
        if k.stride(0) >= 1 << 31 or (k.size(0) - 1) * (k.stride(0) // 16) >= 1 << 31:
            return False
        row_pitch = k.stride(1)
    return 256 <= row_pitch <= 65535 and row_pitch % 16 == 0


def compact_qsa(q, k, v, scores, start, pages=None, *, selected=None):
    rows = q.size(2)
    result = q.new_empty((1, rows, 16, 256))
    offsets = _offsets(q.device)
    zeros = _zero_slab(v.device)
    if pages is None:
        geometry = (v.stride(1), v.stride(2), 0)
        page_size = 0
    else:
        geometry = (v.stride(2), v.stride(1), v.stride(0))
        page_size = v.size(1)
    step = 112
    for first in range(0, rows, step):
        end = min(first + step, rows)
        count = end - first
        tiles = ((start + end) // 4 + 511) // 512
        qk_runs = pv_runs = None
        if selected is None:
            qk_runs, pv_runs = merge_groups_with_runs(scores[:, first:end], offsets, start + first, tiles, page_size)
        q_slice = q[:, :, first:end]
        products = q.new_empty((count, 16, 1, 2064))
        n_tile = 256 if count >= 8 else 128
        pv_jobs = count * (512 // n_tile)
        if qk_runs is None:
            # Short batches and reused MTP selections supply group IDs directly.
            groups = (merge_groups(scores[:, first:end], offsets, start +
                                   first, tiles) if selected is None else selected[:, first:end])
            qk_input = pv_input = groups
            qk_kernel = _direct_qk
        else:
            qk_input, pv_input = qk_runs, pv_runs
            qk_kernel = _direct_qk_runs
        table = pages if pages is not None else qk_input
        launch(qk_kernel, min(28, count * 2), (q_slice, k, qk_input, table, products), (page_size, ),
               dimensions=(count, start + first, q_slice.stride(1), q_slice.stride(2), *geometry))
        weights = compact_weights(products, start + first)
        launch(_compact_pv, min(28, pv_jobs), (weights, v, pv_input, table, result[:, first:end], zeros),
               (page_size, n_tile, qk_runs is not None), dimensions=(count, start + first, *geometry))
    return result
