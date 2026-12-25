# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Flash-Verify: paged GQA sharing 128-token NZ KV pages across up to 16 causal positions.

Each Cube task packs 1..16 consecutive verifier positions of one request (2..64 query rows)
for one KV head, streams 2/4/8-page KV tiles directly from NZ KV pages, overlaps
QK/Softmax/PV/Accumulation across two L2-resident scratch slots and across consecutive
jobs, and writes BF16 directly into the token-major output buffer without per-layer
index_select or transpose.

Serial decode and ordered Split-K follow the same tile-aligned reduction as
grouped verification. Fast Split-K rounds BF16 probabilities relative to each
split's own running maximum.
"""

import ctypes
import os

import asc
import asc.runtime.config as config
import torch

from .cube_decode import fence
from kernels.vector_reduce import reduce_row

# Ascend 910B4 AIC count (40 AIVs at 1:2 mix ratio); max 16 tokens/group (64 rows at 4:1 GQA); 2 scratch slots.
CUBE_CORES = 20
MAX_POSITIONS = 16
PIPE_SLOTS = 2
# Cross-core flag IDs (base + slot * 2; mode_id=2 intra-core AIC<->AIV sync): 0/2 QK, 1/3 prob, 4/6 PV, 5/7 done.
QK_READY_BASE = 0
PROB_READY_BASE = 1
PV_READY_BASE = 4
PV_DONE_BASE = 5
# Attention scale 1 / sqrt(128) (head_dim=128); 8 pages/tile = 1024 KV tokens (128 tokens/page).
SCALE = 0.08838834764831845
DEFAULT_TILE_PAGES = 8
SPLITK_MODE = os.getenv("PYASC_FLASH_DECODE_SPLITK_MODE", "fast")
if SPLITK_MODE not in ("fast", "ordered"):
    raise ValueError("PYASC_FLASH_DECODE_SPLITK_MODE must be fast or ordered")


@asc.jit
def _visible_end(positions, slots, row, scheduled: asc.ConstExpr[bool]):
    end = positions.get_value(row).cast(asc.int32)
    if scheduled:
        end += 1
        if slots.get_value(row) < 0:
            end = row - row
    return end


@asc.jit
def _load_q_to_l0a(q_a1, q_a2, query, row_start, row_count, head, m_fracts, m_aligned, grouped: asc.ConstExpr[bool],
                   gqa_ratio: asc.ConstExpr[int]):
    if grouped:
        # 8 KV heads/token; each row fills C0=16 bf16 in the first NZ stripe (dst_nz_c0_stride=m_aligned).
        for p in asc.range(0, row_count):
            asc.data_copy(
                q_a1[p * gqa_ratio * 16:],
                query[((row_start + p) * 8 + head) * gqa_ratio * 128:],
                asc.Nd2NzParams(1, gqa_ratio, 128, 0, 128, m_aligned, 1, 0),
            )
    else:
        # Single token: load [gqa_ratio, 128] into 16-row padded NZ A1 (dst_nz_c0_stride=16).
        asc.data_copy(
            q_a1,
            query[(row_start * 8 + head) * gqa_ratio * 128:],
            asc.Nd2NzParams(1, gqa_ratio, 128, 0, 128, 16, 1, 0),
        )
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    if grouped:
        # 256 bf16 (16x16) per fractal; repeat_times=8 (128/16 K-fractals) = 2048 bf16/row, src_stride=m_fracts.
        for m_f in asc.range(0, m_fracts):
            asc.load_data(
                q_a2[m_f * 2048:],
                q_a1[m_f * 256:],
                asc.LoadData2DParams(0, 8, m_fracts, 0, 0, False, 0),
            )
    else:
        # Load 1 x 8 fractals ([16, 128]) from A1 to A2 (repeat_times=8, src_stride=1, if_transpose=False).
        asc.load_data(q_a2, q_a1, asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
    asc.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.wait_flag(asc.HardEvent.MTE1_M, 0)


@asc.jit
def _qk_tile(q_a2, kv_b1, kv_b2, co, key, pages, score_dst, owner, head, stride, page_first, page_stop, max_end, q_rows,
             m_aligned, tile_cols):
    # 910B4 TPipe reserves M_MTE1 IDs 0..2. Both QK and PV use 3/4 for L0 reuse.
    for page in asc.range(page_first, page_stop):
        idx = page - page_first
        slot = idx % 2
        physical = pages.get_value(owner * stride + page)
        if idx >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        # NZ KV page (8 kv_heads, 8 C1, 128 tokens, 16 C0): 8 * 128 * 16 = 16384 bf16 (32 KiB) per head.
        addr = (physical * 8 + head) * 16384
        remaining = max_end - page * 128
        if remaining <= 64:
            # Copy only live 16-token-aligned blocks (<= half page): 8 C1 stripes x 128 32B blocks/stripe.
            blocks = (remaining + 15) // 16 * 16
            asc.data_copy(
                kv_b1[slot * 16384:],
                key[addr:],
                asc.DataCopyParams(8, blocks, 128 - blocks, 128 - blocks),
            )
        else:
            asc.data_copy(kv_b1[slot * 16384:], key[addr:], count=16384)
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if idx >= 2:
            # IDs 0..2 are reserved for TPipe on 910B4.
            asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
        # 64 = 8 x 8 fractals of 16x16 (128x128); if_transpose=False yields Q @ K^T.
        asc.load_data(kv_b2[slot * 16384:], kv_b1[slot * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        if page + 2 < page_stop:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        if idx >= 2:
            asc.wait_flag(asc.HardEvent.FIX_M, slot)
        # 8192 = max 64 x 128 fp32 (32 KiB) per CO1 ping-pong slot.
        asc.mmad(
            co[slot * 8192:],
            q_a2,
            kv_b2[slot * 16384:],
            asc.MmadParams(m=m_aligned, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True),
        )
        asc.set_flag(asc.HardEvent.M_FIX, slot)
        asc.wait_flag(asc.HardEvent.M_FIX, slot)
        asc.fixpipe(
            score_dst[idx * 128:],
            co[slot * 8192:],
            asc.FixpipeParamsV220(n_size=128, m_size=q_rows, src_stride=m_aligned, dst_stride=tile_cols),
            asc.FixpipeConfig.cfg_row_major(),
        )
        if page + 2 < page_stop:
            asc.set_flag(asc.HardEvent.FIX_M, slot)
            asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _pv_tile(p_a1, p_a2, kv_b1, kv_b2, co, prob_src, value, pages, partial_dst, owner, head, stride, page_first,
             page_stop, max_end, q_rows, m_fracts, m_aligned, tile_cols, grouped: asc.ConstExpr[bool]):
    for page in asc.range(page_first, page_stop):
        idx = page - page_first
        slot = idx % 2
        physical = pages.get_value(owner * stride + page)
        if idx >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        # 8192 = max 64 x 128 bf16 (16 KiB) per P slot; Nd2NzParams with src_d_value=tile_cols.
        asc.data_copy(
            p_a1[slot * 8192:],
            prob_src[idx * 128:],
            asc.Nd2NzParams(1, q_rows, 128, 0, tile_cols, m_aligned, 1, 0),
        )
        addr = (physical * 8 + head) * 16384
        remaining = max_end - page * 128
        if remaining <= 64:
            blocks = (remaining + 15) // 16 * 16
            asc.data_copy(
                kv_b1[slot * 16384:],
                value[addr:],
                asc.DataCopyParams(8, blocks, 128 - blocks, 128 - blocks),
            )
        else:
            asc.data_copy(kv_b1[slot * 16384:], value[addr:], count=16384)
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if idx >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
        valid = remaining
        if valid > 128:
            valid = page - page + 128
        k_fracts = (valid + 15) // 16
        if grouped:
            # Pack k_fracts live 16x16 K-fractals (256 bf16 each) per M-fractal row (src_stride=m_fracts).
            for m_f in asc.range(0, m_fracts):
                asc.load_data(
                    p_a2[slot * 8192 + m_f * k_fracts * 256:],
                    p_a1[slot * 8192 + m_f * 256:],
                    asc.LoadData2DParams(0, k_fracts, m_fracts, 0, 0, False, 0),
                )
        else:
            asc.load_data(
                p_a2[slot * 8192:],
                p_a1[slot * 8192:],
                asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0),
            )
        # Transpose V [128, 128] across 8 K-fractal rows: 256 bf16/fractal, 2048 bf16 (8 fractals)/stripe.
        for tile in asc.static_range(8):
            asc.load_data(
                kv_b2[slot * 16384 + tile * 2048:],
                kv_b1[slot * 16384 + tile * 256:],
                asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0),
            )
        if page + 2 < page_stop:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        asc.mmad(
            co,
            p_a2[slot * 8192:],
            kv_b2[slot * 16384:],
            asc.MmadParams(m=m_aligned, n=128, k=valid, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(idx == 0)),
        )
        if page + 2 < page_stop:
            asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.fixpipe(
        partial_dst,
        co,
        asc.FixpipeParamsV220(n_size=128, m_size=q_rows, src_stride=m_aligned, dst_stride=128),
        asc.FixpipeConfig.cfg_row_major(),
    )
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _aic_run(q, k, v, table, slots_addr, pos_addr, desc_addr, meta_addr, scores_addr, probs_addr, partial_addr,
             num_rows, stride, tile_pages: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool],
             grouped: asc.ConstExpr[bool], gqa_ratio: asc.ConstExpr[int], draft_window: asc.ConstExpr[int]):
    kv_tile = tile_pages * 128
    max_m = MAX_POSITIONS * gqa_ratio if grouped else gqa_ratio
    core = asc.get_block_idx() // asc.get_task_ratio()
    query, key, value, pages = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    slots, positions, desc, meta = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scores_gm, probs_gm, partial_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(k)
    value.set_global_buffer(v)
    pages.set_global_buffer(table)
    slots.set_global_buffer(slots_addr)
    positions.set_global_buffer(pos_addr)
    desc.set_global_buffer(desc_addr)
    meta.set_global_buffer(meta_addr)
    scores_gm.set_global_buffer(scores_addr + core * PIPE_SLOTS * max_m * kv_tile)
    probs_gm.set_global_buffer(probs_addr + core * PIPE_SLOTS * max_m * kv_tile)
    partial_gm.set_global_buffer(partial_addr + core * PIPE_SLOTS * max_m * 128)

    # L1 (112 KB / 512 KB), L0A (48 KB / 64 KB), L0B (64 KB / 64 KB), L0C (64 KB / 128 KB).
    # Byte offsets, element counts (max M=64, N=K=128):
    #   q_a1: A1 [0..16384 B), 8192 bf16; p_a1: A1 [16384..49152 B), 2 x 8192 bf16
    #   kv_b1: B1 [49152..114688 B), 2 x 16384 bf16 (L1 total 114688 B = 112 KiB)
    #   q_a2/p_a2 mirror q_a1/p_a1 in L0A; kv_b2 mirrors kv_b1 in L0B; co: CO1 [0..65536 B), 2 x 8192 fp32
    q_a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 8192)
    p_a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 16384, 16384)
    kv_b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 49152, 32768)
    q_a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 8192)
    p_a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 16384, 16384)
    kv_b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16384)

    # meta[0] = group count (8 KV heads/group); each desc row is 4 ints: (owner, row_start, row_count, reserved).
    jobs = (meta.get_value(0).cast(asc.int32) if grouped else num_rows) * 8
    pending = asc.array(asc.int32, PIPE_SLOTS, fill_value=0)
    tile_seq = core - core

    for job in asc.range(core, jobs, CUBE_CORES):
        group = job // 8
        head = job % 8
        if grouped:
            owner = desc.get_value(group * 4).cast(asc.int32)
            row_start = desc.get_value(group * 4 + 1).cast(asc.int32)
            row_count = desc.get_value(group * 4 + 2).cast(asc.int32)
        else:
            owner = group if scheduled else slots.get_value(group).cast(asc.int32)
            row_start = group
            row_count = group - group + 1
        if row_count > 0:
            if draft_window:
                # Both row partitions use the unsplit window's last position.
                # Preserve even the final PV MMAD's exact K at page boundaries.
                max_end = _visible_end(positions, slots, num_rows - 1, scheduled)
            elif grouped:
                max_end = group - group
                for p in asc.range(0, row_count):
                    e = _visible_end(positions, slots, row_start + p, scheduled)
                    if e > max_end:
                        max_end = e
            else:
                max_end = _visible_end(positions, slots, row_start, scheduled)
            if max_end > 0:
                q_rows = row_count * gqa_ratio if grouped else gqa_ratio
                m_fracts = (q_rows + 15) // 16 if grouped else 1
                m_aligned = m_fracts * 16 if grouped else 16
                total_pages = (max_end + 127) // 128
                inner_tiles = (total_pages + tile_pages - 1) // tile_pages
                _load_q_to_l0a(q_a1, q_a2, query, row_start, row_count, head, m_fracts, m_aligned, grouped, gqa_ratio)
                job_seq0 = tile_seq
                for inner in asc.range(0, inner_tiles):
                    slot = (job_seq0 + inner) % PIPE_SLOTS
                    p_first = inner * tile_pages
                    p_stop = p_first + tile_pages
                    if p_stop > total_pages:
                        p_stop = total_pages
                    t_cols = (p_stop - p_first) * 128
                    _qk_tile(
                        q_a2,
                        kv_b1,
                        kv_b2,
                        co,
                        key,
                        pages,
                        scores_gm[slot * max_m * kv_tile:],
                        owner,
                        head,
                        stride,
                        p_first,
                        p_stop,
                        max_end,
                        q_rows,
                        m_aligned,
                        t_cols,
                    )
                    asc.cross_core_set_flag(QK_READY_BASE + slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                    if inner >= 1:
                        prev = inner - 1
                        pslot = (job_seq0 + prev) % PIPE_SLOTS
                        pp_first = prev * tile_pages
                        pp_stop = pp_first + tile_pages
                        if pp_stop > total_pages:
                            pp_stop = total_pages
                        pt_cols = (pp_stop - pp_first) * 128
                        if pending[pslot] != 0:
                            asc.cross_core_wait_flag(PV_DONE_BASE + pslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                            pending[pslot] = 0
                        asc.cross_core_wait_flag(PROB_READY_BASE + pslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                        _pv_tile(
                            p_a1,
                            p_a2,
                            kv_b1,
                            kv_b2,
                            co,
                            probs_gm[pslot * max_m * kv_tile:],
                            value,
                            pages,
                            partial_gm[pslot * max_m * 128:],
                            owner,
                            head,
                            stride,
                            pp_first,
                            pp_stop,
                            max_end,
                            q_rows,
                            m_fracts,
                            m_aligned,
                            pt_cols,
                            grouped,
                        )
                        asc.cross_core_set_flag(PV_READY_BASE + pslot * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                        pending[pslot] = 1
                # Flush final PV tile of this job, leaving its PV_DONE to overlap with the next job's QK.
                last = inner_tiles - 1
                lslot = (job_seq0 + last) % PIPE_SLOTS
                lp_first = last * tile_pages
                lp_stop = total_pages
                lt_cols = (lp_stop - lp_first) * 128
                if pending[lslot] != 0:
                    asc.cross_core_wait_flag(PV_DONE_BASE + lslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    pending[lslot] = 0
                asc.cross_core_wait_flag(PROB_READY_BASE + lslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _pv_tile(
                    p_a1,
                    p_a2,
                    kv_b1,
                    kv_b2,
                    co,
                    probs_gm[lslot * max_m * kv_tile:],
                    value,
                    pages,
                    partial_gm[lslot * max_m * 128:],
                    owner,
                    head,
                    stride,
                    lp_first,
                    lp_stop,
                    max_end,
                    q_rows,
                    m_fracts,
                    m_aligned,
                    lt_cols,
                    grouped,
                )
                asc.cross_core_set_flag(PV_READY_BASE + lslot * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                pending[lslot] = 1
                tile_seq = job_seq0 + inner_tiles
    for s in asc.static_range(PIPE_SLOTS):
        if pending[s] != 0:
            asc.cross_core_wait_flag(PV_DONE_BASE + s * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            pending[s] = 0


@asc.jit
def _online_full_chunk(prob_ub, score_ub, sum_st, max_st, alpha_out, reduced, scalars, next_max, factor, rows, cols,
                       is_first, pre_norm, broadcasts: asc.ConstExpr[int], partial_last_64: asc.ConstExpr[bool]):
    """Online softmax for up to 8x1024 or 16x512 elements, 8 rows per BRCB repeat."""
    # Strides in 32B blocks (8 fp32/block): fold maps 64-lane (8-block) stripes; broadcast replicates 1 block/row.
    stride = cols // 8
    fold = asc.BinaryRepeatParams(1, 1, 1, 8, 8, stride)
    broadcast = asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1)
    asc.muls(score_ub, score_ub, SCALE, count=rows * cols)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if cols == 512:
        # 512 / 64 = 8 repeats/row -> 8 x 8 = 64 block maxima/row, then whole_reduce_max collapses 64 -> 1.
        asc.block_reduce_max(reduced, score_ub, rows * 8, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_max(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=8,
            order=asc.ReduceOrder.ORDER_ONLY_VALUE,
        )
    elif cols == 1024:
        # 1024 / 64 = 16 repeats/row -> 128 block maxima/row (16 blocks); fold upper 64 into lower 64, then 64 -> 1.
        asc.block_reduce_max(reduced, score_ub, rows * 16, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.max(reduced, reduced, reduced[64:], 64, rows, asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_max(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=16,
            order=asc.ReduceOrder.ORDER_ONLY_VALUE,
        )
    else:
        asc.adds(reduced, score_ub, 0.0, 64, rows, asc.UnaryRepeatParams(1, 1, 8, stride))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for stripe in asc.range(64, cols, 64):
            asc.max(reduced, reduced, score_ub[stripe:], 64, rows, fold)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_max(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=8,
            order=asc.ReduceOrder.ORDER_ONLY_VALUE,
        )
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # BrcbRepeatParams(dst_blk_stride=1, dst_rep_stride=8): 8 scalars -> 8 x 32B blocks (64 fp32) per repeat.
    asc.brcb(next_max, scalars, broadcasts, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if not is_first:
        asc.max(next_max, max_st, next_max, count=rows * 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(factor, max_st, next_max, count=rows * 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(factor, factor, count=rows * 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(sum_st, sum_st, factor, count=rows * 8)
        asc.adds(alpha_out, factor, 0.0, count=rows * 8)
    asc.adds(max_st, next_max, 0.0, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for stripe in asc.range(0, cols, 64):
        asc.sub(score_ub[stripe:], score_ub[stripe:], next_max, 64, rows, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(score_ub, score_ub, count=rows * cols)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if not pre_norm:
        asc.cast(prob_ub, score_ub, asc.RoundMode.CAST_RINT, count=rows * cols)
    if partial_last_64:
        # Mirror reduce_row for 961..1023 visible columns. Reduce the first
        # fifteen independent 64-lane sums, then add the zero-masked tail (960 = 15 * 64, 128 = 1024 / 8 blocks).
        asc.whole_reduce_sum(reduced, score_ub, 64, rows * 16, 1, 1, 8)
        asc.whole_reduce_sum(scalars[8:], score_ub[960:], 64, rows, 1, 1, 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(scalars, reduced, 15, rows, 1, 1, 2)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(scalars, scalars, scalars[8:], count=rows)
    elif cols == 512:
        asc.block_reduce_sum(reduced, score_ub, rows * 8, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=8,
        )
    elif cols == 1024:
        asc.block_reduce_sum(reduced, score_ub, rows * 16, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(reduced, reduced, reduced[64:], 64, rows, asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=16,
        )
    else:
        asc.adds(reduced, score_ub, 0.0, 64, rows, asc.UnaryRepeatParams(1, 1, 8, stride))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for stripe in asc.range(64, cols, 64):
            asc.add(reduced, reduced, score_ub[stripe:], 64, rows, fold)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(
            scalars,
            reduced,
            mask=64,
            repeat_time=rows,
            dst_rep_stride=1,
            src_blk_stride=1,
            src_rep_stride=8,
        )
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(factor, scalars, broadcasts, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if partial_last_64 and pre_norm:
        # Keep the scalar reciprocal and multiply used on a short first tile.
        fence(asc.HardEvent.V_S)
        for i in asc.range(0, rows):
            inv = 1.0 / scalars.get_value(i)
            asc.muls(score_ub[i * 1024:], score_ub[i * 1024:], inv, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(prob_ub, score_ub, asc.RoundMode.CAST_RINT, count=rows * 1024)
        asc.duplicate(sum_st, 1.0, count=rows * 8)
    elif pre_norm:
        for stripe in asc.range(0, cols, 64):
            asc.div(score_ub[stripe:], score_ub[stripe:], factor, 64, rows, broadcast)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(prob_ub, score_ub, asc.RoundMode.CAST_RINT, count=rows * cols)
        asc.duplicate(sum_st, 1.0, count=rows * 8)
    elif not is_first:
        asc.add(sum_st, sum_st, factor, count=rows * 8)
    else:
        asc.adds(sum_st, factor, 0.0, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _online_boundary_row(prob_row, score_row, sum_row, max_row, alpha_row, reduced, scalars, next_max, factor, rscratch,
                         valid, cols, kv_tile, is_first):
    """Exact per-row online softmax on a causal-boundary tile (0 <= valid <= cols)."""
    if valid <= 0:
        asc.duplicate(prob_row.reinterpret_cast(asc.float16), 0.0, count=cols)
        asc.duplicate(alpha_row, 1.0, count=8)
        if is_first:
            asc.duplicate(sum_row, 1.0, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    elif valid >= cols:
        # Match _online_full_chunk bit-for-bit so row_count=1 and row_count>1 never diverge.
        _online_full_chunk(prob_row, score_row, sum_row, max_row, alpha_row, reduced, scalars, next_max, factor, 1,
                           cols, is_first, is_first and cols < kv_tile, 1, False)
    elif valid % 128 == 0:
        # Exact page-multiple prefix inside a multi-page tile: use the same 64-lane fold
        # as _online_full_chunk so row_count=1 (shorter tile) and row_count>1 stay bit-identical.
        asc.duplicate(prob_row[valid:].reinterpret_cast(asc.float16), 0.0, count=cols - valid)
        _online_full_chunk(prob_row, score_row, sum_row, max_row, alpha_row, reduced, scalars, next_max, factor, 1,
                           valid, is_first, is_first and valid < kv_tile, 1, False)
    else:
        if is_first:
            # Single-tile short context (end < kv_tile): pre-normalize in FP32 before BF16 cast,
            # matching split_decode(splits=1) instruction order with zero sibling dependence.
            reduce_row(scalars, score_row, rscratch, valid, True)
            fence(asc.HardEvent.V_S)
            row_max = scalars.get_value(0) * SCALE
            asc.muls(score_row, score_row, SCALE, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(score_row, score_row, 0.0 - row_max, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(score_row, score_row, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            reduce_row(scalars, score_row, rscratch, valid, False)
            fence(asc.HardEvent.V_S)
            inv = 1.0 / scalars.get_value(0)
            asc.muls(score_row, score_row, inv, count=valid)
            asc.duplicate(prob_row.reinterpret_cast(asc.float16), 0.0, count=cols)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(prob_row, score_row, asc.RoundMode.CAST_RINT, count=valid)
            asc.duplicate(sum_row, 1.0, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            asc.muls(score_row, score_row, SCALE, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            reduce_row(scalars, score_row, rscratch, valid, True)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(next_max, scalars, 1, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.max(next_max, max_row, next_max, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(factor, max_row, next_max, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(factor, factor, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(sum_row, sum_row, factor, count=8)
            asc.adds(alpha_row, factor, 0.0, count=8)
            asc.adds(max_row, next_max, 0.0, count=8)
            fence(asc.HardEvent.V_S)
            row_max = next_max.get_value(0)
            asc.adds(score_row, score_row, 0.0 - row_max, count=valid)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(score_row, score_row, count=valid)
            asc.duplicate(prob_row.reinterpret_cast(asc.float16), 0.0, count=cols)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(prob_row, score_row, asc.RoundMode.CAST_RINT, count=valid)
            reduce_row(scalars, score_row, rscratch, valid, False)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(factor, scalars, 1, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(sum_row, sum_row, factor, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _accum_partial(part_ub, partial_gm, acc_st, alpha_slot, sub_row_start, sub_rows, is_first):
    asc.data_copy(part_ub, partial_gm[sub_row_start * 128:], count=sub_rows * 128)
    fence(asc.HardEvent.MTE2_V)
    if is_first:
        asc.adds(acc_st, part_ub, 0.0, count=sub_rows * 128)
    else:
        # Broadcast one 8-fp32 alpha block/row (src0_rep_stride=1) across 16 blocks (128 fp32) in two 64-lane halves.
        params = asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16)
        for half in asc.static_range(2):
            asc.mul(acc_st[half * 64:], alpha_slot, acc_st[half * 64:], 64, sub_rows, params)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc_st, part_ub, acc_st, count=sub_rows * 128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    fence(asc.HardEvent.V_MTE2)


@asc.jit
def _store_heads(out_gm, prob_ub, row_start, row_count, head, sub, sub_rows, grouped: asc.ConstExpr[bool],
                 gqa_ratio: asc.ConstExpr[int]):
    if not grouped or row_count == 1:
        # gqa_ratio * 64 = (gqa_ratio // 2) Q heads x head_dim=128 bf16 per AIV subcore.
        offset = ((row_start * 8 + head) * gqa_ratio + sub * (gqa_ratio // 2)) * 128
        asc.data_copy(out_gm[offset:], prob_ub, count=gqa_ratio * 64)
    elif row_count % 2 == 0:
        half_pos = row_count // 2
        p_begin = row_start + sub * half_pos
        # 32B blocks (16 bf16/block; 8 blocks/head): write gqa_ratio heads, skip the other 7 of 8 KV heads.
        asc.data_copy(
            out_gm[(p_begin * 8 + head) * gqa_ratio * 128:],
            prob_ub,
            asc.DataCopyParams(half_pos, gqa_ratio * 8, 0, 7 * gqa_ratio * 8),
        )
    else:
        for i in asc.range(0, sub_rows):
            g_row = sub * sub_rows + i
            tok = row_start + g_row // gqa_ratio
            qh = g_row % gqa_ratio
            asc.data_copy(out_gm[((tok * 8 + head) * gqa_ratio + qh) * 128:], prob_ub[i * 128:], count=128)


@asc.jit
def _aiv_run(slots_addr, pos_addr, desc_addr, meta_addr, scores_addr, probs_addr, partial_addr, out_addr, num_rows,
             tile_pages: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool],
             gqa_ratio: asc.ConstExpr[int], draft_window: asc.ConstExpr[int]):
    kv_tile = tile_pages * 128
    max_m = MAX_POSITIONS * gqa_ratio if grouped else gqa_ratio
    # Chunk size keeps score_ub <= 32 KB (8 rows for 1024 cols, 16 for 512, 32 for 256).
    chunk_max = 8 if tile_pages >= 8 else (16 if tile_pages >= 4 else 32)
    core = asc.get_block_idx() // asc.get_task_ratio()
    sub = asc.get_sub_block_idx()
    slots, positions, desc, meta = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scores_gm, probs_gm, partial_gm, out_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                               asc.GlobalTensor())
    slots.set_global_buffer(slots_addr)
    positions.set_global_buffer(pos_addr)
    desc.set_global_buffer(desc_addr)
    meta.set_global_buffer(meta_addr)
    scores_gm.set_global_buffer(scores_addr + core * PIPE_SLOTS * max_m * kv_tile)
    probs_gm.set_global_buffer(probs_addr + core * PIPE_SLOTS * max_m * kv_tile)
    partial_gm.set_global_buffer(partial_addr + core * PIPE_SLOTS * max_m * 128)
    out_gm.set_global_buffer(out_addr)

    # Single UB allocation (~92 KB / 192 KB).
    # Layout in FP32 elements:
    #   [0 .. 8192)      score_ub (32 KB)
    #   [8192 .. 12288)  acc_st (32*128 = 4096 fp32 = 16 KB)
    #   [12288 .. 16384) part_ub (32*128 = 4096 fp32 = 16 KB)
    #   [16384 .. 16640) sum_st (32*8 = 256 fp32 = 1 KB)
    #   [16640 .. 16896) max_st (32*8 = 256 fp32 = 1 KB)
    #   [16896 .. 17408) alpha_st (2*32*8 = 512 fp32 = 2 KB)
    #   [17408 .. 18432) reduced (8*128 = 1024 fp32 = 4 KB)
    #   [18432 .. 18448) scalars (16 fp32)
    #   [18448 .. 18512) next_max (64 fp32)
    #   [18512 .. 18576) factor (64 fp32)
    #   [18576 .. 18832) rscratch (256 fp32 for reduce_row)
    #   [18944 .. 23040) prob_ub / out_ub (8192 bf16 = 16 KB = 4096 fp32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 23040 * 4)
    fp = buf.get(asc.float32)
    score_ub = fp
    acc_st = fp[8192:]
    part_ub = fp[12288:]
    sum_st = fp[16384:]
    max_st = fp[16640:]
    alpha_st = fp[16896:]
    reduced = fp[17408:]
    scalars = fp[18432:]
    next_max = fp[18448:]
    factor = fp[18512:]
    rscratch = fp[18576:]
    # 37888 bf16 = 75776 B = fp32[18944:] (after 112-fp32 alignment pad); total 23040 * 4 = 92160 B.
    prob_ub = buf.get(asc.bfloat16)[37888:]

    # meta[0] = group count (8 KV heads/group); each desc row is 4 ints: (owner, row_start, row_count, reserved).
    jobs = (meta.get_value(0).cast(asc.int32) if grouped else num_rows) * 8
    tile_seq = core - core

    for job in asc.range(core, jobs, CUBE_CORES):
        group = job // 8
        head = job % 8
        if grouped:
            row_start = desc.get_value(group * 4 + 1).cast(asc.int32)
            row_count = desc.get_value(group * 4 + 2).cast(asc.int32)
        else:
            row_start = group
            row_count = group - group + 1
        if row_count > 0:
            q_rows = row_count * gqa_ratio if grouped else gqa_ratio
            sub_rows = q_rows // 2 if grouped else gqa_ratio // 2
            sub_row_start = sub * sub_rows
            if draft_window:
                # Also keep the full-tile vs boundary softmax choice unchanged
                # when the second pass only re-evaluates the changed suffix.
                max_end = _visible_end(positions, slots, num_rows - 1, scheduled)
                min_end = max_end - draft_window + 1
            elif grouped:
                max_end = group - group
                # INT32_MAX (2**31 - 1) sentinel for minimum visible end across the group.
                min_end = group - group + 2147483647
                for p in asc.range(0, row_count):
                    e = _visible_end(positions, slots, row_start + p, scheduled)
                    if e > max_end:
                        max_end = e
                    if e < min_end:
                        min_end = e
            else:
                max_end = _visible_end(positions, slots, row_start, scheduled)
                min_end = max_end
            if max_end <= 0:
                asc.duplicate(prob_ub.reinterpret_cast(asc.float16), 0.0, count=sub_rows * 128)
                fence(asc.HardEvent.V_MTE3)
                _store_heads(out_gm, prob_ub, row_start, row_count, head, sub, sub_rows, grouped, gqa_ratio)
                fence(asc.HardEvent.MTE3_V)
            else:
                total_pages = (max_end + 127) // 128
                inner_tiles = (total_pages + tile_pages - 1) // tile_pages
                job_seq0 = tile_seq
                # -1e30 initial max sentinel; 8 replicated fp32 lanes (one 32B block) per row.
                asc.duplicate(max_st, -1e30, count=sub_rows * 8)
                asc.duplicate(sum_st, 0.0, count=sub_rows * 8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for inner in asc.range(0, inner_tiles):
                    slot = (job_seq0 + inner) % PIPE_SLOTS
                    p_first = inner * tile_pages
                    p_stop = p_first + tile_pages
                    if p_stop > total_pages:
                        p_stop = total_pages
                    kv_start = p_first * 128
                    t_cols = (p_stop - p_first) * 128
                    sc_base = slot * max_m * kv_tile
                    asc.cross_core_wait_flag(QK_READY_BASE + slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    is_full_tile = kv_start + t_cols <= min_end
                    for done in asc.range(0, sub_rows, chunk_max):
                        c_rows = sub_rows - done
                        if c_rows > chunk_max:
                            c_rows = done - done + chunk_max
                        gm_off = sc_base + (sub_row_start + done) * t_cols
                        asc.data_copy(score_ub, scores_gm[gm_off:], count=c_rows * t_cols)
                        fence(asc.HardEvent.MTE2_V)
                        if is_full_tile:
                            for first in asc.range(0, c_rows, 8):
                                n_r = c_rows - first
                                if n_r > 8:
                                    n_r = first - first + 8
                                r_idx = done + first
                                _online_full_chunk(
                                    prob_ub[first * t_cols:],
                                    score_ub[first * t_cols:],
                                    sum_st[r_idx * 8:],
                                    max_st[r_idx * 8:],
                                    alpha_st[(slot * 32 + r_idx) * 8:],
                                    reduced,
                                    scalars,
                                    next_max,
                                    factor,
                                    n_r,
                                    t_cols,
                                    inner == 0,
                                    inner == 0 and t_cols < kv_tile,
                                    1,
                                    False,
                                )
                        else:
                            for loc in asc.range(0, c_rows):
                                r_idx = done + loc
                                g_row = sub_row_start + r_idx
                                e_i = _visible_end(positions, slots, row_start +
                                                   g_row // gqa_ratio, scheduled) if grouped else max_end
                                valid_i = e_i - kv_start
                                _online_boundary_row(
                                    prob_ub[loc * t_cols:],
                                    score_ub[loc * t_cols:],
                                    sum_st[r_idx * 8:],
                                    max_st[r_idx * 8:],
                                    alpha_st[(slot * 32 + r_idx) * 8:],
                                    reduced,
                                    scalars,
                                    next_max,
                                    factor,
                                    rscratch,
                                    valid_i,
                                    t_cols,
                                    kv_tile,
                                    inner == 0,
                                )
                        fence(asc.HardEvent.V_MTE3)
                        asc.data_copy(probs_gm[gm_off:], prob_ub, count=c_rows * t_cols)
                        fence(asc.HardEvent.MTE3_V)
                        fence(asc.HardEvent.V_MTE2)
                    asc.cross_core_set_flag(PROB_READY_BASE + slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                    if inner >= 1:
                        prev = inner - 1
                        pslot = (job_seq0 + prev) % PIPE_SLOTS
                        asc.cross_core_wait_flag(PV_READY_BASE + pslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                        _accum_partial(
                            part_ub,
                            partial_gm[pslot * max_m * 128:],
                            acc_st,
                            alpha_st[pslot * 32 * 8:],
                            sub_row_start,
                            sub_rows,
                            prev == 0,
                        )
                        asc.cross_core_set_flag(PV_DONE_BASE + pslot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                # Flush final partial accumulation.
                last = inner_tiles - 1
                lslot = (job_seq0 + last) % PIPE_SLOTS
                asc.cross_core_wait_flag(PV_READY_BASE + lslot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _accum_partial(
                    part_ub,
                    partial_gm[lslot * max_m * 128:],
                    acc_st,
                    alpha_st[lslot * 32 * 8:],
                    sub_row_start,
                    sub_rows,
                    last == 0,
                )
                asc.cross_core_set_flag(PV_DONE_BASE + lslot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                tile_seq = job_seq0 + inner_tiles
                # Normalize acc_st / sum_st -> BF16 -> direct token-major output write.
                # Broadcast one 8-fp32 sum_st block/row (src1_rep_stride=1) across 16 blocks (128 fp32) in two halves.
                div_params = asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1)
                for half in asc.static_range(2):
                    asc.div(acc_st[half * 64:], acc_st[half * 64:], sum_st, 64, sub_rows, div_params)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(prob_ub, acc_st, asc.RoundMode.CAST_RINT, count=sub_rows * 128)
                fence(asc.HardEvent.V_MTE3)
                _store_heads(out_gm, prob_ub, row_start, row_count, head, sub, sub_rows, grouped, gqa_ratio)
                fence(asc.HardEvent.MTE3_V)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def flash_verify_kernel(
    q: asc.GlobalAddress,
    k: asc.GlobalAddress,
    v: asc.GlobalAddress,
    table: asc.GlobalAddress,
    slots: asc.GlobalAddress,
    positions: asc.GlobalAddress,
    desc: asc.GlobalAddress,
    meta: asc.GlobalAddress,
    scores: asc.GlobalAddress,
    probs: asc.GlobalAddress,
    partial: asc.GlobalAddress,
    output: asc.GlobalAddress,
    num_rows: int,
    stride: int,
    tile_pages: asc.ConstExpr[int],
    scheduled: asc.ConstExpr[bool],
    grouped: asc.ConstExpr[bool],
    gqa_ratio: asc.ConstExpr[int],
    draft_window: asc.ConstExpr[int],
):
    if asc.ascend_is_aic():
        _aic_run(q, k, v, table, slots, positions, desc, meta, scores, probs, partial, num_rows, stride, tile_pages,
                 scheduled, grouped, gqa_ratio, draft_window)
    if asc.ascend_is_aiv():
        _aiv_run(slots, positions, desc, meta, scores, probs, partial, output, num_rows, tile_pages, scheduled, grouped,
                 gqa_ratio, draft_window)


def _det_splitk(query, key, value, table, slots, positions, desc, meta, output, scheduled, scratch):
    from .flash_verify_opt import allocate_det_workspace, flash_verify_opt

    if scratch is None:
        scratch = allocate_det_workspace(len(query), query.device, table.size(1))
    return flash_verify_opt(query, key, value, table, slots, positions, desc, meta, output=output, scratch=scratch,
                            scheduled=scheduled)


def flash_verify(query, key, value, block_tables, slots, positions, group_desc, group_meta, *, output=None,
                 tile_pages=DEFAULT_TILE_PAGES, scheduled=True, scratch=None, gqa_ratio=4, draft_window=0,
                 use_env=True):
    """Share NZ KV pages across 1..16 positions per group.

    Only the private draft may supply draft_window. Its rows are a contiguous
    suffix of one unpadded eight-token window with identity slots.
    """
    # Rocket draft uses an 8-token window (or 5-token suffix after 3 fixed anchor tokens) with gqa_ratio=2 (16 Q).
    if draft_window and (draft_window != 8 or len(query) not in (5, 8) or gqa_ratio != 2 or not scheduled
                         or slots is not positions or len(block_tables) != 1):
        raise ValueError("Expected a single native causal draft window")
    if (query.ndim != 3 or gqa_ratio not in (2, 4) or query.shape[1:] != (8 * gqa_ratio, 128)
            or not query.is_contiguous() or key.shape[1:] != (8, 8, 128, 16) or value.shape != key.shape
            or block_tables.ndim != 2 or block_tables.stride(1) != 1 or group_desc.ndim != 2 or group_desc.size(1) != 4
            or tile_pages not in (2, 4, 8)):
        raise ValueError("Expected token-major Qwen3 queries, 128-token NZ KV pages, and 4-int group descriptors")
    out = torch.empty_like(query) if output is None else output
    if out.shape != query.shape or out.dtype != query.dtype or out.device != query.device or not out.is_contiguous():
        raise ValueError("Expected a contiguous output matching query")
    if gqa_ratio == 4 and (getattr(scratch, "chunk_pages", 0) or
                           (use_env and scratch is None and os.environ.get("PYASC_FLASH_VERIFY") == "det_splitk")):
        return _det_splitk(query, key, value, block_tables, slots, positions, group_desc, group_meta, out, scheduled,
                           scratch)
    kv_tile = tile_pages * 128
    max_m = MAX_POSITIONS * gqa_ratio
    if scratch is None:
        scores = query.new_empty(CUBE_CORES * PIPE_SLOTS * max_m * kv_tile, dtype=torch.float32)
        probs = query.new_empty(scores.shape, dtype=torch.bfloat16)
        partial = query.new_empty(CUBE_CORES * PIPE_SLOTS * max_m * 128, dtype=torch.float32)
    else:
        scores, probs, partial = scratch
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    flash_verify_kernel[CUBE_CORES, stream](
        query,
        key,
        value,
        block_tables,
        slots,
        positions,
        group_desc,
        group_meta,
        scores,
        probs,
        partial,
        out,
        len(query),
        block_tables.stride(0),
        tile_pages,
        scheduled,
        True,
        gqa_ratio,
        draft_window,
    )
    return out


def flash_decode(query, key, value, block_tables, owners_or_slots, ends_or_positions, *, output=None,
                 tile_pages=DEFAULT_TILE_PAGES, scheduled=True, gqa_ratio=4, splits=1, ordered=SPLITK_MODE == "ordered",
                 scratch=None):
    """Paged decode with optional fast or serial-order Split-K.

    The default uses a compact two-slot workspace. A split request falls back
    to it outside the low-batch 4:1, 32..320-page table specialization.
    """
    if (query.ndim != 3 or gqa_ratio not in (2, 4) or query.shape[1:] != (8 * gqa_ratio, 128)
            or not query.is_contiguous() or key.shape[1:] != (8, 8, 128, 16) or value.shape != key.shape
            or block_tables.ndim != 2 or block_tables.stride(1) != 1 or owners_or_slots.shape != query.shape[:1]
            or ends_or_positions.shape != query.shape[:1] or tile_pages not in (2, 4, 8)):
        raise ValueError("Expected token-major Qwen3 queries and 128-token NZ KV pages")
    out = torch.empty_like(query) if output is None else output
    if out.shape != query.shape or out.dtype != query.dtype or out.device != query.device or not out.is_contiguous():
        raise ValueError("Expected a contiguous output matching query")
    if splits not in (1, 2, 4, 5):
        raise ValueError("Flash decode supports 1, 2, 4 or 5 splits")
    # Split-K applies when 8 KV-head jobs/row stay below CUBE_CORES (batch 1..2) and 32..320 pages (4096..40960 tok).
    if (splits > 1 and gqa_ratio == 4 and 0 < len(query) * 8 < CUBE_CORES and 32 <= block_tables.size(1) <= 320):
        from .flash_splitk import run_splitk

        return run_splitk(query, key, value, block_tables, owners_or_slots, ends_or_positions, out, tile_pages, splits,
                          scheduled, ordered=ordered)
    deterministic = getattr(scratch, "chunk_pages", 0)
    if gqa_ratio == 4 and scratch is None and os.environ.get("PYASC_FLASH_VERIFY") == "det_splitk":
        from .flash_verify_opt import det_chunk_pages

        # A bounded q1 graph fits one exact 8-page-tile reduction. Only use
        # static table capacity here: positions change on every replay.
        pages = det_chunk_pages()
        deterministic = len(query) != 1 or tile_pages != 8 or not 0 < block_tables.size(1) <= pages
    if gqa_ratio == 4 and deterministic:
        return _det_splitk(query, key, value, block_tables, owners_or_slots, ends_or_positions, None, None, out,
                           scheduled, scratch)
    kv_tile = tile_pages * 128
    scores = query.new_empty(CUBE_CORES * PIPE_SLOTS * gqa_ratio * kv_tile, dtype=torch.float32)
    probs = query.new_empty(scores.shape, dtype=torch.bfloat16)
    partial = query.new_empty(CUBE_CORES * PIPE_SLOTS * gqa_ratio * 128, dtype=torch.float32)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    flash_verify_kernel[CUBE_CORES, stream](
        query,
        key,
        value,
        block_tables,
        owners_or_slots,
        ends_or_positions,
        owners_or_slots,
        owners_or_slots,
        scores,
        probs,
        partial,
        out,
        len(query),
        block_tables.stride(0),
        tile_pages,
        scheduled,
        False,
        gqa_ratio,
        0,
    )
    return out


def flash_decode_splitk(query, key, value, block_tables, owners_or_slots, ends_or_positions, *, output=None,
                        tile_pages=DEFAULT_TILE_PAGES, scheduled=True, splits=2, ordered=SPLITK_MODE == "ordered"):
    """Select one-pass Split-K or replay serial rounding without reading lengths on the host."""
    return flash_decode(query, key, value, block_tables, owners_or_slots, ends_or_positions, output=output,
                        tile_pages=tile_pages, scheduled=scheduled, splits=splits, ordered=ordered)
