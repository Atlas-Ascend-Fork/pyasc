# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Grouped NZ-page verify for 910B4. All tensor storage is supplied before graph capture.

Each AIC and its two AIVs independently decode the same live descriptor stream.
The Cube issues QK(i), PV(i-1), with two reusable page banks and disjoint QK/PV
accumulators. The vectors consume up to 16 rows at a time. Split jobs export the
unnormalized online state, including for empty page intervals. In det_splitk
only the workspace stride depends on table capacity. Jobs cover fixed logical
page intervals and the reducer visits only the causal prefix of each row.
"""

import ctypes
from dataclasses import dataclass
import os

import asc
import asc.runtime.config as config
import torch

from .cube_decode import fence
from .flash_verify import (
    CUBE_CORES,
    MAX_POSITIONS,
    PROB_READY_BASE,
    PV_DONE_BASE,
    PV_READY_BASE,
    QK_READY_BASE,
    _accum_partial,
    _load_q_to_l0a,
    _online_boundary_row,
    _online_full_chunk,
    _visible_end,
)

MAX_M = MAX_POSITIONS * 4  # This verifier specializes the 8B target's 4:1 GQA.
BANK = 8192  # 16 x 512 fast path or 8 x 1024 for baseline rounding
STATE = 8 + 8 + 128  # FP32, m and l replicated in one vector block apiece
MAX_TAIL_HEADS = 16  # (8 * live_groups) % 20
# 32 pages = 4096 tokens/chunk (128 tokens/page); valid: 8/16/32 pages (1024/2048/4096 tokens).
CHUNK_PAGES = 32
VALID_CHUNK_PAGES = (8, 16, 32)


@asc.jit
def _live_heads(meta, rows):
    groups = meta.get_value(0).cast(asc.int32)
    # pack_verify_groups appends one descriptor per <=16 padding tokens.
    pad = (rows - meta.get_value(1).cast(asc.int32) + 15) // 16
    return (groups - pad) * 8


@asc.jit
def _group_info(info, group, desc, positions, slots, scheduled: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool]):
    if grouped:
        start = desc.get_value(group * 4 + 1).cast(asc.int32)
        count = desc.get_value(group * 4 + 2).cast(asc.int32)
    else:
        # Implicit singleton descriptors for both flash_decode metadata formats.
        start = group
        count = group - group + 1
    high = group - group
    # INT32_MAX (2**31 - 1) sentinel for minimum visible end across the group.
    low = high + 2147483647
    for i in asc.range(0, count):
        end = _visible_end(positions, slots, start + i, scheduled)
        if end > high:
            high = end
        if end < low:
            low = end
    info[3] = start
    info[4] = count
    info[5] = low
    info[6] = high


@asc.jit
def _chunk_count(high, chunk_pages: asc.ConstExpr[int]):
    parts = (high + chunk_pages * 128 - 1) // (chunk_pages * 128)
    if parts == 0:
        # One zero-output job per head for a padding group.
        parts = high - high + 1
    return parts


@asc.jit
def _job_range(info, group, offset, jobs, desc, positions, slots, scheduled: asc.ConstExpr[bool],
               grouped: asc.ConstExpr[bool], chunk_pages: asc.ConstExpr[int]):
    # Compact the live (group, chunk, head) stream independently on each
    # AIC/AIV. Carry the core rotation across groups, including short ones.
    limit = jobs
    next_offset = offset
    if chunk_pages > 0:
        _group_info(info, group, desc, positions, slots, scheduled, grouped)
        parts = _chunk_count(info[6], chunk_pages)
        info[2] = parts
        limit = parts * 8
        next_offset = (offset + CUBE_CORES - limit % CUBE_CORES) % CUBE_CORES
    return limit, next_offset


@asc.jit
def _chunk_job(info, group, job, chunk_pages: asc.ConstExpr[int]):
    part = job // 8
    stop = (info[6] + 127) // 128
    if stop > (part + 1) * chunk_pages:
        stop = (part + 1) * chunk_pages
    info[0] = group * 8 + job % 8
    info[1] = part
    info[7] = part * chunk_pages
    info[8] = stop


@asc.jit
def _job(info, job, direct, live, desc, positions, slots, splits: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool],
         grouped: asc.ConstExpr[bool] = True):
    block = job
    part = job - job
    parts = part + 1
    if splits > 1:
        if job >= direct:
            offset = job - direct
            if offset < (live - direct) * splits:
                block = direct + offset // splits
                # Rotate the long intervals between waves (8 pages / 5 is 1,2,1,2,2).
                part = (offset % splits + offset // CUBE_CORES) % splits
                parts = job - job + splits
            else:
                block = job - (live - direct) * (splits - 1)
    _group_info(info, block // 8, desc, positions, slots, scheduled, grouped)
    pages = (info[6] + 127) // 128
    info[0] = block
    info[1] = part
    info[2] = parts
    info[7] = pages * part // parts
    info[8] = pages * (part + 1) // parts


@asc.jit
def _state_offset(block, direct, start, count, part, sub_start, splits: asc.ConstExpr[int],
                  tail_only: asc.ConstExpr[bool]):
    # Consecutive groups occupy disjoint intervals even when q_len changes on replay.
    base = (start * 8 + block % 8 * count) * 4
    if tail_only:
        base = (block - direct) * MAX_M
    return (base * splits + part * count * 4 + sub_start) * STATE


@asc.jit
def _fetch_page(b1, cache, pages, page_base, page, head, valid, bank):
    # NZ KV page (8 kv_heads, 8 C1, 128 tokens, 16 C0): 8 * 128 * 16 = 16384 bf16 (32 KiB) per head.
    addr = (pages.get_value(page_base + page) * 8 + head) * 16384
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
    if valid <= 64:
        # Copy only live 16-token-aligned blocks (<= half page): 8 C1 stripes x 128 32B blocks/stripe.
        blocks = (valid + 15) // 16 * 16
        asc.data_copy(b1[bank * 16384:], cache[addr:], asc.DataCopyParams(8, blocks, 128 - blocks, 128 - blocks))
    else:
        asc.data_copy(b1[bank * 16384:], cache[addr:], count=16384)


@asc.jit
def _tile(q2, p1, p2, b1, b2, co, cache, pages, stage, partial, page_base, first, stop, high, rows, aligned, head, slot,
          pv: asc.ConstExpr[bool]):
    width = (stop - first) * 128
    # CO1 banks 0/1 alternate per QK page, 2/3 per accumulated PV tile.
    if pv:
        asc.wait_flag(asc.HardEvent.FIX_M, 2 + slot)
    for page in asc.range(first, stop):
        i = page - first
        bank = i % 2
        valid = high - page * 128
        if valid > 128:
            valid = page - page + 128
        if pv:
            if i >= 2:
                _fetch_page(b1, cache, pages, page_base, page, head, valid, bank)
            # 8192 = max 64 x 128 bf16 (16 KiB) per P bank; Nd2NzParams with src_d_value=width.
            asc.data_copy(p1[bank * 8192:], stage[i * 128:], asc.Nd2NzParams(1, rows, 128, 0, width, aligned, 1, 0))
        else:
            _fetch_page(b1, cache, pages, page_base, page, head, valid, bank)
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        # 910B4 TPipe reserves M_MTE1 IDs 0..2; use 3 and 4 for the two L0 banks.
        asc.wait_flag(asc.HardEvent.M_MTE1, 3 + bank)
        if pv:
            kf = (valid + 15) // 16
            # 256 bf16 (16x16) per fractal; src_stride = aligned // 16 M-fractals.
            for mf in asc.range(0, aligned // 16):
                asc.load_data(p2[bank * 8192 + mf * kf * 256:], p1[bank * 8192 + mf * 256:],
                              asc.LoadData2DParams(0, kf, aligned // 16, 0, 0, False, 0))
            # Transpose V [128, 128] across 8 K-fractal rows: 256 bf16/fractal, 2048 bf16 (8 fractals)/stripe.
            for stripe in asc.static_range(8):
                asc.load_data(b2[bank * 16384 + stripe * 2048:], b1[bank * 16384 + stripe * 256:],
                              asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0))
        else:
            # 64 = 8 x 8 fractals of 16x16 (128x128); if_transpose=False yields Q @ K^T.
            asc.load_data(b2[bank * 16384:], b1[bank * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        if pv:
            asc.mmad(
                co[(2 + slot) * 8192:], p2[bank * 8192:], b2[bank * 16384:],
                asc.MmadParams(m=aligned, n=128, k=valid, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)))
        else:
            asc.wait_flag(asc.HardEvent.FIX_M, bank)
            asc.mmad(co[bank * 8192:], q2, b2[bank * 16384:],
                     asc.MmadParams(m=aligned, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        # L0B (and P in L0A) are free as soon as M has read them, before FIX.
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + bank)
        if not pv:
            asc.set_flag(asc.HardEvent.M_FIX, bank)
            asc.wait_flag(asc.HardEvent.M_FIX, bank)
            asc.fixpipe(stage[i * 128:], co[bank * 8192:],
                        asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=aligned, dst_stride=width),
                        asc.FixpipeConfig.cfg_row_major())
            asc.set_flag(asc.HardEvent.FIX_M, bank)
    if pv:
        asc.set_flag(asc.HardEvent.M_FIX, 2 + slot)
        asc.wait_flag(asc.HardEvent.M_FIX, 2 + slot)
        asc.fixpipe(partial, co[(2 + slot) * 8192:],
                    asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=aligned, dst_stride=128),
                    asc.FixpipeConfig.cfg_row_major())
        asc.set_flag(asc.HardEvent.FIX_M, 2 + slot)


@asc.jit
def _cube(q, k, v, table, slots, positions, desc, scores, probs, partial, core, direct, live, jobs, stride,
          splits: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool], tile_pages: asc.ConstExpr[int],
          chunk_pages: asc.ConstExpr[int] = 0, grouped: asc.ConstExpr[bool] = True):
    query, key, value, pages = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(k)
    value.set_global_buffer(v)
    pages.set_global_buffer(table)
    # L1 112 KiB, L0A 48 KiB, L0B 64 KiB, L0C 128 KiB. Offsets are bytes, counts are elements:
    #   q1: A1 [0..16384), 8192 bf16 (64x128); p1: A1 [16384..49152), 2 x 8192 bf16
    #   b1: B1 [49152..114688), 2 x 16384 bf16 (128x128); q2/p2 mirror q1/p1 in L0A; b2 mirrors b1 in L0B
    #   co: CO1 [0..131072), 32768 fp32 = 4 x 8192 fp32 (banks 0/1 QK, banks 2/3 PV)
    q1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 8192)
    p1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 16384, 16384)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 49152, 32768)
    q2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 8192)
    p2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 16384, 16384)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)

    # Carry bank ownership through QK/PV and job boundaries. Drain once per core.
    asc.set_flag(asc.HardEvent.M_MTE2, 0)
    for bank in asc.static_range(2):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + bank)
        asc.set_flag(asc.HardEvent.FIX_M, bank)
        asc.set_flag(asc.HardEvent.FIX_M, 2 + bank)
    seq = core - core
    # info[0..8]: block, part, parts, start, count, low, high, first_page, stop_page.
    info = asc.array(asc.int32, 9)
    offset = core
    schedule_pages = chunk_pages if splits > 1 else 0
    groups = jobs // 8 if schedule_pages > 0 else core - core + 1
    for group in asc.range(0, groups):
        limit, next_offset = _job_range(info, group, offset, jobs, desc, positions, slots, scheduled, grouped,
                                        schedule_pages)
        for job in asc.range(offset, limit, CUBE_CORES):
            if schedule_pages > 0:
                _chunk_job(info, group, job, chunk_pages)
            else:
                _job(info, job, direct, live, desc, positions, slots, splits, scheduled, grouped)
            block, start, count = info[0], info[3], info[4]
            high, first, stop = info[6], info[7], info[8]
            if first < stop:
                head = block % 8
                owner = block // 8
                if grouped:
                    owner = desc.get_value(owner * 4).cast(asc.int32)
                elif not scheduled:
                    owner = slots.get_value(owner).cast(asc.int32)
                page_base = owner * stride
                rows = count * 4
                aligned = (rows + 15) // 16 * 16
                asc.wait_flag(asc.HardEvent.M_MTE2, 0)
                _load_q_to_l0a(q1, q2, query, start, count, head, aligned // 16, aligned, True, 4)
                tiles = (stop - first + tile_pages - 1) // tile_pages
                for t in asc.range(0, tiles + 1):
                    if t < tiles:
                        slot = (seq + t) % 2
                        left = first + t * tile_pages
                        right = left + tile_pages
                        if right > stop:
                            right = stop
                        _tile(q2, p1, p2, b1, b2, co, key, pages, scores[slot * MAX_M * tile_pages * 128:], partial,
                              page_base, left, right, high, rows, aligned, head, slot, False)
                        asc.cross_core_set_flag(QK_READY_BASE + 2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                        if t + 1 == tiles:
                            asc.set_flag(asc.HardEvent.M_MTE2, 0)
                    if t > 0:
                        prev = seq + t - 1
                        pslot = prev % 2
                        begin = first + (t - 1) * tile_pages
                        end = begin + tile_pages
                        if end > stop:
                            end = stop
                        # V does not depend on softmax. Fill both L1 banks before
                        # the scalar waits. The subsequent P copy shares MTE2 and
                        # its MTE2_MTE1 event covers both transfers.
                        _fetch_page(b1, value, pages, page_base, begin, head, high - begin * 128, 0)
                        if begin + 1 < end:
                            _fetch_page(b1, value, pages, page_base, begin + 1, head, high - (begin + 1) * 128, 1)
                        if prev >= 2:
                            asc.cross_core_wait_flag(PV_DONE_BASE + 2 * pslot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                        asc.cross_core_wait_flag(PROB_READY_BASE + 2 * pslot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                        _tile(q2, p1, p2, b1, b2, co, value, pages, probs[pslot * MAX_M * tile_pages * 128:],
                              partial[pslot * MAX_M * 128:], page_base, begin, end, high, rows, aligned, head, pslot,
                              True)
                        asc.cross_core_set_flag(PV_READY_BASE + 2 * pslot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                seq += tiles
        offset = next_offset
    asc.wait_flag(asc.HardEvent.M_MTE2, 0)
    for bank in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3 + bank)
        asc.wait_flag(asc.HardEvent.FIX_M, bank)
        asc.wait_flag(asc.HardEvent.FIX_M, 2 + bank)
        if seq > bank:
            asc.cross_core_wait_flag(PV_DONE_BASE + 2 * bank, mode_id=0, pipe=asc.PipeID.PIPE_S)


@asc.jit
def _mask_suffix(score, valid, width, rows):
    # One bit per FP32 lane. Keep the destination 32-byte aligned even when
    # only the very last column is masked. Repeat over siblings of this token.
    if valid < width:
        if valid % 8 != 0:
            # 8-bit mask setting lanes [valid % 8 .. 7] in the partial 32B block (8 fp32); -1e30 masks logits.
            bits = 256 - (1 << (valid % 8))
            # Duplicate's mask array is [low, high]. Only low controls FP32.
            asc.duplicate(score[valid // 8 * 8:], -1e30, [bits, 0], rows, 1, width // 8)
        for col in asc.range((valid + 7) // 8 * 8, width, 64):
            n = width - col
            if n > 64:
                n = col - col + 64
            asc.duplicate(score[col:], -1e30, n, rows, 1, width // 8)


@asc.jit
def _online(prob, score, den, high, alpha, reduced, scalars, next_max, factor, positions, slots, start, row, rows, left,
            width, low, initial, scheduled: asc.ConstExpr[bool]):
    if low < left + width:
        for token in asc.range(row // 4, (row + rows + 3) // 4):
            a = token * 4 - row
            b = a + 4
            if a < 0:
                a = row - row
            if b > rows:
                b = rows
            valid = _visible_end(positions, slots, start + token, scheduled) - left
            if valid > 0:
                _mask_suffix(score[a * width:], valid, width, b - a)
            if low <= left:
                # A split or tile can start beyond the end of an earlier sibling.
                # Empty rows contribute the identity (m=-inf, l=0, acc=0).
                if valid <= 0:
                    asc.duplicate(prob[a * width:].reinterpret_cast(asc.float16), 0.0, count=(b - a) * width)
                    asc.duplicate(alpha[a * 8:], 1.0, count=(b - a) * 8)
                    if initial:
                        asc.duplicate(high[a * 8:], -1e30, count=(b - a) * 8)
                        asc.duplicate(den[a * 8:], 0.0, count=(b - a) * 8)
                else:
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    _online_full_chunk(prob[a * width:], score[a * width:], den[a * 8:], high[a * 8:], alpha[a * 8:],
                                       reduced, scalars, next_max, factor, b - a, width, initial, False, 1, False)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if low > left:
        # broadcasts=2 covers up to 16 rows (2 x 8 BRCB scalars) when tile_pages=4 (chunk_rows=8192//512=16).
        _online_full_chunk(prob, score, den, high, alpha, reduced, scalars, next_max, factor, rows, width, initial,
                           False, 2, False)


@asc.jit
def _online_exact(prob, score, den, high, alpha, reduced, scalars, next_max, factor, positions, slots, start, row, rows,
                  left, width, low, initial, scheduled: asc.ConstExpr[bool], fixed: asc.ConstExpr[bool]):
    # The baseline normalizes short first tiles *before* the BF16 cast and
    # uses reduce_row on partial prefixes. A masked full reduction changes bits.
    # In fixed mode a shorter sibling must not switch a 961..1023 prefix
    # between the scalar and vector reductions. Classify each token below (1024 = 8x128, 960 = 15x64).
    by_token = width == 1024 if fixed else (width == 1024 and low > left + 960)
    if low >= left + width:
        _online_full_chunk(prob, score, den, high, alpha, reduced, scalars, next_max, factor, rows, width, initial,
                           initial and width < 1024, 1, False)
    elif by_token:
        for token in asc.range(row // 4, (row + rows + 3) // 4):
            a = token * 4 - row
            b = a + 4
            if a < 0:
                a = row - row
            if b > rows:
                b = rows
            valid = _visible_end(positions, slots, start + token, scheduled) - left
            if valid <= 960:
                if valid <= 0 and initial:
                    asc.duplicate(prob[a * 1024:].reinterpret_cast(asc.float16), 0.0, count=(b - a) * 1024)
                    asc.duplicate(high[a * 8:], -1e30, count=(b - a) * 8)
                    asc.duplicate(den[a * 8:], 0.0, count=(b - a) * 8)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                else:
                    for i in asc.range(a, b):
                        _online_boundary_row(prob[i * 1024:], score[i * 1024:], den[i * 8:], high[i * 8:],
                                             alpha[i * 8:], reduced, scalars, next_max, factor, factor[128:], valid,
                                             1024, 1024, initial)
            elif valid < 1024:
                _mask_suffix(score[a * 1024:], valid, 1024, b - a)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                _online_full_chunk(prob[a * 1024:], score[a * 1024:], den[a * 8:], high[a * 8:], alpha[a * 8:], reduced,
                                   scalars, next_max, factor, b - a, 1024, initial, initial, 1, True)
            else:
                _online_full_chunk(prob[a * 1024:], score[a * 1024:], den[a * 8:], high[a * 8:], alpha[a * 8:], reduced,
                                   scalars, next_max, factor, b - a, 1024, initial, False, 1, False)
    else:
        for i in asc.range(0, rows):
            valid = _visible_end(positions, slots, start + (row + i) // 4, scheduled) - left
            _online_boundary_row(prob[i * width:], score[i * width:], den[i * 8:], high[i * 8:], alpha[i * 8:], reduced,
                                 scalars, next_max, factor, factor[128:], valid, width, 1024, initial)


@asc.jit
def _write_nd(out, raw, acc, den, start, count, head, sub):
    rows = count * 2
    # Every nonempty softmax includes exp(max - max) = 1. Zero rows stay zero.
    asc.maxs(den, den, 1.0, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Broadcast one 8-fp32 den block/row (src1_rep_stride=1) across 16 blocks (128 fp32) in two 64-lane halves.
    for half in asc.static_range(2):
        asc.div(acc[half * 64:], acc[half * 64:], den, 64, rows, asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=rows * 128)
    fence(asc.HardEvent.V_MTE3)
    # An odd token count bisects exactly one token, including q_len=1 (512 = 4x128 bf16/KV head, 256 = 2x128/AIV).
    if count % 2 != 0:
        middle = ((start + count // 2) * 8 + head) * 512
        asc.data_copy(out[middle + sub * 256:], raw[(1 - sub) * (rows - 2) * 128:], count=256)
    if count >= 2:
        token = start + sub * ((count + 1) // 2)
        # 32B blocks (16 bf16/block): 32 blocks (512 bf16 = 4 Q heads)/token, dst_stride=224 skips 7 of 8 KV heads.
        asc.data_copy(out[(token * 8 + head) * 512:], raw[sub * (count % 2) * 256:],
                      asc.DataCopyParams(count // 2, 32, 0, 224))
    fence(asc.HardEvent.MTE3_V)


@asc.jit
def _vector(buf, slots, positions, desc, scores, probs, partial, state, out, core, direct, live, jobs,
            splits: asc.ConstExpr[int], tail_only: asc.ConstExpr[bool], scheduled: asc.ConstExpr[bool],
            tile_pages: asc.ConstExpr[int], chunk_pages: asc.ConstExpr[int] = 0, grouped: asc.ConstExpr[bool] = True):
    sub = asc.get_sub_block_idx().cast(asc.int32)
    cols = tile_pages * 128
    chunk_rows = BANK // cols
    # UB layout (147456 B = 144 KiB = 36864 fp32; BANK=8192, STATE=144):
    #   fp fp32[0..16384) (64 KiB, 2 score banks), prob bf16[32768..49152) = fp32[16384..24576) (32 KiB, 2 banks),
    #   high_st [24576..29184) (32*144 = 4608 fp32, packed [m, l, acc]), incoming [29184..33280) (32*128 fp32),
    #   alpha [33280..33792) (2*32*8 fp32), reduced [33792..34816) (1024 fp32), scalars [34816..34832) (16 fp32),
    #   next_max [34832..34960) (128 fp32), factor [34960..36864) (1904 fp32; [128..) = 1776 fp32 rscratch).
    fp = buf.get(asc.float32)
    prob = buf.get(asc.bfloat16)[4 * BANK:]
    high_st = fp[3 * BANK:]
    incoming = high_st[32 * STATE:]
    alpha = incoming[32 * 128:]
    reduced = alpha[2 * 32 * 8:]
    scalars = reduced[BANK // 8:]
    next_max = scalars[16:]
    factor = next_max[128:]
    raw = incoming.reinterpret_cast(asc.bfloat16)  # after the final PV
    # Event IDs 3/4 for 2-bank score/prob DMA overlap (disjoint from fence() ID 0).
    for s in asc.static_range(2):
        asc.set_flag(asc.HardEvent.V_MTE2, 3 + s)
        asc.set_flag(asc.HardEvent.MTE3_V, 3 + s)
    seq = core - core
    chunk = core - core
    info = asc.array(asc.int32, 9)
    offset = core
    schedule_pages = chunk_pages if splits > 1 else 0
    groups = jobs // 8 if schedule_pages > 0 else core - core + 1
    for group in asc.range(0, groups):
        limit, next_offset = _job_range(info, group, offset, jobs, desc, positions, slots, scheduled, grouped,
                                        schedule_pages)
        for job in asc.range(offset, limit, CUBE_CORES):
            if schedule_pages > 0:
                _chunk_job(info, group, job, chunk_pages)
            else:
                _job(info, job, direct, live, desc, positions, slots, splits, scheduled, grouped)
            block, part, parts = info[0], info[1], info[2]
            start, count, low, first, stop = info[3], info[4], info[5], info[7], info[8]
            rows = count * 2
            sub_start = sub * rows
            den = high_st[rows * 8:]
            acc = high_st[rows * 16:]
            tiles = (stop - first + tile_pages - 1) // tile_pages
            if tiles == 0:
                # 136 = 8 (den) + 128 (acc) fp32/row; -1e30 sentinel max for empty splits.
                asc.duplicate(high_st, -1e30, count=rows * 8)
                asc.duplicate(den, 0.0, count=rows * 136)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            for t in asc.range(0, tiles + 1):
                if t < tiles:
                    slot = (seq + t) % 2
                    page = first + t * tile_pages
                    width = (stop - page) * 128
                    if width > cols:
                        width = t - t + cols
                    asc.cross_core_wait_flag(QK_READY_BASE + 2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    for r in asc.range(0, rows, chunk_rows):
                        n = rows - r
                        if n > chunk_rows:
                            n = r - r + chunk_rows
                        off = slot * MAX_M * cols + (sub_start + r) * width
                        bank = chunk % 2
                        sc = fp[bank * BANK:]
                        pr = prob[bank * BANK:]
                        asc.wait_flag(asc.HardEvent.V_MTE2, 3 + bank)
                        asc.data_copy(sc, scores[off:], count=n * width)
                        fence(asc.HardEvent.MTE2_V)
                        asc.wait_flag(asc.HardEvent.MTE3_V, 3 + bank)
                        if tile_pages == 8:
                            initial = t == 0
                            if chunk_pages > 0:
                                # Only the first logical tile may pre-normalize. A short
                                # later chunk must export a real maximum and denominator.
                                # Seed the exact continuation path with an empty state.
                                initial = page == 0 or (t == 0 and low >= (page + 8) * 128)
                                if t == 0 and not initial:
                                    asc.duplicate(high_st[r * 8:], -1e30, count=n * 8)
                                    asc.duplicate(den[r * 8:], 0.0, count=n * 8)
                                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                            _online_exact(pr, sc, den[r * 8:], high_st[r * 8:], alpha[(slot * 32 + r) * 8:], reduced,
                                          scalars, next_max, factor, positions, slots, start, sub_start + r, n,
                                          page * 128, width, low, initial, scheduled, chunk_pages > 0)
                        else:
                            _online(pr, sc, den[r * 8:], high_st[r * 8:], alpha[(slot * 32 + r) * 8:], reduced, scalars,
                                    next_max, factor, positions, slots, start, sub_start + r, n, page * 128, width, low,
                                    t == 0, scheduled)
                        asc.set_flag(asc.HardEvent.V_MTE2, 3 + bank)
                        fence(asc.HardEvent.V_MTE3)
                        asc.data_copy(probs[off:], pr, count=n * width)
                        asc.set_flag(asc.HardEvent.MTE3_V, 3 + bank)
                        chunk += 1
                    asc.cross_core_set_flag(PROB_READY_BASE + 2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                if t > 0:
                    prev = (seq + t - 1) % 2
                    asc.cross_core_wait_flag(PV_READY_BASE + 2 * prev, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    _accum_partial(incoming, partial[prev * MAX_M * 128:], acc, alpha[prev * 256:], sub_start, rows,
                                   t == 1)
                    asc.cross_core_set_flag(PV_DONE_BASE + 2 * prev, mode_id=2, pipe=asc.PipeID.PIPE_MTE2)
            seq += tiles
            if parts > 1:
                dst = _state_offset(block, direct, start, count, part, sub_start, splits, tail_only)
                fence(asc.HardEvent.V_MTE3)
                asc.data_copy(state[dst:], high_st, count=rows * STATE)
                fence(asc.HardEvent.MTE3_V)
            else:
                _write_nd(out, raw, acc, den, start, count, block % 8, sub)
                # The next partial DMA reuses the BF16 output staging area.
                fence(asc.HardEvent.V_MTE2)
        offset = next_offset
    for s in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.V_MTE2, 3 + s)
        asc.wait_flag(asc.HardEvent.MTE3_V, 3 + s)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True, insert_sync=False)
def flash_verify_opt_kernel(
    q: asc.GlobalAddress,
    k: asc.GlobalAddress,
    v: asc.GlobalAddress,
    table: asc.GlobalAddress,
    slots_addr: asc.GlobalAddress,
    pos_addr: asc.GlobalAddress,
    desc_addr: asc.GlobalAddress,
    meta_addr: asc.GlobalAddress,
    score_addr: asc.GlobalAddress,
    prob_addr: asc.GlobalAddress,
    partial_addr: asc.GlobalAddress,
    state_addr: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    stride: int,
    splits: asc.ConstExpr[int],
    tail_only: asc.ConstExpr[bool],
    scheduled: asc.ConstExpr[bool],
    tile_pages: asc.ConstExpr[int],
    chunk_pages: asc.ConstExpr[int],
    grouped: asc.ConstExpr[bool],
):
    core = asc.get_block_idx() // asc.get_task_ratio()
    slots, positions, desc, meta = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    slots.set_global_buffer(slots_addr)
    positions.set_global_buffer(pos_addr)
    desc.set_global_buffer(desc_addr)
    meta.set_global_buffer(meta_addr)
    scores, probs, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scores.set_global_buffer(score_addr + core * 2 * MAX_M * tile_pages * 128)
    probs.set_global_buffer(prob_addr + core * 2 * MAX_M * tile_pages * 128)
    partial.set_global_buffer(partial_addr + core * 2 * MAX_M * 128)
    live = _live_heads(meta, rows) if grouped else rows * 8
    direct = live // CUBE_CORES * CUBE_CORES if tail_only else live - live
    jobs = meta.get_value(0).cast(asc.int32) * 8 if grouped else live
    if chunk_pages == 0:
        jobs += (live - direct) * (splits - 1)
    if asc.ascend_is_aic():
        _cube(q, k, v, table, slots, positions, desc, scores, probs, partial, core, direct, live, jobs, stride, splits,
              scheduled, tile_pages, chunk_pages, grouped)
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # 144 * 1024 = 147456 B (144 KiB = 36864 fp32); partitioned in _vector.
        pipe.init_buffer(buf, 144 * 1024)
        state, out = asc.GlobalTensor(), asc.GlobalTensor()
        state.set_global_buffer(state_addr)
        out.set_global_buffer(output)
        _vector(buf, slots, positions, desc, scores, probs, partial, state, out, core, direct, live, jobs, splits,
                tail_only, scheduled, tile_pages, chunk_pages, grouped)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False)
def merge_verify_kernel(state: asc.GlobalAddress, output: asc.GlobalAddress, desc_addr: asc.GlobalAddress,
                        meta_addr: asc.GlobalAddress, rows: int, splits: asc.ConstExpr[int],
                        tail_only: asc.ConstExpr[bool]):
    desc, meta, src, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    desc.set_global_buffer(desc_addr)
    meta.set_global_buffer(meta_addr)
    src.set_global_buffer(state)
    dst.set_global_buffer(output)
    live = _live_heads(meta, rows)
    direct = live // CUBE_CORES * CUBE_CORES if tail_only else live - live
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (139264 B = 136 KiB = 34816 fp32): fp [0..23040) (5*32*144 fp32 = 90 KiB), high [23040..23296)
    # (32*8 fp32), den [23296..23552) (32*8), acc [23552..27648) (32*128), raw bf16[55296..59392) = byte
    # [110592..118784) (8 KiB); 20480 B spare tail.
    pipe.init_buffer(buf, 136 * 1024)
    fp = buf.get(asc.float32)
    # 5 * 32 * 144 floats at most. Keep every split local during both reductions.
    high = fp[23040:]
    den = fp[23296:]
    acc = fp[23552:]
    raw = buf.get(asc.bfloat16)[55296:]
    # 40 = 2 * CUBE_CORES AIVs on 910B4; 2 AIV halves per split KV-head block.
    for job in asc.range(asc.get_block_idx(), (live - direct) * 2, 40):
        block = direct + job // 2
        sub = job % 2
        start = desc.get_value(block // 8 * 4 + 1).cast(asc.int32)
        count = desc.get_value(block // 8 * 4 + 2).cast(asc.int32)
        n = count * 2
        size = n * STATE
        offset = _state_offset(block, direct, start, count, 0, sub * n, splits, tail_only)
        # 32B blocks (8 fp32/block): src_stride = size // 8 skips the sibling AIV half of each split.
        asc.data_copy(fp, src[offset:], asc.DataCopyParams(splits, size // 8, size // 8, 0))
        fence(asc.HardEvent.MTE2_V)
        asc.adds(high, fp, 0.0, count=n * 8)
        asc.duplicate(den, 0.0, count=n * 8)
        asc.duplicate(acc, 0.0, count=n * 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for s in asc.range(1, splits):
            asc.max(high, high, fp[s * size:], count=n * 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        for s in asc.range(0, splits):
            weight = fp[s * size:]
            subtotal = weight[n * 8:]
            product = weight[n * 16:]
            asc.sub(weight, weight, high, count=n * 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(weight, weight, count=n * 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(subtotal, subtotal, weight, count=n * 8)
            for half in asc.static_range(2):
                asc.mul(product[half * 64:], weight, product[half * 64:], 64, n,
                        asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(den, den, subtotal, count=n * 8)
            asc.add(acc, acc, product, count=n * 128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        fence(asc.HardEvent.V_MTE2)
        _write_nd(dst, raw, acc, den, start, count, block % 8, sub)


@asc.jit
def _merge_rows(dst, src, n, first, rows, high, weight):
    """Fold a nonempty span of one chunk into the FP32 prefix in dst."""
    m = dst[first * 8:]
    den = dst[(n + first) * 8:]
    acc = dst[n * 16 + first * 128:]
    other = src[first * 8:]
    subtotal = src[(n + first) * 8:]
    product = src[n * 16 + first * 128:]
    asc.max(high, m, other, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(weight, m, high, count=rows * 8)
    asc.sub(other, other, high, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(weight, weight, count=rows * 8)
    asc.exp(other, other, count=rows * 8)
    asc.adds(m, high, 0.0, count=rows * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(den, den, weight, count=rows * 8)
    asc.mul(subtotal, subtotal, other, count=rows * 8)
    broadcast = asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16)
    for half in asc.static_range(2):
        asc.mul(acc[half * 64:], weight, acc[half * 64:], 64, rows, broadcast)
        asc.mul(product[half * 64:], other, product[half * 64:], 64, rows, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(den, den, subtotal, count=rows * 8)
    asc.add(acc, acc, product, count=rows * 128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False)
def merge_chunks_kernel(state: asc.GlobalAddress, output: asc.GlobalAddress, desc_addr: asc.GlobalAddress,
                        meta_addr: asc.GlobalAddress, slots_addr: asc.GlobalAddress, pos_addr: asc.GlobalAddress,
                        rows: int, splits: asc.ConstExpr[int], chunk_pages: asc.ConstExpr[int],
                        scheduled: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool]):
    desc, meta, src, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    desc.set_global_buffer(desc_addr)
    meta.set_global_buffer(meta_addr)
    src.set_global_buffer(state)
    dst.set_global_buffer(output)
    slots, positions = asc.GlobalTensor(), asc.GlobalTensor()
    slots.set_global_buffer(slots_addr)
    positions.set_global_buffer(pos_addr)
    live = _live_heads(meta, rows) if grouped else rows * 8
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (114688 B = 112 KiB = 28672 fp32): fp [0..23040) (5*32*144 fp32 = 90 KiB, prefix + incoming),
    # high [23040..23296) (32*8), weight [23296..23552) (32*8), raw bf16[47104..51200) = byte [94208..102400)
    # (8 KiB); 12288 B spare tail.
    pipe.init_buffer(buf, 112 * 1024)
    fp = buf.get(asc.float32)
    high = fp[23040:]
    weight = fp[23296:]
    raw = buf.get(asc.bfloat16)[47104:]
    info = asc.array(asc.int32, 9)
    # 40 = 2 * CUBE_CORES AIVs on 910B4; 2 AIV halves per live KV-head block.
    for job in asc.range(asc.get_block_idx(), live * 2, 40):
        block, sub = job // 2, job % 2
        _group_info(info, block // 8, desc, positions, slots, scheduled, grouped)
        start, count, low = info[3], info[4], info[5]
        parts = _chunk_count(info[6], chunk_pages)
        if parts > 1:
            n = count * 2
            size = n * STATE
            offset = _state_offset(block, block - block, start, count, 0, sub * n, splits, False)
            # Keep chunk zero in place as the running prefix. Batch the strided
            # reads of later chunks into the remaining UB (23040 // (32*144) - 1 = 4 chunks min), even for 40+ chunks.
            window = 23040 // size - 1
            for begin in asc.range(1, parts, window):
                take = parts - begin
                if take > window:
                    take = window
                if begin == 1:
                    asc.data_copy(fp, src[offset:], asc.DataCopyParams(take + 1, size // 8, size // 8, 0))
                else:
                    # 2 * size skips both AIV halves per preceding chunk; src_stride = size // 8 skips sibling half.
                    asc.data_copy(fp[size:], src[offset + begin * 2 * size:],
                                  asc.DataCopyParams(take, size // 8, size // 8, 0))
                fence(asc.HardEvent.MTE2_V)
                for i in asc.range(0, take):
                    incoming = fp[(i + 1) * size:]
                    left = (begin + i) * chunk_pages * 128
                    if low > left:
                        _merge_rows(fp, incoming, n, i - i, n, high, weight)
                    else:
                        # A later sibling can launch a chunk invisible to this
                        # token. Skip it entirely, even the multiply by one and
                        # add of zero. Odd counts bisect one token across AIVs.
                        row = sub * n
                        for token in asc.range(row // 4, (row + n + 3) // 4):
                            if _visible_end(positions, slots, start + token, scheduled) > left:
                                a = token * 4 - row
                                b = a + 4
                                if a < 0:
                                    a = row - row
                                if b > n:
                                    b = n
                                _merge_rows(fp, incoming, n, a, b - a, high, weight)
                fence(asc.HardEvent.V_MTE2)
            _write_nd(dst, raw, fp[n * 16:], fp[n * 8:], start, count, block % 8, sub)
            fence(asc.HardEvent.V_MTE2)


@dataclass(frozen=True)
class VerifyWorkspace:
    rows: int
    splits: int
    tail_only: bool
    tile_pages: int
    scores: torch.Tensor
    probs: torch.Tensor
    partial: torch.Tensor
    state: torch.Tensor
    chunk_pages: int = 0

    def for_rows(self, rows):
        """View a serial det_splitk arena with this launch's contiguous split pitch."""
        if not self.chunk_pages or not 0 < rows <= self.rows:
            raise ValueError("Expected a positive row count within the fixed-chunk workspace")
        state = self.state
        if self.splits > 1:
            # Slicing dimension 1 would leave gaps between splits. The kernels
            # address a flat buffer with a pitch derived from the live bucket.
            state = state.view(-1)[:self.splits * rows * 32 * STATE].view(self.splits, rows * 32, STATE)
        return VerifyWorkspace(rows, self.splits, False, self.tile_pages, self.scores, self.probs, self.partial, state,
                               self.chunk_pages)


def _shapes(rows, splits, tail_only, tile_pages, chunk_pages):
    if chunk_pages:
        if chunk_pages not in VALID_CHUNK_PAGES or tail_only or tile_pages != 8 or splits < 1 or rows <= 0:
            raise ValueError("Expected fixed 8/16/32-page chunks with 8-page tiles and positive capacity")
    elif tile_pages not in (4, 8) or (tile_pages == 8 and splits != 1):
        raise ValueError("The 8-page exact path requires a single partition")
    elif rows <= 0 or splits not in (1, 2, 4, 5) or (tail_only and splits != 5):
        raise ValueError("Expected a positive bucket and 1/2/4/5 splits (5 for tail-only scheduling)")
    # 2 ping-pong slots; 128 tokens/page and head_dim; 32 = 8 KV heads x 4 Q heads per row.
    tile = (CUBE_CORES, 2, MAX_M)
    capacity = MAX_TAIL_HEADS * MAX_M if tail_only else rows * 32
    return (*tile, tile_pages * 128), (*tile, 128), (splits, capacity, STATE)


def allocate_workspace(rows, device, *, splits=1, tail_only=False, tile_pages=4, chunk_pages=0):
    """Allocate once per serially replayed graph, outside capture. No per-layer copies."""
    score, part, state = _shapes(rows, splits, tail_only, tile_pages, chunk_pages)
    scores = torch.empty(score, device=device, dtype=torch.float32)
    probs = torch.empty(score, device=device, dtype=torch.bfloat16)
    partial = torch.empty(part, device=device, dtype=torch.float32)
    # The one-split specialization never accesses the state pointer.
    states = partial if splits == 1 else torch.empty(state, device=device, dtype=torch.float32)
    return VerifyWorkspace(rows, splits, tail_only, tile_pages, scores, probs, partial, states, chunk_pages)


def det_chunk_pages(chunk_pages=None):
    if chunk_pages is None:
        try:
            chunk_pages = int(os.environ.get("PYASC_FLASH_VERIFY_CHUNK_PAGES", CHUNK_PAGES))
        except ValueError as exc:
            raise ValueError("PYASC_FLASH_VERIFY_CHUNK_PAGES must be 8, 16 or 32") from exc
    if chunk_pages not in VALID_CHUNK_PAGES:
        raise ValueError("PYASC_FLASH_VERIFY_CHUNK_PAGES must be 8, 16 or 32")
    return chunk_pages


def allocate_det_workspace(rows, device, max_pages, *, chunk_pages=None):
    """Size the state array from the fixed table width, never a live sequence length."""
    chunk_pages = det_chunk_pages(chunk_pages)
    if max_pages is None or max_pages <= 0:
        raise ValueError("det_splitk requires a positive max_pages for the graph")
    capacity = (max_pages + chunk_pages - 1) // chunk_pages
    return allocate_workspace(rows, device, splits=capacity, tile_pages=8, chunk_pages=chunk_pages)


def flash_verify_opt(query, key, value, block_tables, slots, positions, group_desc, group_meta, *, output, scratch,
                     scheduled=True):
    """Launch optimized attention with preallocated ND output and graph-owned scratch.

    group_meta[:2] = [groups_including_padding, active_rows]. Each descriptor is
    (owner, start, count, reserved), followed by the usual <=16-row padding groups.
    """
    rows = len(query)
    splits, tail_only, chunk_pages = scratch.splits, scratch.tail_only, scratch.chunk_pages
    score, part, state = _shapes(rows, splits, tail_only, scratch.tile_pages, chunk_pages)
    grouped = group_desc is not None
    if not grouped:
        if group_meta is not None or not chunk_pages:
            raise ValueError("Implicit singleton groups require det_splitk")
        # Unused pointers in the ungrouped specialization.
        group_desc, group_meta = slots, slots
    if (query.shape != (rows, 32, 128) or output.shape != query.shape or key.shape[1:] != (8, 8, 128, 16)
            or value.shape != key.shape or block_tables.ndim != 2 or block_tables.stride(1) != 1
            or slots.shape != (rows, ) or positions.shape != slots.shape
            or (grouped and (group_desc.ndim != 2 or group_desc.size(1) != 4 or group_meta.shape != (4, )))):
        raise ValueError("Expected Qwen3 ND queries/output, NZ KV pages and packed verify descriptors")
    if (scratch.rows != rows or scratch.scores.shape != score or scratch.probs.shape != score
            or scratch.partial.shape != part or (splits > 1 and scratch.state.shape != state)
            or (chunk_pages and block_tables.size(1) > splits * chunk_pages)):
        raise ValueError("Workspace does not match this graph bucket")
    floats = (scratch.scores, scratch.partial, scratch.state)
    bf16 = (query, key, value, output, scratch.probs)
    indices = (slots, positions, group_desc, group_meta)
    if (any(x.dtype != torch.float32 for x in floats) or any(x.dtype != torch.bfloat16 for x in bf16)
            or any(x.dtype not in (torch.int32, torch.int64) for x in (*indices, block_tables))
            or any(x.device != query.device or not x.is_contiguous()
                   for x in (*floats, *bf16, *indices)) or block_tables.device != query.device):
        raise ValueError("Expected contiguous BF16 data, integer metadata and FP32 scratch on the same device")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    flash_verify_opt_kernel[CUBE_CORES, stream](
        query,
        key,
        value,
        block_tables,
        slots,
        positions,
        group_desc,
        group_meta,
        scratch.scores,
        scratch.probs,
        scratch.partial,
        scratch.state,
        output,
        rows,
        block_tables.stride(0),
        splits,
        tail_only,
        scheduled,
        scratch.tile_pages,
        chunk_pages,
        grouped,
    )
    # 40 = 2 * CUBE_CORES AIVs on 910B4.
    if splits > 1 and chunk_pages:
        merge_chunks_kernel[40, stream](scratch.state, output, group_desc, group_meta, slots, positions, rows, splits,
                                        chunk_pages, scheduled, grouped)
    elif splits > 1:
        merge_verify_kernel[40, stream](scratch.state, output, group_desc, group_meta, rows, splits, tail_only)
    return output
