# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four GQA heads per 128-row job, sharing the same NZ K/V pages.

Step s issues QK(s) followed by PV(s-2). Each group of four consecutive
products belongs to one KV block. The two AIVs each own half the rows.
They compress P into the front of *their own* consumed score interval.
P(s) also releases PV(s-2), so three score slots and two PV slots suffice.
"""

import ctypes
from functools import lru_cache
from itertools import accumulate

import asc
import asc.runtime.config as config
import torch

from .cube_prefill import KV_TILE
from .cube_prefill_v2 import CORES, SCALE, SUB_ROWS, _load_score, _store
from .paged_prefill import _prepare_paged
from .raw_prefill_pair import PAGES, PAIR_SLOTS, _prefetch
from .raw_prefill_tiles import copy_a_l0
from .raw_prefill_tiles_opt import TILE, _fix, drain_slots, prime_slots

# 4 GQA Q heads per KV group; 128 Q rows/chunk -> 65536 elems/slot; 8-row softmax strips -> 4096 elems/strip.
HEADS = 4
SLOT_SIZE = 128 * KV_TILE
STRIP = 8
STRIP_SIZE = STRIP * KV_TILE
# 4 heads * 64 sub-rows = 256 FP32 stat lanes per AIV subcore.
LANES = HEADS * SUB_ROWS


def _schedule(rows, prefix, batch):
    """Greedy longest-first assignment of whole (request, KV head, Q tile) jobs."""
    chunks = (rows + 127) // 128
    jobs = [[] for _ in range(CORES)]
    load = [0] * CORES
    # The last 64-row job costs less, but still has the same startup and drain.
    costs = []
    for start in range(0, rows, 128):
        live = min(128, rows - start)
        costs.append(live * (prefix + start + live + KV_TILE // 2))
    for chunk in sorted(range(chunks), key=costs.__getitem__, reverse=True):
        for group in range(batch * 8):
            core = min(range(CORES), key=load.__getitem__)
            jobs[core].append(group * chunks + chunk)
            load[core] += costs[chunk]
    bounds = list(accumulate(map(len, jobs), initial=CORES + 1))
    return bounds + [job for core_jobs in jobs for job in core_jobs]


@lru_cache(maxsize=64)
def _plan(rows, prefix, batch, device):
    return torch.tensor(_schedule(rows, prefix, batch), dtype=torch.int32, device=device)


@asc.jit
def _quad_job(plan, job, rows, chunks, prefix):
    task = plan.get_value(job)
    head = task // chunks * HEADS
    start = task % chunks * 128
    live = rows - start
    if live > 128:
        live = job * 0 + 128
    end = prefix + start + live
    return head, start, live, end, (end + KV_TILE - 1) // KV_TILE


@asc.jit
def _columns(end, inner):
    cols = end - inner * KV_TILE
    if cols > KV_TILE:
        cols = inner * 0 + KV_TILE
    return cols


@asc.jit
def _drain_score(dst, co, rows, cols, bank, width: asc.ConstExpr[int], half: asc.ConstExpr[bool]):
    if half:
        asc.set_flag(asc.HardEvent.M_FIX, 3 + bank)
        asc.wait_flag(asc.HardEvent.M_FIX, 3 + bank)
        asc.fixpipe(
            dst, co,
            asc.FixpipeParamsV220(n_size=width, m_size=rows, src_stride=rows, dst_stride=cols,
                                  quant_pre=asc.QuantModes.F322F16), asc.FixpipeConfig.cfg_row_major())
        asc.set_flag(asc.HardEvent.FIX_M, 3 + bank)
    else:
        _fix(dst, co, rows, cols, bank, width)


@asc.jit
def _mmad_step(left, right, a2, b2, co, dest, rows, cols, idx, phase, after_qk, pv: asc.ConstExpr[bool],
               half: asc.ConstExpr[bool], width: asc.ConstExpr[int]):
    slot = idx % 2
    off = slot * TILE
    asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
    if pv:
        # Transpose width//16 K-groups x 8 N-stripes of 16x16 BF16 (256 elems/fractal, 2048 elems/K-group) to L0B.
        for group in asc.static_range(width // 16):
            asc.load_data(b2[off + group * 2048:], right[idx * TILE + group * 256:],
                          asc.LoadData2DParams(0, 8, width // 16, 0, 0, True, 0))
    else:
        # Copy width*128/256 = width//2 contiguous 16x16 BF16 fractals from NZ B1 to L0B (no transpose; Q @ K^T).
        asc.load_data(b2[off:], right[idx * TILE:], asc.LoadData2DParams(0, width // 2, 1, 0, 0, False, 0))
    # The final QK MMAD may still read shared A2[0] through B2[1].
    # Load the next B first. Only the A overwrite needs the extra credit.
    if idx == 0:
        if after_qk:
            asc.wait_flag(asc.HardEvent.M_MTE1, 5)
    if pv:
        copy_a_l0(a2[off:], left[idx * TILE:], width)
    else:
        if idx == 0:
            copy_a_l0(a2, left, 128)
    asc.set_flag(asc.HardEvent.MTE1_M, 3 + slot)
    asc.wait_flag(asc.HardEvent.MTE1_M, 3 + slot)
    if pv:
        if idx == 0:
            asc.wait_flag(asc.HardEvent.FIX_M, 3 + phase)
        asc.mmad(co[phase * TILE:], a2[off:], b2[off:],
                 asc.MmadParams(m=rows, n=128, k=width, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(idx == 0)))
    else:
        bank = (phase + slot) % 2
        asc.wait_flag(asc.HardEvent.FIX_M, 3 + bank)
        asc.mmad(co[bank * TILE:], a2, b2[off:],
                 asc.MmadParams(m=rows, n=width, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
    asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
    if not pv:
        _drain_score(dest[idx * 128:], co[bank * TILE:], rows, cols, bank, width, half)


@asc.jit
def _quad_product(left, right, a2, b2, co, dest, rows, cols, phase, after_qk, pv: asc.ConstExpr[bool],
                  half: asc.ConstExpr[bool]):
    # Four QK results and one PV result per full step. Flip CO1 phase at
    # the next step so the first QK can run while FIX drains the last PV.
    if cols == KV_TILE:
        for idx in asc.static_range(PAGES):
            _mmad_step(left, right, a2, b2, co, dest, rows, cols, idx, phase, after_qk, pv, half, 128)
    else:
        for idx in asc.range(cols // 128):
            _mmad_step(left, right, a2, b2, co, dest, rows, cols, idx, phase, after_qk, pv, half, 128)
        if cols % 128:
            _mmad_step(left, right, a2, b2, co, dest, rows, cols, cols // 128, phase, after_qk, pv, half, 64)
    if pv:
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 3)
        _fix(dest, co[phase * TILE:], rows, 128, phase, 128)
    else:
        asc.set_flag(asc.HardEvent.M_MTE1, 5)


@asc.jit
def _read_prob(p1, prob, live, cols, half: asc.ConstExpr[bool]):
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 3)
    if half:
        # Nd2NzParams: nd_num=1, n=live, d=cols, src_nd_stride=0, src_d=cols, dst_nz_c0_stride=128, n_stride=1, 0.
        asc.data_copy(p1, prob, asc.Nd2NzParams(1, live, cols, 0, cols, 128, 1, 0))
    else:
        # Two disjoint half-tiles, each compressed 2:1 in place. Both
        # destinations have the original 128-row NZ pitch, even on tails.
        # Second AIV wrote its BF16 half at FP32 index nr*cols = BF16 index 2*nr*cols = live*cols (nr = live//2).
        nr = live // 2
        asc.data_copy(p1, prob, asc.Nd2NzParams(1, nr, cols, 0, cols, 128, 1, 0))
        asc.data_copy(p1[nr * 16:], prob[live * cols:], asc.Nd2NzParams(1, nr, cols, 0, cols, 128, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)


@asc.jit
def _quad_cube(query, key, value, pages, zeros, scores, probs, partial, plan, begin, stop, rows, chunks, prefix,
               table_stride, length, packed: asc.ConstExpr[bool], half: asc.ConstExpr[bool],
               isolated: asc.ConstExpr[bool]):
    # Exactly 512 KiB L1, in four 128 KiB regions. All Q stay resident.
    # L1 (524288 B): Q [0, 131072), K [131072, 262144), V [262144, 393216), P [393216, 524288) (4*TILE BF16 each).
    # L0: A2/B2 = 2*TILE BF16 (64 KiB each); CO1 = 2*TILE FP32 (128 KiB).
    q1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, HEADS * TILE)
    k1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 131072, PAGES * TILE)
    v1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 262144, PAGES * TILE)
    p1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 393216, PAGES * TILE)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * TILE)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * TILE)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 2 * TILE)
    prime_slots()
    # Reverse MTE1->MTE2 IDs 5/6/7 protect Q/K/V in L1; ID 3 protects P (0..2 reserved for TPipe).
    for event in asc.static_range(5, 8):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, event)
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = _quad_job(plan, job, rows, chunks, prefix)
        base = head // 32 * table_stride
        kv = head // HEADS % 8
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 5)
        # Nd2NzParams: (1, live, 128, 0, src_d, 128, 1, 0); src_d=128 packed, 4096 = 32*128 token-major.
        for h in asc.static_range(HEADS):
            if packed:
                asc.data_copy(q1[h * TILE:], query[((head + h) * rows + start) * 128:],
                              asc.Nd2NzParams(1, live, 128, 0, 128, 128, 1, 0))
            else:
                row = head // 32 * rows + start
                asc.data_copy(q1[h * TILE:], query[(row * 32 + head % 32 + h) * 128:],
                              asc.Nd2NzParams(1, live, 128, 0, 4096, 128, 1, 0))
        total = HEADS * tiles
        for step in asc.range(total + 2):
            phase = step % 2
            if step < total:
                lane = step % HEADS
                inner = step // HEADS
                cols = _columns(end, inner)
                slot = step % PAIR_SLOTS
                if lane == 0:
                    _prefetch(k1, key, pages, zeros, base, kv, inner * PAGES, length, cols, 6)
                    asc.set_flag(asc.HardEvent.MTE2_MTE1, 6)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 6)
                # Only the first two steps skip PV. Their successors must
                # consume the outstanding Q credit themselves.
                _quad_product(q1[lane * TILE:], k1, a2, b2, co, scores[slot * SLOT_SIZE:], live, cols, phase, step == 1
                              or step == 2, False, half)
                if lane == HEADS - 1:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 6)
                if step + 1 == total:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 5)
                if not isolated:
                    # Cross-core flags (mode_id=2, intra-core AIC<->AIV): 0/2/4 QK, 1/3/5 P, 6/7 PV.
                    asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            if step >= 2:
                prev = step - 2
                pv_lane = prev % HEADS
                pv_inner = prev // HEADS
                pv_cols = _columns(end, pv_inner)
                prev_slot = prev % PAIR_SLOTS
                if pv_lane == 0:
                    _prefetch(v1, value, pages, zeros, base, kv, pv_inner * PAGES, length, pv_cols, 7)
                if not isolated:
                    asc.cross_core_wait_flag(2 * prev_slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                if half:
                    offset = prev_slot * SLOT_SIZE
                else:
                    # FP32 scores alias BF16 probs (2:1 element ratio): 1 FP32 slot = 2 * SLOT_SIZE BF16 elems.
                    offset = prev_slot * SLOT_SIZE * 2
                _read_prob(p1, probs[offset:], live, pv_cols, half)
                _quad_product(p1, v1, a2, b2, co, partial[phase * TILE:], live, pv_cols, phase, step < total, True,
                              half)
                if pv_lane == HEADS - 1:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 7)
                if not isolated:
                    asc.cross_core_set_flag(6 + phase, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
    for event in asc.static_range(5, 8):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, event)
    drain_slots()


@asc.jit
def _triangle8(triangle):
    # -8388608 = 0xff800000 (FP32 -inf); 8x8 FP32 lower-triangular causal mask (1 block = 8 FP32/row).
    bits = triangle.reinterpret_cast(asc.int32)
    asc.duplicate(bits, -8388608, count=STRIP * STRIP)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for r in asc.static_range(STRIP):
        asc.duplicate(bits[r * STRIP:], 0, count=r + 1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _mask8(score, triangle, diagonal, cols):
    bits = score.reinterpret_cast(asc.int32)
    if diagonal < 0:
        asc.duplicate(bits, -8388608, count=STRIP * cols)
    else:
        stride = cols // 8
        asc.add(score[diagonal:], score[diagonal:], triangle, STRIP, STRIP,
                asc.BinaryRepeatParams(1, 1, 1, stride, stride, 1))
        for col in asc.range(diagonal + STRIP, cols, 64):
            width = cols - col
            if width > 64:
                width = col * 0 + 64
            asc.duplicate(bits[col:], -8388608, width, STRIP, 1, stride)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _whole8(dst, src, maximum: asc.ConstExpr[bool]):
    if maximum:
        asc.whole_reduce_max(dst, src, mask=64, repeat_time=STRIP, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8,
                             order=asc.ReduceOrder.ORDER_ONLY_VALUE)
    else:
        asc.whole_reduce_sum(dst, src, mask=64, repeat_time=STRIP, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _reduce8(dst, score, tmp, cols, maximum: asc.ConstExpr[bool]):
    # Reducing fewer rows together preserves v2's exact tree within a row.
    if cols == KV_TILE:
        # 64 repeats (4096/64), mask=64, dst_rep=1, src_blk=1, src_rep=8 -> 8 rows x 64 partials (512 FP32).
        if maximum:
            asc.block_reduce_max(tmp, score, STRIP_SIZE // 64, 64, 1, 1, 8)
        else:
            asc.block_reduce_sum(tmp, score, STRIP_SIZE // 64, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _whole8(dst, tmp, maximum)
    elif cols == 64:
        _whole8(dst, score, maximum)
    else:
        stride = cols // 8
        # BinaryRepeatParams: fold first two 64-FP32 stripes into 8-block rows (src_rep=stride = cols//8).
        first = asc.BinaryRepeatParams(1, 1, 1, 8, stride, stride)
        if maximum:
            asc.max(tmp, score, score[64:], 64, STRIP, first)
        else:
            asc.add(tmp, score, score[64:], 64, STRIP, first)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        fold = asc.BinaryRepeatParams(1, 1, 1, 8, 8, stride)
        for stripe in asc.range(128, cols, 64):
            if maximum:
                asc.max(tmp, tmp, score[stripe:], 64, STRIP, fold)
            else:
                asc.add(tmp, tmp, score[stripe:], 64, STRIP, fold)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        _whole8(dst, tmp, maximum)


@asc.jit
def _softmax8(prob, score, tile_sums, previous, maxima, tmp, triangle, diagonal, cols, inner):
    # P needs the updated maxima immediately. The online denominator can
    # wait until every strip of this head has produced its FP32 row sums.
    count = STRIP * cols
    asc.muls(score, score, SCALE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if diagonal < cols:
        _mask8(score, triangle, diagonal, cols)
    _reduce8(maxima, score, tmp, cols, True)
    if inner > 0:
        asc.max(maxima, previous, maxima, count=STRIP)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(tmp, maxima, 1, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    stride = cols // 8
    broadcast = asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1)
    if cols == KV_TILE:
        for stripe in asc.static_range(KV_TILE // 64):
            asc.sub(score[stripe * 64:], score[stripe * 64:], tmp, 64, STRIP, broadcast)
    else:
        for col in asc.range(0, cols, 64):
            asc.sub(score[col:], score[col:], tmp, 64, STRIP, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(score, score, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(prob, score, asc.RoundMode.CAST_RINT, count=count)
    _reduce8(tile_sums, score, tmp, cols, False)


@asc.jit
def _update_sums(sums, tile_sums, previous, maxima, alpha, nr):
    # One vector per operation covers all 32 or 64 rows owned by this AIV.
    asc.sub(alpha, previous, maxima, count=nr)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(alpha, alpha, count=nr)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(sums, sums, alpha, count=nr)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(sums, sums, tile_sums, count=nr)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _input_strip(sq, src, count):
    buf = sq.alloc_tensor(src.dtype)
    asc.data_copy(buf, src, count=count)
    sq.enque(buf)


@asc.jit
def _output_strip(pq, dest, count):
    ready = pq.deque(asc.bfloat16)
    asc.data_copy(dest, ready, count=count)
    pq.free_tensor(ready)


@asc.jit
def _quad_softmax(sq, pq, scores, probs, pv, sums, maxima, alpha, tmp, triangle, nr, diagonal, cols, step,
                  half: asc.ConstExpr[bool], pv_rows: asc.ConstExpr[int]):
    lane = step % HEADS
    inner = step // HEADS
    count = STRIP * cols
    base = lane * SUB_ROWS
    curr = inner % 2 * LANES + base
    prev = (1 - inner % 2) * LANES + base
    tile_sums = tmp[STRIP_SIZE // 8:]
    _input_strip(sq, scores, count)
    for done in asc.range(0, nr, STRIP):
        if done + STRIP < nr:
            _input_strip(sq, scores[(done + STRIP) * cols:], count)
        elif step >= 2:
            # Prefetch PV for another head in the vacant input queue entry.
            asc.cross_core_wait_flag(6 + step % 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            _load_score(sq, pv, pv_rows * 128)
        prob = pq.alloc_tensor(asc.bfloat16)
        if done > 0:
            _output_strip(pq, probs[(done - STRIP) * cols:], count)
        raw = sq.deque(scores.dtype)
        if half:
            score = tmp[STRIP_SIZE // 8 + SUB_ROWS:]
            asc.cast(score, raw, asc.RoundMode.CAST_NONE, count=count)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            score = raw
        if inner > 0 and diagonal >= KV_TILE:
            # A fully visible interior tile needs neither masking nor a tail reduction.
            _softmax8(prob, score, tile_sums[done:], maxima[prev + done:], maxima[curr + done:], tmp, triangle, KV_TILE,
                      KV_TILE, 1)
        else:
            _softmax8(prob, score, tile_sums[done:], maxima[prev + done:], maxima[curr + done:], tmp, triangle,
                      diagonal + done, cols, inner)
        sq.free_tensor(raw)
        pq.enque(prob)
    _output_strip(pq, probs[(nr - STRIP) * cols:], count)
    if inner > 0:
        _update_sums(sums[base:], tile_sums, maxima[prev:], maxima[curr:], alpha[base:], nr)
    else:
        asc.adds(sums[base:], tile_sums, 0.0, count=nr)
        asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _consume_pv(sq, pq, pv, acc, sums, alpha, tmp, dest, nr, step, total, pv_rows: asc.ConstExpr[int]):
    prev = step - 2
    inner = prev // HEADS
    if step >= total:
        asc.cross_core_wait_flag(6 + step % 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
        _load_score(sq, pv, pv_rows * 128)
    for first in asc.range(0, nr, pv_rows):
        if first + pv_rows < nr:
            _load_score(sq, pv[(first + pv_rows) * 128:], pv_rows * 128)
        else:
            # P(s) authorizes the next write to this PV slot. Fence even
            # on the two drain steps, before the next job can publish P.
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 3)
            if step < total:
                asc.cross_core_set_flag(2 * (step % PAIR_SLOTS) + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
        ready = sq.deque(asc.float32)
        accum = acc[first * 128:]
        if inner == 0:
            asc.adds(accum, ready, 0.0, count=pv_rows * 128)
        else:
            asc.brcb(tmp, alpha[first:], pv_rows // 8, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # src0_blk=0 broadcasts 8-FP32 alpha across 64 dims; dst/src1_rep=16 blocks (128 FP32/row).
            params = asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16)
            for part in asc.static_range(2):
                asc.mul(accum[part * 64:], tmp, accum[part * 64:], 64, pv_rows, params)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(accum, ready, accum, count=pv_rows * 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        sq.free_tensor(ready)
        if prev + HEADS >= total:
            asc.brcb(tmp, sums[first:], pv_rows // 8, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Token-major output row stride: 32 Q heads * 128 head_dim = 4096 BF16.
            _store(pq, accum, tmp, dest[first * 4096:], pv_rows)


@asc.jit
def _quad_vector(pipe, scores, probs, partial, out, plan, begin, stop, rows, chunks, prefix, half: asc.ConstExpr[bool]):
    sq = asc.TQue(asc.TPosition.VECIN, 2)
    pq = asc.TQue(asc.TPosition.VECOUT, 2)
    acc_buf = asc.TBuf(asc.TPosition.VECCALC)
    stat_buf = asc.TBuf(asc.TPosition.VECCALC)
    tmp_buf = asc.TBuf(asc.TPosition.VECCALC)
    triangle_buf = asc.TBuf(asc.TPosition.VECCALC)
    # Both paths use the same UB budget. FP16 input saves 16 KiB across
    # the two VECIN entries, paying for the FP32 conversion scratch.
    if half:
        pv_rows = 16
        extra = STRIP_SIZE
        ratio = 1
    else:
        pv_rows = 32
        extra = 0
        ratio = 2
    # UB layout (186880 B = 182.5 KiB in both modes; FP32=4 B, BF16/FP16=2 B):
    #   sq: 2x8192 B (half) or 2x16384 B (fp32), matching 1 score strip (4096 elems) or pv_rows*128 FP32 PV;
    #   pq: 2x8192 B; acc: 131072 B (256x128 FP32); stat: 4096 B (sums[0:256], alpha[256:512], maxima[512:1024]);
    #   tmp: 18688 B (half) or 2304 B (fp32) = reduce[0:512] + tile_sums[512:576] (+ cast score[576:4672]);
    #   triangle: 256 B (8x8 FP32).
    pipe.init_buffer(que=sq, num=2, len=pv_rows * 128 * 4)
    pipe.init_buffer(que=pq, num=2, len=STRIP_SIZE * 2)
    pipe.init_buffer(buf=acc_buf, len=LANES * 128 * 4)
    pipe.init_buffer(buf=stat_buf, len=4 * LANES * 4)
    pipe.init_buffer(buf=tmp_buf, len=(STRIP_SIZE // 8 + SUB_ROWS + extra) * 4)
    pipe.init_buffer(buf=triangle_buf, len=STRIP * STRIP * 4)
    acc, stats = acc_buf.get(asc.float32), stat_buf.get(asc.float32)
    sums, alpha, maxima = stats, stats[LANES:], stats[2 * LANES:]
    tmp, triangle = tmp_buf.get(asc.float32), triangle_buf.get(asc.float32)
    _triangle8(triangle)
    sub = asc.get_sub_block_idx().cast(asc.int32)
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = _quad_job(plan, job, rows, chunks, prefix)
        nr = live // 2
        row_offset = sub * nr
        row = head // 32 * rows + start + row_offset
        total = HEADS * tiles
        for step in asc.range(total + 2):
            pv = partial[step % 2 * TILE + row_offset * 128:]
            if step < total:
                inner = step // HEADS
                cols = _columns(end, inner)
                slot = step % PAIR_SLOTS
                offset = slot * SLOT_SIZE + row_offset * cols
                diagonal = prefix + start + row_offset - inner * KV_TILE
                asc.cross_core_wait_flag(slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _quad_softmax(sq, pq, scores[offset:], probs[offset * ratio:], pv, sums, maxima, alpha, tmp, triangle,
                              nr, diagonal, cols, step, half, pv_rows)
                if step < 2:
                    asc.cross_core_set_flag(slot * 2 + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
            if step >= 2:
                lane = (step - 2) % HEADS
                state = lane * SUB_ROWS
                dest = out[(row * 32 + head % 32 + lane) * 128:]
                _consume_pv(sq, pq, pv, acc[state * 128:], sums[state:], alpha[state:], tmp, dest, nr, step, total,
                            pv_rows)


@asc.jit(matmul_cube_only=True, auto_sync=False, insert_sync=False, kernel_type=config.KernelType.MIX_AIC_1_2)
def prefill_v3_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                      pad: asc.GlobalAddress, output: asc.GlobalAddress, score_addr: asc.GlobalAddress,
                      prob_addr: asc.GlobalAddress, partial_addr: asc.GlobalAddress, schedule: asc.GlobalAddress,
                      rows: int, chunks: int, prefix: int, table_stride: int, length: int, packed: asc.ConstExpr[bool],
                      half: asc.ConstExpr[bool], isolated: asc.ConstExpr[bool]):
    core = (asc.get_block_idx() // asc.get_task_ratio()).cast(asc.int32)
    plan = asc.GlobalTensor()
    plan.set_global_buffer(schedule)
    begin, stop = plan.get_value(core), plan.get_value(core + 1)
    scores, probs, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    base = core * PAIR_SLOTS * SLOT_SIZE
    scores.set_global_buffer(score_addr + base)
    if half:
        probs.set_global_buffer(prob_addr + base)
    else:
        # FP32 scores viewed as BF16 probs have 2x element indices (4 B / 2 B).
        probs.set_global_buffer(prob_addr + 2 * base)
    partial.set_global_buffer(partial_addr + core * 2 * TILE)
    if asc.ascend_is_aiv():
        if not isolated:
            pipe = asc.TPipe()
            out = asc.GlobalTensor()
            out.set_global_buffer(output)
            _quad_vector(pipe, scores, probs, partial, out, plan, begin, stop, rows, chunks, prefix, half)
    if asc.ascend_is_aic():
        query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        pages, zeros = asc.GlobalTensor(), asc.GlobalTensor()
        query.set_global_buffer(q)
        key.set_global_buffer(k)
        value.set_global_buffer(v)
        pages.set_global_buffer(table)
        zeros.set_global_buffer(pad)
        _quad_cube(query, key, value, pages, zeros, scores, probs, partial, plan, begin, stop, rows, chunks, prefix,
                   table_stride, length, packed, half, isolated)


def _workspace(device, half):
    dtype = torch.float16 if half else torch.float32
    # 20 AIC: scores 7.5 MiB (FP16) or 15 MiB (FP32), aliased as BF16 probs; partial 2.5 MiB (20*2*16384 FP32).
    scores = torch.empty(CORES * PAIR_SLOTS * SLOT_SIZE, device=device, dtype=dtype)
    partial = torch.empty(CORES * 2 * TILE, device=device, dtype=torch.float32)
    return scores, scores.view(torch.bfloat16), partial


@lru_cache(maxsize=2)
def _eager_buffers(device, stream_id, half):
    return _workspace(device, half)


def _launch(q, key, value, blocks, batch, rows, n, prefix, leading, output, packed, half, iso_prob):
    if output is not None and (output.dtype != torch.bfloat16 or output.device != q.device
                               or not output.is_contiguous() or output.numel() != batch * n * 4096):
        raise ValueError("Expected a contiguous BF16 output with 4096 elements per token")
    plan = _plan(rows, prefix, batch, q.device)
    stride = blocks.stride(0) if blocks.ndim == 2 else 0
    length = prefix + leading + n
    pad = q.new_zeros(64 * 128) if length % 64 else q
    stream_id = torch.npu.current_stream().npu_stream
    if torch.npu.is_current_stream_capturing():
        scores, probs, partial = _workspace(q.device, half)
    else:
        scores, probs, partial = _eager_buffers(q.device, stream_id, half)
    isolated = iso_prob is not None
    if isolated:
        # Supply independent, initialized P outside timed replay. The
        # isolated specialization has no Vector work or attention result.
        probs = iso_prob
        out = q
    else:
        result = q.new_empty((batch * n, 32, 128)) if output is None else output.view(batch * n, 32, 128)
        out = result if rows == n else q.new_empty((batch, rows, 32, 128))
    prefill_v3_kernel[CORES,
                      ctypes.c_void_p(stream_id)](q, key, value, blocks, pad, out, scores, probs, partial, plan, rows,
                                                  (rows + 127) // 128, prefix, stride, length, packed, half, isolated)
    if isolated:
        return None
    if rows != n:
        result.view(batch, n, 32, 128).copy_(out[:, leading:leading + n])
    return result


def paged_cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False, fp16_scores=False):
    """Direct NZ prefill. FP16 raw QK scores are an opt-in precision experiment."""
    args = _prepare_paged(q, key, value, blocks, prefix, output, packed_query)
    return _launch(*args, fp16_scores, None)


def isolated_cube(q, key, value, blocks, prefix, *, fp16_scores=False):
    """Build a timing-only closure with synthetic P and all Cube DMAs intact."""
    args = _prepare_paged(q, key, value, blocks, prefix, None, True)
    ratio = 1 if fp16_scores else 2
    prob = args[0].new_ones(CORES * PAIR_SLOTS * SLOT_SIZE * ratio)
    return lambda: _launch(*args, fp16_scores, prob)
