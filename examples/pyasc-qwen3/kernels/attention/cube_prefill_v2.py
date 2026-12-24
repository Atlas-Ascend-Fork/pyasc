# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""512-column P1-v2 prefill. Packed NZ queries use two heads per core."""

import ctypes
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

import asc
import asc.runtime.config as config
import torch

from .cube_prefill import (
    FLAGS_PER_SLOT,
    KV_TILE,
    PIPE_SLOTS,
    PROB_READY_FLAG_BASE,
    PV_DONE_FLAG_BASE,
    PV_READY_FLAG_BASE,
    QK_READY_FLAG_BASE,
    SOFTMAX_ROWS,
    _accumulate_partial,
    _bf16_heads,
    _finish_aic,
    _gather_and_attend,
)
from .cube_prefill_opt import _task as _task_v1
from .raw_prefill_pair import PAIR_SLOTS, pair_cube, pair_job
from .raw_prefill_tiles_opt import TILE, drain_slots, prime_slots, product

# Ascend 910B4 has 20 AIC cores (40 AIV subcores); head_dim=128 -> scale = 1/sqrt(128).
CORES = 20
SCALE = 128**-0.5
# Each of the 2 AIV subcores handles 64 of the 128 Q rows per chunk; ELEMENTS = 8192, REDUCED = 1024 (8 FP32/block).
SUB_ROWS = 64
STATE = SUB_ROWS * 8  # One block of eight identical FP32 values per row
ELEMENTS = SOFTMAX_ROWS * KV_TILE
REDUCED = ELEMENTS // 8


def _schedule(rows, prefix, batch, grouped, paired=False):
    """Return bounds followed by one shared job list per KV head group."""
    chunks = (rows + 127) // 128
    costs = []
    for start in range(0, rows, 128):
        live = min(rows - start, 128)
        end = prefix + start + live
        # Partial tiles dominate short prefills. Charge half a tile per job
        # for setup and draining the two lanes, then count actual columns.
        costs.append(live * (end + KV_TILE // 2 if paired else (end + KV_TILE - 1) // KV_TILE))
    if not grouped:
        # Match v1's head-major cost cuts for ablations, without building a GM mask.
        cumulative = list(accumulate(costs * (32 * batch)))
        return [bisect_right(cumulative, cumulative[-1] * i // CORES) for i in range(CORES + 1)]

    # Longest jobs first. All cores in each group follow exactly the
    # same sequence of (request, KV head, chunk), with no inter-core barrier.
    # 4 Q heads per KV group: 2 cores/group when paired (10 groups), 4 cores/group otherwise (5 groups).
    groups = CORES // (2 if paired else 4)
    jobs = [[] for _ in range(groups)]
    # Reserve the minimum cost of every job up front. Otherwise one extra
    # job on a long prefix can outweigh the entire causal imbalance.
    quota = [(batch * 8 * chunks + groups - 1 - g) // groups for g in range(groups)]
    minimum = min(costs)
    load = [count * minimum for count in quota]
    for chunk in sorted(range(chunks), key=costs.__getitem__, reverse=True):
        for kv in range(batch * 8):
            group = min((g for g in range(groups) if len(jobs[g]) < quota[g]), key=load.__getitem__)
            jobs[group].append(kv * chunks + chunk)
            load[group] += costs[chunk] - minimum
    bounds = list(accumulate(map(len, jobs), initial=groups + 1))
    return bounds + [task for group in jobs for task in group]


@lru_cache(maxsize=64)
def _plan(rows, prefix, batch, device, grouped, paired):
    return torch.tensor(_schedule(rows, prefix, batch, grouped, paired), dtype=torch.int32, device=device)


@asc.jit
def _job(plan, core, job, rows, chunks, prefix, grouped: asc.ConstExpr[bool]):
    if grouped:
        task = plan.get_value(job)
        head = task // chunks * 4 + core % 4
    else:
        task = job
        head = task // chunks
    start = task % chunks * 128
    live = rows - start
    if live > 128:
        live = job * 0 + 128
    end = prefix + start + live
    return head, start, live, end, (end + KV_TILE - 1) // KV_TILE


@asc.jit
def _init_triangle(triangle):
    # FP32 -inf. Every row starts on a 32-byte boundary.
    bits = triangle.reinterpret_cast(asc.int32)
    asc.duplicate(bits, -8388608, count=SOFTMAX_ROWS * SOFTMAX_ROWS)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for r in asc.static_range(SOFTMAX_ROWS):
        asc.duplicate(bits[r * SOFTMAX_ROWS:], 0, count=r + 1)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _causal(score, triangle, diagonal, cols):
    # Aligned Q and prefix make diagonal a multiple of 16. The whole
    # strip is either visible, hidden, or crosses one 16x16 triangle.
    bits = score.reinterpret_cast(asc.int32)
    if diagonal < 0:
        asc.duplicate(bits, -8388608, count=SOFTMAX_ROWS * cols)
    else:
        # -8388608 = 0xff800000 (FP32 -inf); stride = cols//8 blocks (8 FP32/block).
        stride = cols // 8
        # BinaryRepeatParams: dst/src0/src1_blk=1, dst/src0_rep=stride, src1_rep=2 blocks (16 FP32 triangle row).
        asc.add(score[diagonal:], score[diagonal:], triangle, SOFTMAX_ROWS, SOFTMAX_ROWS,
                asc.BinaryRepeatParams(1, 1, 1, stride, stride, SOFTMAX_ROWS // 8))
        for col in asc.range(diagonal + SOFTMAX_ROWS, cols, 64):
            width = cols - col
            if width > 64:
                width = col * 0 + 64
            asc.duplicate(bits[col:], -8388608, width, SOFTMAX_ROWS, 1, stride)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _whole(scalars, src, maximum: asc.ConstExpr[bool]):
    if maximum:
        asc.whole_reduce_max(scalars, src, mask=64, repeat_time=SOFTMAX_ROWS, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
    else:
        asc.whole_reduce_sum(scalars, src, mask=64, repeat_time=SOFTMAX_ROWS, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _reduce(score, reduced, scalars, cols, maximum: asc.ConstExpr[bool]):
    # Same per-row reduction tree as v1, with all 16 rows in one batch.
    if cols == KV_TILE:
        # 128 repeats (8192/64), mask=64, dst_rep=1, src_blk=1, src_rep=8 -> 16 rows x 64 partials (1024 FP32).
        if maximum:
            asc.block_reduce_max(reduced, score, ELEMENTS // 64, 64, 1, 1, 8)
        else:
            asc.block_reduce_sum(reduced, score, ELEMENTS // 64, 64, 1, 1, 8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _whole(scalars, reduced, maximum)
    elif cols == 64:
        _whole(scalars, score, maximum)
    else:
        stride = cols // 8
        # BinaryRepeatParams: fold first two 64-FP32 stripes into 8-block rows (src_rep=stride = cols//8).
        first = asc.BinaryRepeatParams(1, 1, 1, 8, stride, stride)
        if maximum:
            asc.max(reduced, score, score[64:], 64, SOFTMAX_ROWS, first)
        else:
            asc.add(reduced, score, score[64:], 64, SOFTMAX_ROWS, first)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        fold = asc.BinaryRepeatParams(1, 1, 1, 8, 8, stride)
        for stripe in asc.range(128, cols, 64):
            if maximum:
                asc.max(reduced, reduced, score[stripe:], 64, SOFTMAX_ROWS, fold)
            else:
                asc.add(reduced, reduced, score[stripe:], 64, SOFTMAX_ROWS, fold)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        _whole(scalars, reduced, maximum)


@asc.jit
def _online(prob, score, sums, previous, maxima, alpha, reduced, triangle, diagonal, cols, inner):
    scalars = reduced[REDUCED:]
    count = SOFTMAX_ROWS * cols
    lanes = SOFTMAX_ROWS * 8
    asc.muls(score, score, SCALE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if diagonal < cols:
        _causal(score, triangle, diagonal, cols)
    _reduce(score, reduced, scalars, cols, True)
    asc.brcb(maxima, scalars, SOFTMAX_ROWS // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if inner > 0:
        asc.max(maxima, previous, maxima, count=lanes)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(alpha, previous, maxima, count=lanes)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(alpha, alpha, count=lanes)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(sums, sums, alpha, count=lanes)
    stride = cols // 8
    # BinaryRepeatParams: src1_blk=0 broadcasts 8-FP32 row max across 64 dims; stride = cols//8 blocks/row.
    broadcast = asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1)
    if cols == KV_TILE:
        for i in asc.static_range(KV_TILE // 64):
            asc.sub(score[i * 64:], score[i * 64:], maxima, 64, SOFTMAX_ROWS, broadcast)
    else:
        for stripe in asc.range(0, cols, 64):
            asc.sub(score[stripe:], score[stripe:], maxima, 64, SOFTMAX_ROWS, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(score, score, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(prob, score, asc.RoundMode.CAST_RINT, count=count)
    _reduce(score, reduced, scalars, cols, False)
    if inner > 0:
        # Block reductions are dead once the 16 scalar sums are available.
        asc.brcb(reduced, scalars, SOFTMAX_ROWS // 8, asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(sums, sums, reduced, count=lanes)
    else:
        asc.brcb(sums, scalars, SOFTMAX_ROWS // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _load_score(queue, src, count):
    local = queue.alloc_tensor(asc.float32)
    asc.data_copy(local, src, count=count)
    queue.enque(local)


@asc.jit
def _write_prob(queue, dest, cols):
    ready = queue.deque(asc.bfloat16)
    asc.data_copy(dest, ready, count=SOFTMAX_ROWS * cols)
    queue.free_tensor(ready)


@asc.jit
def _softmax_tile(score_queue, prob_queue, scores, probs, sums, maxima, alpha, reduced, triangle, sub_rows, diagonal,
                  cols, slot, inner):
    _load_score(score_queue, scores, SOFTMAX_ROWS * cols)
    for done in asc.range(0, sub_rows, SOFTMAX_ROWS):
        # Issue MTE2(i+1) and MTE3(i-1) before V(i). Reserve the second
        # output buffer before handing the first one back to the queue.
        if done + SOFTMAX_ROWS < sub_rows:
            _load_score(score_queue, scores[(done + SOFTMAX_ROWS) * cols:], SOFTMAX_ROWS * cols)
        prob = prob_queue.alloc_tensor(asc.bfloat16)
        if done > 0:
            _write_prob(prob_queue, probs[(done - SOFTMAX_ROWS) * cols:], cols)
        score = score_queue.deque(asc.float32)
        current = slot * STATE + done * 8
        prev = (1 - slot) * STATE + done * 8
        _online(prob, score, sums[done * 8:], maxima[prev:], maxima[current:], alpha[current:], reduced, triangle,
                diagonal + done, cols, inner)
        score_queue.free_tensor(score)
        prob_queue.enque(prob)
    _write_prob(prob_queue, probs[(sub_rows - SOFTMAX_ROWS) * cols:], cols)


@asc.jit
def _store(prob_queue, acc, sums, dest, sub_rows):
    # The last probability strip has been handed to MTE3. The same queue
    # owns the V -> MTE3 -> V dependencies for the BF16 output tile.
    out = prob_queue.alloc_tensor(asc.bfloat16)
    # BinaryRepeatParams: src1_blk=0 broadcasts 8-FP32 row sum; 16 blocks = 128 FP32/row.
    params = asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1)
    for half in asc.static_range(2):
        asc.div(acc[half * 64:], acc[half * 64:], sums, 64, sub_rows, params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=sub_rows * 128)
    prob_queue.enque(out)
    ready = prob_queue.deque(asc.bfloat16)
    # Token-major BF16 store: sub_rows x 8 blocks (128 BF16), dst gap = (32 - 1) * 8 = 248 blocks.
    asc.data_copy(dest, ready, asc.DataCopyParams(sub_rows, 8, 0, 248))
    prob_queue.free_tensor(ready)


@asc.jit
def _aiv_path(pipe, scores, probs, partial, out, plan, core, begin, stop, rows, chunks, prefix,
              overlap: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool]):
    score_queue = asc.TQue(asc.TPosition.VECIN, 2)
    prob_queue = asc.TQue(asc.TPosition.VECOUT, 2)
    partial_queue = asc.TQue(asc.TPosition.VECIN, 1)
    acc_buf, sum_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    max_buf, alpha_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    tmp_buf, triangle_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (179264 B total; FP32 = 4 B, BF16 = 2 B): score_queue 2x32768 B, prob_queue 2x16384 B,
    # partial_queue 32768 B, acc 32768 B, sum 2048 B, max/alpha 4096 B each (2 slots), tmp 4160 B, triangle 1024 B.
    pipe.init_buffer(que=score_queue, num=2, len=ELEMENTS * 4)
    pipe.init_buffer(que=prob_queue, num=2, len=ELEMENTS * 2)
    pipe.init_buffer(que=partial_queue, num=1, len=SUB_ROWS * 128 * 4)
    pipe.init_buffer(buf=acc_buf, len=SUB_ROWS * 128 * 4)
    pipe.init_buffer(buf=sum_buf, len=STATE * 4)
    pipe.init_buffer(buf=max_buf, len=PIPE_SLOTS * STATE * 4)
    pipe.init_buffer(buf=alpha_buf, len=PIPE_SLOTS * STATE * 4)
    pipe.init_buffer(buf=tmp_buf, len=(REDUCED + SOFTMAX_ROWS) * 4)
    pipe.init_buffer(buf=triangle_buf, len=SOFTMAX_ROWS * SOFTMAX_ROWS * 4)
    acc, sums = acc_buf.get(asc.float32), sum_buf.get(asc.float32)
    maxima, alpha = max_buf.get(asc.float32), alpha_buf.get(asc.float32)
    reduced, triangle = tmp_buf.get(asc.float32), triangle_buf.get(asc.float32)
    _init_triangle(triangle)
    sub = asc.get_sub_block_idx().cast(asc.int32)
    tile_seq = begin - begin
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = _job(plan, core, job, rows, chunks, prefix, grouped)
        sub_rows = live // 2
        row_offset = sub * sub_rows
        for inner in asc.range(tiles + 1):
            if inner < tiles:
                slot = (tile_seq + inner) % PIPE_SLOTS
                cols = end - inner * KV_TILE
                if cols > KV_TILE:
                    cols = inner * 0 + KV_TILE
                offset = slot * 128 * KV_TILE + row_offset * cols
                diagonal = prefix + start + row_offset - inner * KV_TILE
                asc.cross_core_wait_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _softmax_tile(score_queue, prob_queue, scores[offset:], probs[offset:], sums, maxima, alpha, reduced,
                              triangle, sub_rows, diagonal, cols, slot, inner)
                asc.cross_core_set_flag(PROB_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=2,
                                        pipe=asc.PipeID.PIPE_MTE3)
            if inner > 0:
                prev = (tile_seq + inner - 1) % PIPE_SLOTS
                asc.cross_core_wait_flag(PV_READY_FLAG_BASE + prev * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _accumulate_partial(partial_queue, partial[prev * TILE:], acc, alpha, prev, SUB_ROWS, row_offset,
                                    sub_rows, 128, inner == 1)
                if inner == tiles:
                    row = head // 32 * rows + start + row_offset
                    _store(prob_queue, acc, sums, out[(row * 32 + head % 32) * 128:], sub_rows)
                else:
                    # DONE is posted on MTE3. Order the GM read on MTE2
                    # before it even when there is no final output DMA.
                    # Keep the manual fence above TPipe's low IDs.
                    asc.set_flag(asc.HardEvent.MTE2_MTE3, 3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 3)
                asc.cross_core_set_flag(PV_DONE_FLAG_BASE + prev * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
        if overlap:
            tile_seq = tile_seq + tiles


@asc.jit
def _aic_pipeline(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks,
                  prefix, table_stride, length, packed: asc.ConstExpr[bool], paged: asc.ConstExpr[bool],
                  grouped: asc.ConstExpr[bool]):
    # L1 A1 [131072, 163840) B = [128 KiB, 160 KiB), TILE = 16384 BF16 (32 KiB).
    q1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 131072, TILE)
    pending = asc.array(asc.int32, PIPE_SLOTS, fill_value=0)
    tile_seq = begin - begin
    # L1 Q has its own reverse event, separate from product slots 3,4.
    asc.set_flag(asc.HardEvent.MTE1_MTE2, 5)
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = _job(plan, core, job, rows, chunks, prefix, grouped)
        kv_head = head // 4 % 8
        if paged:
            table_base = head // 32 * table_stride
        else:
            table_base = head // 4 * (prefix + rows) * 128
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 5)
        # Nd2NzParams: (1, live, 128, 0, src_d, 128, 1, 0); src_d=128 packed, 4096 = 32*128 token-major.
        if packed:
            asc.data_copy(q1, query[(head * rows + start) * 128:], asc.Nd2NzParams(1, live, 128, 0, 128, 128, 1, 0))
        else:
            row = head // 32 * rows + start
            asc.data_copy(q1, query[(row * 32 + head % 32) * 128:], asc.Nd2NzParams(1, live, 128, 0, 4096, 128, 1, 0))

        # QK(i+2) follows PV(i) on FIX, so it cannot republish a score
        # before PV has consumed that slot's P. Only the partial needs DONE.
        for inner in asc.range(tiles + 1):
            if inner < tiles:
                slot = (tile_seq + inner) % PIPE_SLOTS
                cols = end - inner * KV_TILE
                if cols > KV_TILE:
                    cols = inner * 0 + KV_TILE
                product(q1, probs, key, scores[slot * 128 * KV_TILE:], pages, zeros, table_base, kv_head,
                        inner * (KV_TILE // 128), length, live, cols, False, paged)
                if inner + 1 == tiles:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 5)
                asc.cross_core_set_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            if inner > 0:
                prev = inner - 1
                pv_slot = (tile_seq + prev) % PIPE_SLOTS
                pv_cols = end - prev * KV_TILE
                if pv_cols > KV_TILE:
                    pv_cols = inner * 0 + KV_TILE
                if pending[pv_slot] != 0:
                    asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=0,
                                             pipe=asc.PipeID.PIPE_S)
                asc.cross_core_wait_flag(PROB_READY_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=0,
                                         pipe=asc.PipeID.PIPE_S)
                product(q1, probs[pv_slot * 128 * KV_TILE:], value, partial[pv_slot * TILE:], pages, zeros, table_base,
                        kv_head, prev * (KV_TILE // 128), length, live, pv_cols, True, paged)
                asc.cross_core_set_flag(PV_READY_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=2,
                                        pipe=asc.PipeID.PIPE_FIX)
                pending[pv_slot] = 1
        tile_seq = tile_seq + tiles
    _finish_aic(pending)
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 5)


@asc.jit
def _aic_path(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks, prefix,
              table_stride, length, packed: asc.ConstExpr[bool], paged: asc.ConstExpr[bool],
              overlap: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool]):
    prime_slots()
    if overlap:
        _aic_pipeline(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks,
                      prefix, table_stride, length, packed, paged, grouped)
    else:
        # Use the original per-job Cube code verbatim for the AIV-only control.
        for job in asc.range(begin, stop):
            task = job
            if grouped:
                head, start, live, end, tiles = _job(plan, core, job, rows, chunks, prefix, grouped)
                task = head * chunks + start // 128
            _task_v1(query, key, value, pages, zeros, scores, probs, partial, task, rows, chunks, prefix, table_stride,
                     length, packed, paged, KV_TILE)
    drain_slots()


# Keep v1's compiler defaults. TQue owns AIV DMA handoffs, explicit flags
# own the manual Cube rings. Forcing the queue rewrite would erase flags.
@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2)
def prefill_v2_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                      pad: asc.GlobalAddress, output: asc.GlobalAddress, score_addr: asc.GlobalAddress,
                      prob_addr: asc.GlobalAddress, partial_addr: asc.GlobalAddress, schedule: asc.GlobalAddress,
                      rows: int, chunks: int, prefix: int, table_stride: int, length: int, packed: asc.ConstExpr[bool],
                      paged: asc.ConstExpr[bool], overlap: asc.ConstExpr[bool], grouped: asc.ConstExpr[bool]):
    core = (asc.get_block_idx() // asc.get_task_ratio()).cast(asc.int32)
    plan = asc.GlobalTensor()
    plan.set_global_buffer(schedule)
    group = core // 4 if grouped else core
    begin, stop = plan.get_value(group), plan.get_value(group + 1)
    scores, probs, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scores.set_global_buffer(score_addr + core * PIPE_SLOTS * 128 * KV_TILE)
    probs.set_global_buffer(prob_addr + core * PIPE_SLOTS * 128 * KV_TILE)
    partial.set_global_buffer(partial_addr + core * PIPE_SLOTS * TILE)
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        out = asc.GlobalTensor()
        out.set_global_buffer(output)
        _aiv_path(pipe, scores, probs, partial, out, plan, core, begin, stop, rows, chunks, prefix, overlap, grouped)
    if asc.ascend_is_aic():
        query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        pages, zeros = asc.GlobalTensor(), asc.GlobalTensor()
        query.set_global_buffer(q)
        key.set_global_buffer(k)
        value.set_global_buffer(v)
        pages.set_global_buffer(table)
        zeros.set_global_buffer(pad)
        _aic_path(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks,
                  prefix, table_stride, length, packed, paged, overlap, grouped)


@asc.jit
def _pair_softmax(sq, pq, scores, probs, pv, sums, maxima, alpha, reduced, triangle, nr, diagonal, cols, lane, inner):
    # The last score strip frees the other input buffer for the previous
    # PV of this head. The same FIFO works for both 32 and 64 live rows.
    count = SOFTMAX_ROWS * cols
    _load_score(sq, scores, count)
    for done in asc.range(0, nr, SOFTMAX_ROWS):
        if done + SOFTMAX_ROWS < nr:
            _load_score(sq, scores[(done + SOFTMAX_ROWS) * cols:], count)
        elif inner > 0:
            asc.cross_core_wait_flag(6 + lane, mode_id=0, pipe=asc.PipeID.PIPE_S)
            _load_score(sq, pv, nr * 128)
            # Publishing P(s) also releases partial(s-2) to the Cube.
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 3)
        prob = pq.alloc_tensor(asc.bfloat16)
        if done > 0:
            _write_prob(pq, probs[(done - SOFTMAX_ROWS) * cols:], cols)
        score = sq.deque(asc.float32)
        current = (2 * (inner % 2) + lane) * STATE + done * 8
        previous = (2 * (1 - inner % 2) + lane) * STATE + done * 8
        _online(prob, score, sums[done * 8:], maxima[previous:], maxima[current:], alpha[current:], reduced, triangle,
                diagonal + done, cols, inner)
        sq.free_tensor(score)
        pq.enque(prob)
    _write_prob(pq, probs[(nr - SOFTMAX_ROWS) * cols:], cols)


@asc.jit
def _pair_vector(pipe, scores, probs, partial, out, plan, core, begin, stop, rows, chunks, prefix):
    sq = asc.TQue(asc.TPosition.VECIN, 2)
    pq = asc.TQue(asc.TPosition.VECOUT, 2)
    acc_buf, sum_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    max_buf, alpha_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    tmp_buf, triangle_buf = asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC)
    # 189504 bytes in UB. Keep separate online state for the two heads.
    #   Breakdown: sq 2x32768 B, pq 2x16384 B, acc 65536 B (2 lanes), sum 4096 B (2 lanes),
    #   max/alpha 8192 B each (2 parities x 2 lanes x 512 FP32), tmp 4160 B, triangle 1024 B.
    pipe.init_buffer(que=sq, num=2, len=ELEMENTS * 4)
    pipe.init_buffer(que=pq, num=2, len=ELEMENTS * 2)
    pipe.init_buffer(buf=acc_buf, len=2 * SUB_ROWS * 128 * 4)
    pipe.init_buffer(buf=sum_buf, len=2 * STATE * 4)
    pipe.init_buffer(buf=max_buf, len=4 * STATE * 4)
    pipe.init_buffer(buf=alpha_buf, len=4 * STATE * 4)
    pipe.init_buffer(buf=tmp_buf, len=(REDUCED + SOFTMAX_ROWS) * 4)
    pipe.init_buffer(buf=triangle_buf, len=SOFTMAX_ROWS * SOFTMAX_ROWS * 4)
    acc, sums = acc_buf.get(asc.float32), sum_buf.get(asc.float32)
    maxima, alpha = max_buf.get(asc.float32), alpha_buf.get(asc.float32)
    reduced, triangle = tmp_buf.get(asc.float32), triangle_buf.get(asc.float32)
    _init_triangle(triangle)
    sub = asc.get_sub_block_idx().cast(asc.int32)
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = pair_job(plan, core, job, rows, chunks, prefix)
        nr = live // 2
        row_offset = sub * nr
        for step in asc.range(2 * tiles + 2):
            inner = step // 2
            lane = step % 2
            pv = partial[lane * TILE + row_offset * 128:]
            state = sums[lane * STATE:]
            if inner < tiles:
                cols = end - inner * KV_TILE
                if cols > KV_TILE:
                    cols = inner * 0 + KV_TILE
                slot = step % PAIR_SLOTS
                offset = slot * 128 * KV_TILE + row_offset * cols
                diagonal = prefix + start + row_offset - inner * KV_TILE
                # Cross-core flags (mode_id=2 intra-core AIC<->AIV): 0/2/4 QK, 1/3/5 P, 6/7 PV.
                asc.cross_core_wait_flag(slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _pair_softmax(sq, pq, scores[offset:], probs[offset:], pv, state, maxima, alpha, reduced, triangle, nr,
                              diagonal, cols, lane, inner)
                asc.cross_core_set_flag(slot * 2 + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
            else:
                asc.cross_core_wait_flag(6 + lane, mode_id=0, pipe=asc.PipeID.PIPE_S)
                _load_score(sq, pv, nr * 128)
            if inner > 0:
                accum = acc[lane * SUB_ROWS * 128:]
                ready = sq.deque(asc.float32)
                if inner == 1:
                    asc.adds(accum, ready, 0.0, count=nr * 128)
                else:
                    params = asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16)
                    factor = alpha[((1 - inner % 2) * 2 + lane) * STATE:]
                    for half in asc.static_range(2):
                        asc.mul(accum[half * 64:], factor, accum[half * 64:], 64, nr, params)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.add(accum, ready, accum, count=nr * 128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                sq.free_tensor(ready)
                if inner == tiles:
                    row = head // 32 * rows + start + row_offset
                    _store(pq, accum, state, out[(row * 32 + head % 32 + lane) * 128:], nr)


@asc.jit(matmul_cube_only=True, auto_sync=False, insert_sync=False, kernel_type=config.KernelType.MIX_AIC_1_2)
def paired_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                  pad: asc.GlobalAddress, output: asc.GlobalAddress, score_addr: asc.GlobalAddress,
                  prob_addr: asc.GlobalAddress, partial_addr: asc.GlobalAddress, schedule: asc.GlobalAddress, rows: int,
                  chunks: int, prefix: int, table_stride: int, length: int):
    core = (asc.get_block_idx() // asc.get_task_ratio()).cast(asc.int32)
    plan = asc.GlobalTensor()
    plan.set_global_buffer(schedule)
    begin, stop = plan.get_value(core // 2), plan.get_value(core // 2 + 1)
    scores, probs, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    scores.set_global_buffer(score_addr + core * PAIR_SLOTS * 128 * KV_TILE)
    probs.set_global_buffer(prob_addr + core * PAIR_SLOTS * 128 * KV_TILE)
    partial.set_global_buffer(partial_addr + core * 2 * TILE)
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        out = asc.GlobalTensor()
        out.set_global_buffer(output)
        _pair_vector(pipe, scores, probs, partial, out, plan, core, begin, stop, rows, chunks, prefix)
    if asc.ascend_is_aic():
        query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        pages, zeros = asc.GlobalTensor(), asc.GlobalTensor()
        query.set_global_buffer(q)
        key.set_global_buffer(k)
        value.set_global_buffer(v)
        pages.set_global_buffer(table)
        zeros.set_global_buffer(pad)
        pair_cube(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks,
                  prefix, table_stride, length)


@lru_cache(maxsize=2)
def _eager_buffers(device, stream_id):
    """One 25 MiB scratch set per stream. All three tensors live for one kernel."""
    # 20 AIC: scores 15 MiB (20*3*128*512 FP32) + probs 7.5 MiB (BF16) + partial 2.5 MiB (20*2*16384 FP32) = 25 MiB.
    scores = torch.empty(CORES * PAIR_SLOTS * 128 * KV_TILE, device=device, dtype=torch.float32)
    probs = torch.empty_like(scores, dtype=torch.bfloat16)
    partial = torch.empty(CORES * PIPE_SLOTS * TILE, device=device, dtype=torch.float32)
    return scores, probs, partial


def _launch(q, key, value, blocks, batch, rows, n, prefix, leading, output, packed, overlap=True, grouped=True,
            paired=False):
    if output is not None and (output.dtype != torch.bfloat16 or output.device != q.device
                               or not output.is_contiguous() or output.numel() != batch * n * 4096):
        raise ValueError("Expected a contiguous BF16 output with 4096 elements per token")
    plan = _plan(rows, prefix, batch, q.device, grouped, paired)
    paged = blocks is not None
    stride = blocks.stride(0) if paged and blocks.ndim == 2 else 0
    length = prefix + leading + n
    pad = q.new_zeros(64 * 128) if paged and length % 64 else q
    stream_id = torch.npu.current_stream().npu_stream
    if paired and not torch.npu.is_current_stream_capturing():
        scores, probs, partial = _eager_buffers(q.device, stream_id)
    else:
        # Keep captured addresses in the graph pool, independent of eager cache eviction.
        slots = PAIR_SLOTS if paired else PIPE_SLOTS
        scores = q.new_empty(CORES * slots * 128 * KV_TILE, dtype=torch.float32)
        probs = q.new_empty(scores.shape)
        partial = q.new_empty(CORES * PIPE_SLOTS * TILE, dtype=torch.float32)
    result = q.new_empty((batch * n, 32, 128)) if output is None else output.view(batch * n, 32, 128)
    out = result if rows == n else q.new_empty((batch, rows, 32, 128))
    stream = ctypes.c_void_p(stream_id)
    args = (q, key, value, blocks if paged else plan, pad, out, scores, probs, partial, plan, rows, (rows + 127) // 128,
            prefix, stride, length)
    if paired:
        paired_kernel[CORES, stream](*args)
    else:
        prefill_v2_kernel[CORES, stream](*args, packed, paged, overlap, grouped)
    if rows != n:
        result.view(batch, n, 32, 128).copy_(out[:, leading:leading + n])
    return result


def attend_packed_heads(qh, kh, vh, n, prefix=0, leading=0, output=None):
    """Pipelined v2 on already gathered head-major operands."""
    qh, kh, vh = _bf16_heads(qh), _bf16_heads(kh), _bf16_heads(vh)
    batch, rows = qh.size(0) // 32, qh.size(1)
    if (not batch or n <= 0 or prefix < 0 or prefix % 64 or leading < 0 or rows % 64 or n + leading > rows
            or qh.shape != (batch * 32, rows, 128) or kh.shape != (batch * 8, prefix + rows, 128)
            or vh.shape != kh.shape or any(t.device != qh.device or not t.is_contiguous() for t in (qh, kh, vh))):
        raise ValueError("Expected contiguous, 64-aligned head-major Q and KV on one device")
    return _launch(qh, kh, vh, None, batch, rows, n, prefix, leading, output, True)


def cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False):
    """Use the original gather, including its long-prefix allocator policy."""
    return _gather_and_attend(q, key, value, blocks, prefix, output, packed_query, attend_packed_heads)


def paged_cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False, overlap=True, grouped=True,
                       paired=True):
    """Direct NZ prefill with the same padding and page-table contract as v1."""
    if (blocks.ndim not in (1, 2) or blocks.stride(-1) != 1 or blocks.dtype not in (torch.int32, torch.int64)
            or blocks.device != q.device or prefix < 0):
        raise ValueError("Expected an integer page table on the query device and a nonnegative prefix")
    batch = blocks.size(0) if blocks.ndim == 2 else 1
    # 128-token NZ page shape: [num_pages, 8 KV heads, 8 C0-stripes, 128 tokens, 16 BF16] (8 * 16 = 128).
    if (not batch or q.ndim != 3 or key.shape[1:] != (8, 8, 128, 16) or not key.size(0) or key.shape != value.shape
            or not q.is_contiguous()
            or any(t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (key, value))):
        raise ValueError("Expected contiguous Q and 128-token BF16 NZ pages on one device")
    n = q.size(1) if packed_query else q.size(0) // batch
    if q.shape != ((batch * 32, n, 128) if packed_query else (batch * n, 32, 128)):
        raise ValueError("Expected 32 query heads per request in the requested layout")
    if not n or blocks.size(-1) < (prefix + n + 127) // 128:
        raise ValueError("Expected positive query length and enough KV page IDs")
    q = _bf16_heads(q)
    leading = prefix % 64
    rows = (leading + n + 63) // 64 * 64
    if rows != n:
        src = q if packed_query else q.view(batch, n, 32, 128)
        padded = q.new_zeros((src.size(0), rows, *src.shape[2:]))
        padded[:, leading:leading + n].copy_(src)
        q = padded
    return _launch(q, key, value, blocks, batch, rows, n, prefix - leading, leading, output, packed_query, overlap,
                   grouped, paired and packed_query and grouped and overlap)
