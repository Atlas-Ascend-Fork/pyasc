# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Chunked 2:1 or 4:1 GQA prefill, adapted from examples/10_fused_infer_attention.

The Cube cores compute QK and PV while two Vector subcores maintain online
softmax statistics and alternate two scratch slots. KV heads are shared in GM.
"""
import ctypes
from functools import lru_cache, partial

import asc
from .raw_prefill_tiles import product, online
import asc.runtime.config as config
import torch

# A 512-column tile keeps the QK/PV Cube work large enough while fitting the
# score, mask, probability, and online-softmax state in AIV UB.
KV_TILE = 512
# Each Vector core normalizes sixteen query rows per work tile.
SOFTMAX_ROWS = 16
# Two slots overlap QK/Softmax(inner) with PV(inner - 1).
PIPE_SLOTS = 2
# Cross-core flags 0..7 are independent of the per-pipe HardEvent IDs.
# Manual AIV fences use ID 3 to leave 0..2 for TPipe and its queues.
FLAGS_PER_SLOT = 2
QK_READY_FLAG_BASE = 0
PROB_READY_FLAG_BASE = 1
PV_READY_FLAG_BASE = PIPE_SLOTS * FLAGS_PER_SLOT
PV_DONE_FLAG_BASE = PV_READY_FLAG_BASE + 1
# Per-slot AIC/AIV handshake:
# AIC QK -> QK_READY -> AIV Softmax -> PROB_READY -> AIC PV
#        -> PV_READY -> AIV accumulation -> PV_DONE -> AIC reuses the slot.
# FP32 row reductions and normalization scratch share one Vector buffer.
SOFTMAX_TMP_BYTES = 4 * 1024


@asc.jit
def _accumulate_partial(partial_queue, partial_gm, acc_state, exp_max_state, slot, max_sub_rows, row_offset, sub_rows,
                        head_dim, is_first):
    partial_local = partial_queue.alloc_tensor(partial_gm.dtype)
    asc.data_copy(
        partial_local,
        partial_gm[row_offset * head_dim:],
        count=sub_rows * head_dim,
    )
    partial_queue.enque(partial_local)
    partial_local = partial_queue.deque(partial_gm.dtype)
    if is_first:
        asc.adds(acc_state, partial_local, 0.0, count=sub_rows * head_dim)
    else:
        # BinaryRepeatParams(dst_blk, src0_blk, src1_blk, dst_rep, src0_rep, src1_rep): src0_blk=0 broadcasts
        # 1 block (8 FP32) of alpha across 64 dims; dst/src1_rep=16 blocks (128 FP32), src0_rep=1 block/row.
        params = asc.BinaryRepeatParams(1, 0, 1, 16, 1, 16)
        alpha = exp_max_state[slot * max_sub_rows * 8:]
        for half in asc.static_range(2):
            asc.mul(acc_state[half * 64:], alpha, acc_state[half * 64:], 64, sub_rows, params)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc_state, partial_local, acc_state, count=sub_rows * head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    partial_queue.free_tensor(partial_local)


@asc.jit
def _normalize_and_store(norm_buf, sum_state, acc_state, out_gm, row, head, sub_rows, head_dim,
                         nz_rows: asc.ConstExpr[int], q_heads: asc.ConstExpr[int] = 32):
    out_tile = norm_buf.get(asc.bfloat16)
    # src1_blk=0 broadcasts 8-FP32 row sum across each 64-FP32 half-row; 16 blocks = 128 FP32/row.
    params = asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1)
    for half in asc.static_range(2):
        asc.div(acc_state[half * 64:], acc_state[half * 64:], sum_state, 64, sub_rows, params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out_tile, acc_state, asc.RoundMode.CAST_RINT, count=sub_rows * head_dim)
    if nz_rows > 0:
        # The FP32 accumulator is dead after the cast. Use its first half
        # to transpose 32/64 rows of eight BF16 blocks, without extra UB.
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        stripes = acc_state.reinterpret_cast(asc.float16)
        # CopyRepeatParams in 32 B blocks: 128 FP16 = 8 blocks/row, 64-row stripe pitch (dst_stride=64).
        order = asc.CopyRepeatParams(dst_stride=64, src_stride=1, dst_repeat_size=1, src_repeat_size=8)
        asc.copy(stripes, out_tile.reinterpret_cast(asc.float16), 128, sub_rows, order)
        asc.set_flag(asc.HardEvent.V_MTE3, 3)
        asc.wait_flag(asc.HardEvent.V_MTE3, 3)
        offset = head * head_dim * nz_rows + row * 16
        # 8 NZ C0-stripes (16 BF16 = 32 B/block), sub_rows blocks/stripe; skip 64-sub_rows (UB) / nz_rows-sub_rows (GM).
        asc.data_copy(out_gm[offset:], stripes.reinterpret_cast(asc.bfloat16),
                      asc.DataCopyParams(8, sub_rows, 64 - sub_rows, nz_rows - sub_rows))
    else:
        asc.set_flag(asc.HardEvent.V_MTE3, 3)
        asc.wait_flag(asc.HardEvent.V_MTE3, 3)
        # Token-major store: sub_rows x 8 blocks (128 BF16), skipping (q_heads - 1) * 8 blocks between tokens.
        asc.data_copy(out_gm[(row * q_heads + head) * head_dim:], out_tile,
                      asc.DataCopyParams(sub_rows, 8, 0, (q_heads - 1) * 8))
    asc.set_flag(asc.HardEvent.MTE3_V, 3)
    asc.wait_flag(asc.HardEvent.MTE3_V, 3)


@asc.jit
def _run_softmax_rows(score_queue, mask_queue, prob_queue, score_src, prob_dst, mask_src, tile_sum, tile_max, tile_exp,
                      shared_tmp, rows, kv_rows, seq_len, scale, inner, use_mask):
    elem_count = rows * kv_rows
    score_local = score_queue.alloc_tensor(asc.float32)
    asc.data_copy(score_local, score_src, count=elem_count)
    score_queue.enque(score_local)
    score_local = score_queue.deque(asc.float32)
    asc.muls(score_local, score_local, scale, count=elem_count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if use_mask:
        mask_local = mask_queue.alloc_tensor(asc.float32)
        # DataCopyParams lengths/strides are in 32 B UB blocks (FP32 = 4 B).
        mask_params = asc.DataCopyParams(block_count=rows, block_len=kv_rows * asc.float32.sizeof() // 32,
                                         src_stride=(seq_len - kv_rows) * asc.float32.sizeof() // 32, dst_stride=0)
        asc.data_copy(mask_local, mask_src, mask_params)
        mask_queue.enque(mask_local)
        mask_local = mask_queue.deque(asc.float32)
        asc.add(score_local, score_local, mask_local, count=elem_count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        mask_queue.free_tensor(mask_local)
    prob_local = prob_queue.alloc_tensor(asc.bfloat16)
    online(prob_local, score_local, tile_sum, tile_max, tile_exp, shared_tmp, rows, kv_rows, inner)
    score_queue.free_tensor(score_local)
    prob_queue.enque(prob_local)
    prob_local = prob_queue.deque(asc.bfloat16)
    asc.data_copy(prob_dst, prob_local, count=elem_count)
    prob_queue.free_tensor(prob_local)


@asc.jit
def _process_aiv_tile(score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                      sum_state, max_state, exp_max_state, acc_state, shared_tmp, core_idx, inner, effective_kv,
                      chunk_row_start, row_offset, sub_rows, seq_len, head_dim, scale, block_rows, max_sub_rows,
                      kv_tile: asc.ConstExpr[int]):
    slot, kv_start = inner % PIPE_SLOTS, inner * kv_tile
    kv_rows = effective_kv - kv_start
    if kv_rows > kv_tile:
        kv_rows = kv_tile + inner * 0
    slot_base = (core_idx * PIPE_SLOTS + slot) * block_rows
    asc.cross_core_wait_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
    # Keep 8192 elements in each Vector work tile for both KV widths.
    softmax_rows = SOFTMAX_ROWS * KV_TILE // kv_tile
    for done in asc.range(0, sub_rows, softmax_rows):
        rows = sub_rows - done
        if rows > softmax_rows:
            rows = softmax_rows + done * 0
        gm_row = row_offset + done
        mask_offset = inner - inner
        use_mask = kv_start + kv_rows > chunk_row_start
        if use_mask:
            mask_offset = (block_rows + chunk_row_start + gm_row - kv_start) * kv_tile
        _run_softmax_rows(score_queue, mask_queue, prob_queue, score_gm[slot_base * kv_tile + gm_row * kv_rows:],
                          prob_gm[slot_base * kv_tile + gm_row * kv_rows:], mask_gm[mask_offset:], sum_state[done * 8:],
                          max_state[done * 8:], exp_max_state[(slot * max_sub_rows + done) * 8:], shared_tmp, rows,
                          kv_rows, kv_tile, scale, inner, use_mask)
    # mode_id=2 on cross_core_set_flag signals intra-core AIC<->AIV sync (MIX_AIC_1_2).
    asc.cross_core_set_flag(PROB_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    if inner >= 1:
        pv_inner, pv_slot = inner - 1, (inner - 1) % PIPE_SLOTS
        pv_base = (core_idx * PIPE_SLOTS + pv_slot) * block_rows
        asc.cross_core_wait_flag(PV_READY_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
        _accumulate_partial(partial_queue, partial_gm[pv_base * head_dim:], acc_state, exp_max_state, pv_slot,
                            max_sub_rows, row_offset, sub_rows, head_dim, pv_inner == 0)
        asc.cross_core_set_flag(PV_DONE_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)


@asc.jit
def _finish_aiv_task(pipe, partial_queue, partial_gm, exp_max_state, acc_state, norm_buf, sum_state, out_gm, core_idx,
                     q_row_start, row_offset, sub_rows, head_dim, block_rows, max_sub_rows, inner_blocks, seq_len, tmp,
                     nz_rows: asc.ConstExpr[int], q_heads: asc.ConstExpr[int] = 32):
    flush_start = inner_blocks - 1
    # Keep the initializer as a runtime PlainValue, matching pv_slot below.
    last_slot = inner_blocks * 0
    for pv_inner in asc.range(flush_start, inner_blocks):
        pv_slot = pv_inner % PIPE_SLOTS
        pv_base = (core_idx * PIPE_SLOTS + pv_slot) * block_rows
        asc.cross_core_wait_flag(PV_READY_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
        _accumulate_partial(partial_queue, partial_gm[pv_base * head_dim:], acc_state, exp_max_state, pv_slot,
                            max_sub_rows, row_offset, sub_rows, head_dim, pv_inner == 0)
        if pv_inner + 1 < inner_blocks:
            asc.cross_core_set_flag(PV_DONE_FLAG_BASE + pv_slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
        last_slot = pv_slot
    head = q_row_start // seq_len
    row = head // q_heads * seq_len + q_row_start % seq_len + row_offset
    _normalize_and_store(norm_buf, sum_state, acc_state, out_gm, row, head % q_heads, sub_rows, head_dim, nz_rows,
                         q_heads)
    asc.cross_core_set_flag(PV_DONE_FLAG_BASE + last_slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)


@asc.jit
def _run_aiv_task(pipe, score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                  out_gm, sum_state, max_state, exp_max_state, acc_state, shared_tmp, norm_buf, core_idx, task_idx,
                  seq_len, head_dim, scale, block_rows, chunks_per_head, max_sub_rows, sub_idx, prefix,
                  kv_tile: asc.ConstExpr[int], nz_rows: asc.ConstExpr[int], q_heads: asc.ConstExpr[int] = 32):
    head_idx = task_idx // chunks_per_head
    chunk_idx = task_idx - head_idx * chunks_per_head
    chunk_row_start = chunk_idx * block_rows
    q_rows = seq_len - chunk_row_start
    if q_rows > block_rows:
        q_rows = block_rows + task_idx * 0
    effective_kv = prefix + chunk_row_start + q_rows
    q_row_start = head_idx * seq_len + chunk_row_start
    first_rows = (q_rows + 1) // 2
    row_offset = sub_idx * first_rows
    sub_rows = first_rows + sub_idx * (q_rows - first_rows * 2)
    inner_blocks = (effective_kv + kv_tile - 1) // kv_tile
    for inner in asc.range(inner_blocks):
        _process_aiv_tile(score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                          sum_state, max_state, exp_max_state, acc_state, shared_tmp, core_idx, inner, effective_kv,
                          prefix + chunk_row_start, row_offset, sub_rows, seq_len + prefix, head_dim, scale, block_rows,
                          max_sub_rows, kv_tile)
    _finish_aiv_task(pipe, partial_queue, partial_gm, exp_max_state, acc_state, norm_buf, sum_state, out_gm, core_idx,
                     q_row_start, row_offset, sub_rows, head_dim, block_rows, max_sub_rows, inner_blocks, seq_len,
                     shared_tmp, nz_rows, q_heads)


@asc.jit
def _aiv_path(pipe, mask, out, score_addr, prob_addr, partial_addr, core_idx, task_begin, task_end, seq_len, head_dim,
              scale, block_rows, chunks_per_head, prefix, descriptors, ragged: asc.ConstExpr,
              kv_tile: asc.ConstExpr[int], nz_rows: asc.ConstExpr[int], q_heads: asc.ConstExpr[int] = 32):
    score_queue, mask_queue = (asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECIN, 1))
    partial_queue, prob_queue = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    sum_buf, max_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    exp_max_buf, acc_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    norm_buf, tmp_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    # UB layout for block_rows=128 (max_sub_rows=64), head_dim=128 (176128 B = 172 KiB total; tile_bytes=16384 B):
    #   score/mask queues: 32768 B each (FP32); partial_queue: 32768 B; prob_queue: 16384 B (BF16);
    #   sum/max: 2048 B each (8 broadcast FP32/row); exp_max: 4096 B; acc: 32768 B; norm: 16384 B; tmp: 4096 B.
    max_sub_rows = (block_rows + 1) // 2
    tile_bytes = SOFTMAX_ROWS * KV_TILE * asc.bfloat16.sizeof()
    pipe.init_buffer(que=score_queue, num=1, len=2 * tile_bytes)
    pipe.init_buffer(que=mask_queue, num=1, len=2 * tile_bytes)
    pipe.init_buffer(que=partial_queue, num=1, len=max_sub_rows * head_dim * asc.float32.sizeof())
    pipe.init_buffer(que=prob_queue, num=1, len=tile_bytes)
    pipe.init_buffer(buf=sum_buf, len=max_sub_rows * 8 * asc.float32.sizeof())
    pipe.init_buffer(buf=max_buf, len=max_sub_rows * 8 * asc.float32.sizeof())
    pipe.init_buffer(buf=exp_max_buf, len=PIPE_SLOTS * max_sub_rows * 8 * asc.float32.sizeof())
    pipe.init_buffer(buf=acc_buf, len=max_sub_rows * head_dim * asc.float32.sizeof())
    pipe.init_buffer(buf=norm_buf, len=max_sub_rows * head_dim * asc.bfloat16.sizeof())
    pipe.init_buffer(buf=tmp_buf, len=SOFTMAX_TMP_BYTES)
    sum_state, max_state = sum_buf.get(asc.float32), max_buf.get(asc.float32)
    exp_max_state = exp_max_buf.get(asc.float32)
    acc_state, shared_tmp = acc_buf.get(asc.float32), tmp_buf.get(asc.uint8)
    score_gm, prob_gm, partial_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    mask_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    score_gm.set_global_buffer(score_addr)
    prob_gm.set_global_buffer(prob_addr)
    partial_gm.set_global_buffer(partial_addr)
    mask_gm.set_global_buffer(mask)
    out_gm.set_global_buffer(out)
    sub_idx = asc.get_sub_block_idx()
    for job in asc.range(task_begin, task_end):
        task_idx = job
        if ragged:
            # Ragged task_plan record: 6 int32s = (task_idx, qbase, kvbase, seq_len, prefix, chunks_per_head).
            task_idx = descriptors.get_value(job * 6)
            qbase = descriptors.get_value(job * 6 + 1)
            seq_len = descriptors.get_value(job * 6 + 3)
            prefix = descriptors.get_value(job * 6 + 4)
            chunks_per_head = descriptors.get_value(job * 6 + 5)
            out_gm.set_global_buffer(out + qbase * q_heads * 128)
        _run_aiv_task(pipe, score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                      out_gm, sum_state, max_state, exp_max_state, acc_state, shared_tmp, norm_buf, core_idx, task_idx,
                      seq_len, head_dim, scale, block_rows, chunks_per_head, max_sub_rows, sub_idx, prefix, kv_tile,
                      nz_rows, q_heads)


@asc.jit
def _run_pv(prob_gm, value_gm, partial_gm, q_rows, head_dim, kv_rows, slot):
    asc.cross_core_wait_flag(PROB_READY_FLAG_BASE + (slot % PIPE_SLOTS) * FLAGS_PER_SLOT, mode_id=0,
                             pipe=asc.PipeID.PIPE_S)
    product(prob_gm, value_gm, partial_gm, q_rows, head_dim, kv_rows, True)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.cross_core_set_flag(PV_READY_FLAG_BASE + (slot % PIPE_SLOTS) * FLAGS_PER_SLOT, mode_id=2,
                            pipe=asc.PipeID.PIPE_FIX)


@asc.jit
def _flush_pv_tiles(pending, prob_gm, v_gm, partial_gm, core_idx, head_row_start, q_rows, effective_kv, head_dim,
                    block_rows, inner_blocks):
    flush_start = inner_blocks - 1
    for flush in asc.range(flush_start, inner_blocks):
        slot, kv_start = flush % PIPE_SLOTS, flush * KV_TILE
        kv_rows = effective_kv - kv_start
        if kv_rows > KV_TILE:
            kv_rows = KV_TILE + flush * 0
        slot_base = (core_idx * PIPE_SLOTS + slot) * block_rows
        if pending[slot] != 0:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
            pending[slot] = 0
        _run_pv(prob_gm[slot_base * KV_TILE:], v_gm[(head_row_start + kv_start) * head_dim:],
                partial_gm[slot_base * head_dim:], q_rows, head_dim, kv_rows, flush)
        pending[slot] = 1
    for slot in asc.static_range(PIPE_SLOTS):
        if pending[slot] != 0:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
            pending[slot] = 0


@asc.jit
def _run_aic_task(pending, q_gm, k_gm, v_gm, score_gm, prob_gm, partial_gm, core_idx, task_idx, seq_len, head_dim,
                  block_rows, chunks_per_head, prefix, q_heads: asc.ConstExpr[int]):
    head_idx = task_idx // chunks_per_head
    chunk_idx = task_idx - head_idx * chunks_per_head
    chunk_row_start = chunk_idx * block_rows
    q_rows = seq_len - chunk_row_start
    if q_rows > block_rows:
        q_rows = block_rows + task_idx * 0
    effective_kv = prefix + chunk_row_start + q_rows
    head_row_start = head_idx // (q_heads // 8) * (seq_len + prefix)
    q_row_start = head_idx * seq_len + chunk_row_start
    inner_blocks = (effective_kv + KV_TILE - 1) // KV_TILE
    for inner in asc.range(inner_blocks):
        slot, kv_start = inner % PIPE_SLOTS, inner * KV_TILE
        kv_rows = effective_kv - kv_start
        if kv_rows > KV_TILE:
            kv_rows = KV_TILE + inner * 0
        slot_base = (core_idx * PIPE_SLOTS + slot) * block_rows
        product(q_gm[q_row_start * head_dim:], k_gm[(head_row_start + kv_start) * head_dim:],
                score_gm[slot_base * KV_TILE:], q_rows, kv_rows, head_dim, False)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        asc.cross_core_set_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        if inner >= 1:
            prev_start, prev_slot = (inner - 1) * KV_TILE, (inner - 1) % PIPE_SLOTS
            prev_rows = effective_kv - prev_start
            if prev_rows > KV_TILE:
                prev_rows = KV_TILE + inner * 0
            prev_base = (core_idx * PIPE_SLOTS + prev_slot) * block_rows
            if pending[prev_slot] != 0:
                asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + prev_slot * FLAGS_PER_SLOT, mode_id=0,
                                         pipe=asc.PipeID.PIPE_S)
                pending[prev_slot] = 0
            _run_pv(prob_gm[prev_base * KV_TILE:], v_gm[(head_row_start + prev_start) * head_dim:],
                    partial_gm[prev_base * head_dim:], q_rows, head_dim, prev_rows, inner - 1)
            pending[prev_slot] = 1
    _flush_pv_tiles(pending, prob_gm, v_gm, partial_gm, core_idx, head_row_start, q_rows, effective_kv, head_dim,
                    block_rows, inner_blocks)


@asc.jit
def _finish_aic(pending):
    for slot in asc.static_range(PIPE_SLOTS):
        if pending[slot] != 0:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)


@asc.jit
def _aic_path(q, k, v, score_addr, prob_addr, partial_addr, core_idx, task_begin, task_end, seq_len, head_dim,
              block_rows, chunks_per_head, prefix, descriptors, ragged: asc.ConstExpr, q_heads: asc.ConstExpr[int]):
    q_gm, k_gm, v_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score_gm, prob_gm, partial_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    q_gm.set_global_buffer(q)
    k_gm.set_global_buffer(k)
    v_gm.set_global_buffer(v)
    score_gm.set_global_buffer(score_addr)
    prob_gm.set_global_buffer(prob_addr)
    partial_gm.set_global_buffer(partial_addr)
    pending = asc.array(asc.int32, PIPE_SLOTS, fill_value=0)
    for job in asc.range(task_begin, task_end):
        task_idx = job
        if ragged:
            # Ragged task_plan: 6 int32s/job; kvbase * 1024 = kvbase * 8 KV heads * 128 head_dim.
            task_idx = descriptors.get_value(job * 6)
            qbase = descriptors.get_value(job * 6 + 1)
            kvbase = descriptors.get_value(job * 6 + 2)
            seq_len = descriptors.get_value(job * 6 + 3)
            prefix = descriptors.get_value(job * 6 + 4)
            chunks_per_head = descriptors.get_value(job * 6 + 5)
            q_gm.set_global_buffer(q + qbase * q_heads * 128)
            k_gm.set_global_buffer(k + kvbase * 1024)
            v_gm.set_global_buffer(v + kvbase * 1024)
        _run_aic_task(pending, q_gm, k_gm, v_gm, score_gm, prob_gm, partial_gm, core_idx, task_idx, seq_len, head_dim,
                      block_rows, chunks_per_head, prefix, q_heads)
    _finish_aic(pending)


@asc.jit(
    matmul_cube_only=True,
    kernel_type=config.KernelType.MIX_AIC_1_2,
)
def fused_infer_attention_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress,
                                 mask: asc.GlobalAddress, out: asc.GlobalAddress, score_gm: asc.GlobalAddress,
                                 prob_gm: asc.GlobalAddress, partial_gm: asc.GlobalAddress,
                                 task_starts: asc.GlobalAddress, task_ends: asc.GlobalAddress, seq_len: int,
                                 head_dim: asc.ConstExpr[int], scale: asc.ConstExpr[float],
                                 block_rows: asc.ConstExpr[int], chunks_per_head: int, prefix: int,
                                 task_plan: asc.GlobalAddress, ragged: asc.ConstExpr[bool],
                                 nz_rows: asc.ConstExpr[int] = 0, q_heads: asc.ConstExpr[int] = 32):
    core_idx = asc.get_block_idx() // asc.get_task_ratio()
    starts_gm, ends_gm = asc.GlobalTensor(), asc.GlobalTensor()
    starts_gm.set_global_buffer(task_starts)
    ends_gm.set_global_buffer(task_ends)
    task_begin = starts_gm.get_value(core_idx)
    task_end = ends_gm.get_value(core_idx)
    descriptors = asc.GlobalTensor()
    descriptors.set_global_buffer(task_plan)
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        if task_begin < task_end:
            _aiv_path(pipe, mask, out, score_gm, prob_gm, partial_gm, core_idx, task_begin, task_end, seq_len, head_dim,
                      scale, block_rows, chunks_per_head, prefix, descriptors, ragged, KV_TILE, nz_rows, q_heads)
    if asc.ascend_is_aic():
        if task_begin < task_end:
            _aic_path(q, k, v, score_gm, prob_gm, partial_gm, core_idx, task_begin, task_end, seq_len, head_dim,
                      block_rows, chunks_per_head, prefix, descriptors, ragged, q_heads)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def causal_mask_kernel(mask: asc.GlobalAddress, kv_tile: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    gm = asc.GlobalTensor()
    gm.set_global_buffer(mask + row * kv_tile)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout: kv_tile FP32 = kv_tile * 4 B (2048 B for 512, 4096 B for 1024).
    pipe.init_buffer(buf, kv_tile * 4)
    values = buf.get(asc.float32)
    bits = values.reinterpret_cast(asc.int32)
    # 0xff800000 encodes negative infinity in FP32.
    asc.duplicate(bits, -8388608, count=kv_tile)
    # row = block_rows(128) + (q_pos - kv_start); visible count is (q_pos - kv_start) + 1 = row - 127.
    limit = row - 127
    if limit < 0:
        limit = row * 0
    if limit > kv_tile:
        limit = row * 0 + kv_tile
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Round down to 16 FP32 (64 B) for vector duplicate; fill the 0..15 scalar tail below.
    aligned = limit // 16 * 16
    if aligned > 0:
        asc.duplicate(bits, 0, count=aligned)
    asc.set_flag(asc.HardEvent.V_S, 3)
    asc.wait_flag(asc.HardEvent.V_S, 3)
    for i in asc.range(aligned, limit):
        bits.set_value(i, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 3)
    asc.wait_flag(asc.HardEvent.S_MTE3, 3)
    asc.set_flag(asc.HardEvent.V_MTE3, 3)
    asc.wait_flag(asc.HardEvent.V_MTE3, 3)
    asc.data_copy(gm, values, count=kv_tile)


@lru_cache(maxsize=4)
def _constants(device, kv_tile=KV_TILE):
    rows = 128
    # Only tiles crossing the causal diagonal use the mask. Its row index is
    # the distance of the query from this KV tile, offset by one query block.
    mask = torch.empty((kv_tile + 2 * rows, kv_tile), device=device, dtype=torch.float32)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    causal_mask_kernel[len(mask), stream](mask, kv_tile)
    return mask


@lru_cache(maxsize=64)
def _geometry(rows, prefix, device, batch=1, kv_tile=KV_TILE, *, q_heads=32):
    block_rows = 128
    chunks = (rows + block_rows - 1) // block_rows
    tasks = batch * q_heads * chunks
    # Cap at 20 AIC cores (Ascend 910B4).
    cores = min(20, tasks)
    costs = [
        min(block_rows, rows - i % chunks * block_rows) *
        ((prefix + min(rows, (i % chunks + 1) * block_rows) + kv_tile - 1) // kv_tile) for i in range(tasks)
    ]
    total = sum(costs)
    starts = [0]
    cost = 0
    index = 0
    for core in range(1, cores):
        while index < tasks and (cost + costs[index]) * cores <= total * core:
            cost += costs[index]
            index += 1
        starts.append(index)
    bounds = torch.tensor(starts + [tasks], device=device, dtype=torch.int32)
    return cores, chunks, bounds, _constants(device, kv_tile)


@asc.jit
def read_page_rows(raw, address, offset, valid, nz: asc.ConstExpr):
    src = asc.GlobalTensor()
    src.set_global_buffer(address + offset)
    if nz:
        # NZ page [8 stripes, 128 tokens, 16 BF16]: 2048 BF16/stripe; copy 1 block (32 B)/row, dst gap = 7 blocks.
        for d in asc.static_range(8):
            asc.data_copy(raw[d * 16:], src[d * 2048:], asc.DataCopyParams(valid, 1, 0, 7))
    else:
        # ND page [page_size, 8 KV heads, 128 BF16]: 8 blocks/row, src gap = (8 - 1) * 8 = 56 blocks.
        asc.data_copy(raw, src, asc.DataCopyParams(valid, 8, 56, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_heads(query: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress, pages: asc.GlobalAddress,
               q_out: asc.GlobalAddress, k_out: asc.GlobalAddress, v_out: asc.GlobalAddress, qrows: int, qstride: int,
               length: int, kstride: int, page_size: asc.ConstExpr[int], lane_offset: int, table_stride: int,
               nz: asc.ConstExpr[bool], tile_rows: asc.ConstExpr[int], q_heads: asc.ConstExpr[int]):
    lane = asc.get_block_idx() + lane_offset
    qtiles = qstride // tile_rows
    ktiles = kstride // tile_rows
    # 16 KV tiles = 8 K heads + 8 V heads per request; head_dim=128 (BF16 = 2 B).
    per_request = q_heads * qtiles + 16 * ktiles
    request = lane // per_request
    lane = lane % per_request
    src, dst, table = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    table.set_global_buffer(pages + request * table_stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout: raw [0:tile_rows*128] BF16 (tile_rows * 256 B: 16384 B for 64 rows, 4096 B for 16 rows).
    pipe.init_buffer(buf, tile_rows * 128 * 2)
    raw = buf.get(asc.bfloat16)
    valid = lane - lane
    if lane < q_heads * qtiles:
        head = lane // qtiles
        start = (lane % qtiles) * tile_rows
        valid = qrows - start
        if valid > 0:
            if valid > tile_rows:
                valid = lane - lane + tile_rows
            src.set_global_buffer(query + ((request * qrows + start) * q_heads + head) * 128)
            asc.data_copy(raw, src, asc.DataCopyParams(valid, 8, (q_heads - 1) * 8, 0))
    else:
        item = lane - q_heads * qtiles
        head = item // ktiles
        start = item % ktiles * tile_rows
        valid = length - start
        h = head % 8
        if valid > 0:
            if valid > tile_rows:
                valid = lane - lane + tile_rows
            page = table.get_value(start // page_size)
            offset = ((page * page_size + start % page_size) * 8 + h) * 128
            # NZ page-head: 8 * 128 * 16 = 16384 BF16, 16 BF16 per row within the first C0-stripe.
            if nz:
                offset = (page * 8 + h) * 16384 + start % 128 * 16
            if head < 8:
                read_page_rows(raw, key, offset, valid, nz)
            else:
                read_page_rows(raw, value, offset, valid, nz)
    asc.set_flag(asc.HardEvent.MTE2_V, 3)
    asc.wait_flag(asc.HardEvent.MTE2_V, 3)
    if valid <= 0:
        asc.duplicate(raw.reinterpret_cast(asc.float16), 0.0, count=tile_rows * 128)
    else:
        if valid < tile_rows:
            asc.duplicate(raw[valid * 128:].reinterpret_cast(asc.float16), 0.0, count=(tile_rows - valid) * 128)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 3)
    asc.set_flag(asc.HardEvent.V_MTE3, 3)
    asc.wait_flag(asc.HardEvent.V_MTE3, 3)
    if lane < q_heads * qtiles:
        head = lane // qtiles
        start = lane % qtiles * tile_rows
        dst.set_global_buffer(q_out + ((request * q_heads + head) * qstride + start) * 128)
        asc.data_copy(dst, raw, count=tile_rows * 128)
    else:
        item = lane - q_heads * qtiles
        off = ((request * 8 + item // ktiles % 8) * kstride + item % ktiles * tile_rows) * 128
        if item < 8 * ktiles:
            dst.set_global_buffer(k_out + off)
            asc.data_copy(dst, raw, count=tile_rows * 128)
        else:
            dst.set_global_buffer(v_out + off)
            asc.data_copy(dst, raw, count=tile_rows * 128)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _convert_heads(src: asc.GlobalAddress, dst: asc.GlobalAddress, size: int):
    x, y = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src)
    y.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B; 1024-elem chunk): raw [0:1024] FP16 (2048 B at byte 0),
    # values [512:1536] FP32 (4096 B at byte 2048), rounded [3072:4096] BF16 (2048 B at byte 6144).
    pipe.init_buffer(buf, 8192)
    raw = buf.get(asc.float16)
    values = buf.get(asc.float32)[512:]
    rounded = buf.get(asc.bfloat16)[3072:]
    for start in asc.range(asc.get_block_idx() * 1024, size, asc.get_block_num() * 1024):
        count = size - start
        if count > 1024:
            count = start - start + 1024
        asc.data_copy(raw, x[start:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V, 3)
        asc.wait_flag(asc.HardEvent.MTE2_V, 3)
        asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, values, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 3)
        asc.wait_flag(asc.HardEvent.V_MTE3, 3)
        asc.data_copy(y[start:], rounded, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _bf16_heads(heads):
    if heads.dtype == torch.bfloat16:
        return heads
    if heads.dtype != torch.float16 or heads.shape[-1] != 128 or not heads.is_contiguous():
        raise ValueError("Expected contiguous BF16 or FP16 head-major operands of width 128")
    out = torch.empty_like(heads, dtype=torch.bfloat16)
    if heads.numel():
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        # Up to 40 AIV cores (Ascend 910B4), 1024 elems per core iteration.
        _convert_heads[min(40, (heads.numel() + 1023) // 1024), stream](heads, out, heads.numel())
    return out


def cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False, nz_output=False, gqa_ratio=4):
    """Compute equal-length request chunks using their individual page tables."""
    if gqa_ratio not in (2, 4):
        raise ValueError("Expected 2:1 or 4:1 GQA")
    attend = partial(attend_packed_heads, nz_output=nz_output, gqa_ratio=gqa_ratio)
    return _gather_and_attend(q, key, value, blocks, prefix, output, packed_query, attend, 8 * gqa_ratio)


def _gather_and_attend(q, key, value, blocks, prefix, output, packed_query, attend, q_heads=32):
    """Share the original gather and allocator behavior for controlled A/B runs."""
    batch = 1 if blocks.ndim == 1 else blocks.shape[0]
    if packed_query:
        q = _bf16_heads(q)
        n = q.shape[1]
        if q.shape != (batch * q_heads, n, 128) or q.dtype != torch.bfloat16 or n % 64 or prefix % 64:
            raise ValueError("Expected aligned head-major BF16 queries")
    else:
        n, remainder = divmod(len(q), batch)
        if remainder or q.shape[1:] != (q_heads, 128):
            raise ValueError("Expected token-major Qwen3 queries")
    if prefix < 0 or not n:
        raise ValueError("Expected a nonnegative prefix and positive Qwen3 query length")
    # Add at most 63 ignored query rows so all Cube tails and DMA strides align.
    leading = prefix % 64
    rows = (leading + n + 63) // 64 * 64
    aligned_prefix = prefix - leading
    nz = key.ndim == 5
    page_size = 128 if nz else key.shape[1]
    if page_size % 16:
        raise ValueError("The dense Cube path needs 16-aligned cache pages")
    if leading:
        padded = q.new_zeros((batch, n + leading, q_heads, 128))
        padded[:, leading:].copy_(q.view(batch, n, q_heads, 128))
        q = padded
    kstride = rows + aligned_prefix
    qh = q if packed_query else q.new_empty((batch * q_heads, rows, 128), dtype=torch.bfloat16)
    kh = qh.new_empty((batch * 8, kstride, 128))
    vh = torch.empty_like(kh)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Both padded strides are multiples of 64. An NZ tile stays within its
    # 128-row physical page even when the final transfer has fewer valid rows.
    tile_rows = 64 if nz else 16
    # A zero query stride schedules only KV gathers when prepare_rows already
    # emitted the BF16 query in the order consumed by the Cube.
    qstride = 0 if packed_query else rows
    query_source = key if packed_query else q  # Unused BF16 source when only KV tiles are scheduled.
    tiles = batch * (q_heads * qstride + 16 * kstride) // tile_rows
    table_stride = blocks.stride(0) if blocks.ndim == 2 else 0
    # Cap grid size at 65535 (uint16 launch limit per kernel call).
    for begin in range(0, tiles, 65535):
        pack_heads[min(tiles - begin, 65535),
                   stream](query_source, key, value, blocks, qh, kh, vh, n + leading, qstride, prefix + n, kstride,
                           page_size, begin, table_stride, nz, tile_rows, q_heads)
    result = attend(qh, kh, vh, n, aligned_prefix, leading, output)
    # Long chunked prefills allocate large temporary K/V gather buffers per layer.
    # Synchronizing the stream for >8K spans prevents expandable_segments allocator
    # retry thrashing across 36 asynchronously queued layers without affecting <=8K.
    if kstride > 8192 and not torch.npu.is_current_stream_capturing():
        torch.npu.current_stream().synchronize()
    return result


def attend_packed_heads(qh, kh, vh, n, prefix=0, leading=0, output=None, *, nz_output=False, gqa_ratio=4):
    """Write token-major BF16 or one dense [q_heads*8, batch*n, 16] NZ tensor."""
    qh, kh, vh = _bf16_heads(qh), _bf16_heads(kh), _bf16_heads(vh)
    q_heads = 8 * gqa_ratio
    if gqa_ratio not in (2, 4) or qh.size(0) % q_heads or qh.size(0) != kh.size(0) * gqa_ratio or kh.shape != vh.shape:
        raise ValueError("Expected 8 KV heads and 16 or 32 query heads per request")
    batch, rows = qh.size(0) // q_heads, qh.size(1)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # NZ output requires 64-aligned unpadded rows up to 8192 total tokens.
    if nz_output and (n != rows or leading or n % 64 or not 0 < batch * n <= 8192 or
                      (output is not None and not output.is_contiguous())):
        raise ValueError("NZ attention requires an entire aligned, unpadded output")
    cores, chunks, bounds, mask = _geometry(rows, prefix, qh.device, batch, q_heads=q_heads)
    scores = qh.new_empty(cores * PIPE_SLOTS * 128 * KV_TILE, dtype=torch.float32)
    probs = qh.new_empty(scores.shape, dtype=torch.bfloat16)
    partial = qh.new_empty(cores * PIPE_SLOTS * 128 * 128, dtype=torch.float32)
    shape = (batch * n, q_heads, 128)
    result = qh.new_empty(shape) if output is None else output.view(shape)
    out = result if n == rows else result.new_empty((batch, rows, q_heads, 128))
    # Trailing args: seq_len=rows, head_dim=128, scale=128**-0.5, block_rows=128, chunks, prefix, task_plan=bounds,
    # ragged=False, nz_rows=(batch*n if nz_output else 0), q_heads.
    fused_infer_attention_kernel[cores, stream](
        qh,
        kh,
        vh,
        mask,
        out,
        scores,
        probs,
        partial,
        bounds,
        bounds[1:],
        rows,
        128,
        128**-0.5,
        128,
        chunks,
        prefix,
        bounds,
        False,
        batch * n if nz_output else 0,
        q_heads,
    )
    if n != rows:
        result.view(batch, n, q_heads, 128).copy_(out[:, leading:leading + n])
    return result
