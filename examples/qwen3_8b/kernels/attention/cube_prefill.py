# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Chunked 4:1 GQA prefill, adapted from examples/10_fused_infer_attention.

The Cube cores compute QK and PV while two Vector subcores maintain online
softmax statistics and alternate two scratch slots. KV heads are shared in GM.
"""
import ctypes
from functools import lru_cache

import asc
import asc.lib.host as host
import asc.runtime.config as config
import torch

from kernels.gemm.prefill_matmul import device_plan

# A 512-column tile keeps the QK/PV Cube work large enough while fitting the
# score, mask, probability, and online-softmax state in AIV UB.
KV_TILE = 512
# SoftmaxFlashV2 processes sixteen query rows per call on each Vector core.
SOFTMAX_ROWS = 16
# Two slots overlap QK/Softmax(inner) with PV(inner - 1).
PIPE_SLOTS = 2
# Vector instructions allow at most 255 repeats on the target architecture.
MAX_VECTOR_REPEATS = 255
# Two slots use eight distinct event IDs, all within the A2 range [0, 10].
FLAGS_PER_SLOT = 2
QK_READY_FLAG_BASE = 0
PROB_READY_FLAG_BASE = 1
PV_READY_FLAG_BASE = PIPE_SLOTS * FLAGS_PER_SLOT
PV_DONE_FLAG_BASE = PV_READY_FLAG_BASE + 1
# Per-slot AIC/AIV handshake:
# AIC QK -> QK_READY -> AIV Softmax -> PROB_READY -> AIC PV
#        -> PV_READY -> AIV accumulation -> PV_DONE -> AIC reuses the slot.
# Reserve 37,376 bytes for a 16x512 FP16 softmax tile and reuse it for output conversion.
SOFTMAX_TMP_BYTES = 37376
# Two Matmul instances each receive half of this workspace.
WORKSPACE_BYTES = 16 * 1024 * 1024
# SoftmaxFlashV2 stores eight float reduction values for each score row.
SOFTMAX_REDUCE_LANES = 8
# Vector division broadcasts sixteen half denominators for each output row.
NORMALIZE_BROADCAST_LANES = 16
# Two float broadcast regions plus one half denominator region use 96 bytes.
NORM_BYTES_PER_SUB_ROW = (2 * SOFTMAX_REDUCE_LANES * asc.float32.sizeof() +
                          NORMALIZE_BROADCAST_LANES * asc.float16.sizeof())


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
        params = asc.BinaryRepeatParams(
            dst_blk_stride=1,
            src0_blk_stride=0,
            src1_blk_stride=1,
            dst_rep_stride=head_dim // 16,
            src0_rep_stride=1,
            src1_rep_stride=head_dim // 16,
        )
        pv_exp = exp_max_state[slot * max_sub_rows * 16:]
        asc.mul(acc_state, pv_exp, acc_state, head_dim, sub_rows, params)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(acc_state, partial_local, acc_state, count=sub_rows * head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    partial_queue.free_tensor(partial_local)


@asc.jit
def _normalize_and_store(pipe, norm_buf, sum_state, acc_state, out_gm, out_offset, sub_rows, head_dim, tmp):
    reduce_count = sub_rows * SOFTMAX_REDUCE_LANES
    norm_float = norm_buf.get(asc.float32)
    # Two f32 broadcast lanes occupy reduce_count*2 f32 elements. Reinterpret
    # the following bytes as f16 denominators without overlapping that region.
    norm_half = norm_float[reduce_count * 2:].reinterpret_cast(asc.float16)
    copy_params = asc.CopyRepeatParams(dst_stride=2, src_stride=1, dst_repeat_size=16, src_repeat_size=8)
    repeats = (reduce_count + 63) // 64
    asc.copy(norm_float, sum_state, 64, repeats, copy_params)
    # Offset eight f32 values (32 bytes) to form the second broadcast lane.
    asc.copy(norm_float[8:], sum_state, 64, repeats, copy_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(norm_half, norm_float, asc.RoundMode.CAST_ROUND, reduce_count * 2)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    div_params = asc.BinaryRepeatParams(
        dst_blk_stride=1,
        src0_blk_stride=1,
        src1_blk_stride=0,
        dst_rep_stride=head_dim // 16,
        src0_rep_stride=head_dim // 16,
        src1_rep_stride=1,
    )
    for row_start in asc.range(0, sub_rows, MAX_VECTOR_REPEATS):
        rows = sub_rows - row_start
        if rows > MAX_VECTOR_REPEATS:
            rows = MAX_VECTOR_REPEATS + row_start * 0
        acc_chunk = acc_state[row_start * head_dim:]
        # Each row uses 16 f16 denominator values for vector broadcast.
        norm_chunk = norm_half[row_start * NORMALIZE_BROADCAST_LANES:]
        asc.div(acc_chunk, acc_chunk, norm_chunk, head_dim, rows, div_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The softmax workspace is idle while the normalized heads are written
    # back. Reuse it to round FP16 through FP32 to token-major BF16.
    fp32 = tmp.reinterpret_cast(asc.float32)
    for start in asc.range(0, sub_rows, 16):
        count = sub_rows - start
        if count > 16:
            count = start - start + 16
        local = acc_state[start * head_dim:]
        raw = local.reinterpret_cast(asc.bfloat16)
        asc.cast(fp32, local, asc.RoundMode.CAST_NONE, count=count * head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, fp32, asc.RoundMode.CAST_RINT, count=count * head_dim)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out_gm[out_offset + start * 32 * head_dim:], raw, asc.DataCopyParams(count, 8, 0, 248))
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)


@asc.jit
def _online_softmax(prob_local, score_local, tile_sum, tile_max, tile_exp, shared_tmp, first_tiling, update_tiling,
                    full_config, rows, kv_rows, inner):
    shape = asc.adv.SoftMaxShapeInfo(rows, kv_rows, rows, kv_rows)
    is_full_tile = rows == SOFTMAX_ROWS and kv_rows == KV_TILE
    if inner == 0:
        if is_full_tile:
            asc.adv.softmax_flash_v2(prob_local, tile_sum, tile_max, score_local, tile_exp, tile_sum, tile_max,
                                     first_tiling, shape, shared_tmp_buffer=shared_tmp, is_basic_block=True,
                                     config=full_config)
        else:
            asc.adv.softmax_flash_v2(prob_local, tile_sum, tile_max, score_local, tile_exp, tile_sum, tile_max,
                                     first_tiling, shape, shared_tmp_buffer=shared_tmp, is_basic_block=True)
    else:
        if is_full_tile:
            asc.adv.softmax_flash_v2(prob_local, tile_sum, tile_max, score_local, tile_exp, tile_sum, tile_max,
                                     update_tiling, shape, shared_tmp_buffer=shared_tmp, is_update=True,
                                     is_basic_block=True, config=full_config)
        else:
            asc.adv.softmax_flash_v2(prob_local, tile_sum, tile_max, score_local, tile_exp, tile_sum, tile_max,
                                     update_tiling, shape, shared_tmp_buffer=shared_tmp, is_update=True,
                                     is_basic_block=True)


@asc.jit
def _run_softmax_rows(score_queue, mask_queue, prob_queue, score_src, prob_dst, mask_src, tile_sum, tile_max, tile_exp,
                      shared_tmp, first_tiling, update_tiling, full_config, rows, kv_rows, seq_len, scale, inner,
                      use_mask):
    elem_count = rows * kv_rows
    score_local = score_queue.alloc_tensor(asc.float16)
    asc.data_copy(score_local, score_src, count=elem_count)
    score_queue.enque(score_local)
    score_local = score_queue.deque(asc.float16)
    asc.muls(score_local, score_local, scale, count=elem_count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if use_mask:
        mask_local = mask_queue.alloc_tensor(asc.float16)
        mask_params = asc.DataCopyParams(block_count=rows, block_len=kv_rows * asc.float16.sizeof() // 32,
                                         src_stride=(seq_len - kv_rows) * asc.float16.sizeof() // 32, dst_stride=0)
        asc.data_copy(mask_local, mask_src, mask_params)
        mask_queue.enque(mask_local)
        mask_local = mask_queue.deque(asc.float16)
        asc.add(score_local, score_local, mask_local, count=elem_count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        mask_queue.free_tensor(mask_local)
    prob_local = prob_queue.alloc_tensor(asc.float16)
    _online_softmax(prob_local, score_local, tile_sum, tile_max, tile_exp, shared_tmp, first_tiling, update_tiling,
                    full_config, rows, kv_rows, inner)
    score_queue.free_tensor(score_local)
    prob_queue.enque(prob_local)
    prob_local = prob_queue.deque(asc.float16)
    asc.data_copy(prob_dst, prob_local, count=elem_count)
    prob_queue.free_tensor(prob_local)


@asc.jit
def _process_aiv_tile(score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                      sum_state, max_state, exp_max_state, acc_state, shared_tmp, first_tiling, update_tiling,
                      full_config, core_idx, inner, effective_kv, chunk_row_start, row_offset, sub_rows, seq_len,
                      head_dim, scale, block_rows, max_sub_rows):
    slot, kv_start = inner % PIPE_SLOTS, inner * KV_TILE
    kv_rows = effective_kv - kv_start
    if kv_rows > KV_TILE:
        kv_rows = KV_TILE + inner * 0
    slot_base = (core_idx * PIPE_SLOTS + slot) * block_rows
    asc.cross_core_wait_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
    for done in asc.range(0, sub_rows, SOFTMAX_ROWS):
        rows = sub_rows - done
        if rows > SOFTMAX_ROWS:
            rows = SOFTMAX_ROWS + done * 0
        gm_row = row_offset + done
        mask_offset = inner - inner
        use_mask = kv_start + kv_rows > chunk_row_start
        if use_mask:
            mask_offset = (block_rows + chunk_row_start + gm_row - kv_start) * KV_TILE
        _run_softmax_rows(score_queue, mask_queue, prob_queue, score_gm[slot_base * KV_TILE + gm_row * kv_rows:],
                          prob_gm[slot_base * KV_TILE + gm_row * kv_rows:], mask_gm[mask_offset:], sum_state[done * 8:],
                          max_state[done * 8:], exp_max_state[(slot * max_sub_rows + done) * 16:], shared_tmp,
                          first_tiling, update_tiling, full_config, rows, kv_rows, KV_TILE, scale, inner, use_mask)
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
                     q_row_start, row_offset, sub_rows, head_dim, block_rows, max_sub_rows, inner_blocks, seq_len, tmp):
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
    row = head // 32 * seq_len + q_row_start % seq_len + row_offset
    _normalize_and_store(pipe, norm_buf, sum_state, acc_state, out_gm, (row * 32 + head % 32) * head_dim, sub_rows,
                         head_dim, tmp)
    asc.cross_core_set_flag(PV_DONE_FLAG_BASE + last_slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)


@asc.jit
def _run_aiv_task(pipe, score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                  out_gm, sum_state, max_state, exp_max_state, acc_state, shared_tmp, norm_buf, first_tiling,
                  update_tiling, full_config, core_idx, task_idx, seq_len, head_dim, scale, block_rows, chunks_per_head,
                  max_sub_rows, sub_idx, prefix):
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
    inner_blocks = (effective_kv + KV_TILE - 1) // KV_TILE
    for inner in asc.range(inner_blocks):
        _process_aiv_tile(score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                          sum_state, max_state, exp_max_state, acc_state, shared_tmp, first_tiling, update_tiling,
                          full_config, core_idx, inner, effective_kv, prefix + chunk_row_start, row_offset, sub_rows,
                          seq_len + prefix, head_dim, scale, block_rows, max_sub_rows)
    _finish_aiv_task(pipe, partial_queue, partial_gm, exp_max_state, acc_state, norm_buf, sum_state, out_gm, core_idx,
                     q_row_start, row_offset, sub_rows, head_dim, block_rows, max_sub_rows, inner_blocks, seq_len,
                     shared_tmp)


@asc.jit
def _aiv_path(pipe, mask, out, score_addr, prob_addr, partial_addr, first_tiling, update_tiling, core_idx, task_begin,
              task_end, seq_len, head_dim, scale, block_rows, chunks_per_head, prefix):
    score_queue, mask_queue = (asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECIN, 1))
    partial_queue, prob_queue = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    sum_buf, max_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    exp_max_buf, acc_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    norm_buf, tmp_buf = (asc.TBuf(asc.TPosition.VECCALC), asc.TBuf(asc.TPosition.VECCALC))
    max_sub_rows = (block_rows + 1) // 2
    tile_bytes = SOFTMAX_ROWS * KV_TILE * asc.float16.sizeof()
    pipe.init_buffer(que=score_queue, num=1, len=tile_bytes)
    pipe.init_buffer(que=mask_queue, num=1, len=tile_bytes)
    pipe.init_buffer(que=partial_queue, num=1, len=max_sub_rows * head_dim * asc.float16.sizeof())
    pipe.init_buffer(que=prob_queue, num=1, len=tile_bytes)
    pipe.init_buffer(buf=sum_buf, len=max_sub_rows * 8 * asc.float32.sizeof())
    pipe.init_buffer(buf=max_buf, len=max_sub_rows * 8 * asc.float32.sizeof())
    pipe.init_buffer(buf=exp_max_buf, len=PIPE_SLOTS * max_sub_rows * 16 * asc.float16.sizeof())
    pipe.init_buffer(buf=acc_buf, len=max_sub_rows * head_dim * asc.float16.sizeof())
    pipe.init_buffer(buf=norm_buf, len=max_sub_rows * NORM_BYTES_PER_SUB_ROW)
    pipe.init_buffer(buf=tmp_buf, len=SOFTMAX_TMP_BYTES)
    sum_state, max_state = sum_buf.get(asc.float32), max_buf.get(asc.float32)
    exp_max_state = exp_max_buf.get(asc.float16)
    acc_state, shared_tmp = acc_buf.get(asc.float16), tmp_buf.get(asc.uint8)
    score_gm, prob_gm, partial_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    mask_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    score_gm.set_global_buffer(score_addr)
    prob_gm.set_global_buffer(prob_addr)
    partial_gm.set_global_buffer(partial_addr)
    mask_gm.set_global_buffer(mask)
    out_gm.set_global_buffer(out)
    full_config = asc.adv.SoftmaxConfig(False, SOFTMAX_ROWS, KV_TILE)
    sub_idx = asc.get_sub_block_idx()
    for task_idx in asc.range(task_begin, task_end):
        _run_aiv_task(pipe, score_queue, mask_queue, partial_queue, prob_queue, score_gm, prob_gm, partial_gm, mask_gm,
                      out_gm, sum_state, max_state, exp_max_state, acc_state, shared_tmp, norm_buf, first_tiling,
                      update_tiling, full_config, core_idx, task_idx, seq_len, head_dim, scale, block_rows,
                      chunks_per_head, max_sub_rows, sub_idx, prefix)


@asc.jit
def _run_pv(mm_pv, prob_gm, value_gm, partial_gm, q_rows, head_dim, kv_rows, slot):
    asc.cross_core_wait_flag(PROB_READY_FLAG_BASE + (slot % PIPE_SLOTS) * FLAGS_PER_SLOT, mode_id=0,
                             pipe=asc.PipeID.PIPE_S)
    mm_pv.set_org_shape(q_rows, head_dim, kv_rows, head_dim)
    mm_pv.set_tensor_a(prob_gm, False)
    mm_pv.set_tensor_b(value_gm, False)
    mm_pv.set_tail(q_rows, head_dim, kv_rows)
    mm_pv.iterate_all(partial_gm, en_atomic=0, sync=True, en_sequential_write=False, wait_iterate_all=False,
                      fake_msg=False)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.cross_core_set_flag(PV_READY_FLAG_BASE + (slot % PIPE_SLOTS) * FLAGS_PER_SLOT, mode_id=2,
                            pipe=asc.PipeID.PIPE_FIX)


@asc.jit
def _flush_pv_tiles(mm_pv, pending, prob_gm, v_gm, partial_gm, core_idx, head_row_start, q_rows, effective_kv, head_dim,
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
        _run_pv(mm_pv, prob_gm[slot_base * KV_TILE:], v_gm[(head_row_start + kv_start) * head_dim:],
                partial_gm[slot_base * head_dim:], q_rows, head_dim, kv_rows, flush)
        pending[slot] = 1
    for slot in asc.static_range(PIPE_SLOTS):
        if pending[slot] != 0:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
            pending[slot] = 0


@asc.jit
def _run_aic_task(mm_qk, mm_pv, pending, q_gm, k_gm, v_gm, score_gm, prob_gm, partial_gm, core_idx, task_idx, seq_len,
                  head_dim, block_rows, chunks_per_head, prefix):
    head_idx = task_idx // chunks_per_head
    chunk_idx = task_idx - head_idx * chunks_per_head
    chunk_row_start = chunk_idx * block_rows
    q_rows = seq_len - chunk_row_start
    if q_rows > block_rows:
        q_rows = block_rows + task_idx * 0
    effective_kv = prefix + chunk_row_start + q_rows
    head_row_start = head_idx // 4 * (seq_len + prefix)
    q_row_start = head_idx * seq_len + chunk_row_start
    inner_blocks = (effective_kv + KV_TILE - 1) // KV_TILE
    for inner in asc.range(inner_blocks):
        slot, kv_start = inner % PIPE_SLOTS, inner * KV_TILE
        kv_rows = effective_kv - kv_start
        if kv_rows > KV_TILE:
            kv_rows = KV_TILE + inner * 0
        slot_base = (core_idx * PIPE_SLOTS + slot) * block_rows
        mm_qk.set_org_shape(q_rows, kv_rows, head_dim, head_dim)
        mm_qk.set_tensor_a(q_gm[q_row_start * head_dim:], False)
        mm_qk.set_tensor_b(k_gm[(head_row_start + kv_start) * head_dim:], True)
        mm_qk.set_tail(q_rows, kv_rows, -1)
        mm_qk.iterate_all(score_gm[slot_base * KV_TILE:], en_atomic=0, sync=True, en_sequential_write=False,
                          wait_iterate_all=False, fake_msg=False)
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
            _run_pv(mm_pv, prob_gm[prev_base * KV_TILE:], v_gm[(head_row_start + prev_start) * head_dim:],
                    partial_gm[prev_base * head_dim:], q_rows, head_dim, prev_rows, inner - 1)
            pending[prev_slot] = 1
    _flush_pv_tiles(mm_pv, pending, prob_gm, v_gm, partial_gm, core_idx, head_row_start, q_rows, effective_kv, head_dim,
                    block_rows, inner_blocks)


@asc.jit
def _finish_aic(mm_qk, mm_pv, pending):
    for slot in asc.static_range(PIPE_SLOTS):
        if pending[slot] != 0:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)
    mm_qk.end()
    mm_pv.end()


@asc.jit
def _aic_path(pipe, q, k, v, score_addr, prob_addr, partial_addr, workspace, qk_tiling, pv_tiling, core_idx, task_begin,
              task_end, seq_len, head_dim, block_rows, chunks_per_head, prefix):
    q_gm, k_gm, v_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score_gm, prob_gm, partial_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    q_gm.set_global_buffer(q)
    k_gm.set_global_buffer(k)
    v_gm.set_global_buffer(v)
    score_gm.set_global_buffer(score_addr)
    prob_gm.set_global_buffer(prob_addr)
    partial_gm.set_global_buffer(partial_addr)
    mm_config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                     enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                     enable_mix_dual_master=True)
    a_type = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float16, False)
    c_type = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float16, False)
    bias_type = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32)
    mm_qk = asc.adv.Matmul(a=a_type, b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float16, True),
                           c=c_type, bias=bias_type, matmul_config=mm_config)
    mm_pv = asc.adv.Matmul(a=a_type, b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float16, False),
                           c=c_type, bias=bias_type, matmul_config=mm_config)
    asc.adv.register_matmul(pipe, workspace, mm_qk, qk_tiling)
    asc.adv.register_matmul(pipe, workspace + WORKSPACE_BYTES // 2, mm_pv, pv_tiling)
    pending = asc.array(asc.int32, PIPE_SLOTS, fill_value=0)
    for task_idx in asc.range(task_begin, task_end):
        _run_aic_task(mm_qk, mm_pv, pending, q_gm, k_gm, v_gm, score_gm, prob_gm, partial_gm, core_idx, task_idx,
                      seq_len, head_dim, block_rows, chunks_per_head, prefix)
    _finish_aic(mm_qk, mm_pv, pending)


@asc.jit(
    matmul_cube_only=True,
    kernel_type=config.KernelType.MIX_AIC_1_2,
)
def fused_infer_attention_kernel(
        q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, mask: asc.GlobalAddress,
        out: asc.GlobalAddress, score_gm: asc.GlobalAddress, prob_gm: asc.GlobalAddress, partial_gm: asc.GlobalAddress,
        workspace: asc.GlobalAddress, qk_tiling: asc.adv.TCubeTiling, pv_tiling: asc.adv.TCubeTiling,
        first_tiling: asc.adv.SoftmaxTiling, update_tiling: asc.adv.SoftmaxTiling, task_starts: asc.GlobalAddress,
        task_ends: asc.GlobalAddress, seq_len: int, head_dim: asc.ConstExpr[int], scale: asc.ConstExpr[float],
        block_rows: asc.ConstExpr[int], chunks_per_head: int, prefix: int):
    core_idx = asc.get_block_idx() // asc.get_task_ratio()
    starts_gm, ends_gm = asc.GlobalTensor(), asc.GlobalTensor()
    starts_gm.set_global_buffer(task_starts)
    ends_gm.set_global_buffer(task_ends)
    task_begin = starts_gm.get_value(core_idx)
    task_end = ends_gm.get_value(core_idx)
    pipe = asc.TPipe()
    if asc.ascend_is_aiv():
        if task_begin < task_end:
            _aiv_path(pipe, mask, out, score_gm, prob_gm, partial_gm, first_tiling, update_tiling, core_idx, task_begin,
                      task_end, seq_len, head_dim, scale, block_rows, chunks_per_head, prefix)
    if asc.ascend_is_aic():
        if task_begin < task_end:
            _aic_path(pipe, q, k, v, score_gm, prob_gm, partial_gm, workspace, qk_tiling, pv_tiling, core_idx,
                      task_begin, task_end, seq_len, head_dim, block_rows, chunks_per_head, prefix)


def _build_matmul_tiling(m: int, n: int, k: int, transpose_b: bool):
    mm = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    mm.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT16, False)
    mm.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT16, transpose_b)
    mm.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT16)
    mm.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    mm.set_dim(1)
    mm.set_org_shape(m, n, k)
    mm.set_shape(m, n, k)
    mm.set_traverse(host.MatrixTraverse.FIRSTM)
    mm.enable_bias(False)
    mm.set_buffer_space(-1, -1, -1)
    mm.set_fix_split(128, min(128, n), 128)
    tiling = asc.adv.TCubeTiling()
    if mm.get_tiling(tiling) != 0 or int(tiling.used_core_num) <= 0:
        raise RuntimeError(f"Matmul tiling failed for ({m}, {n}, {k})")
    return tiling


def _build_softmax_tiling():
    return asc.adv.SoftmaxTiling(
        src_m=16,
        src_k=512,
        src_size=8192,
        out_max_m=16,
        out_max_k=8,
        out_max_size=128,
        split_m=16,
        split_k=512,
        split_size=8192,
        reduce_m=16,
        reduce_k=8,
        reduce_size=128,
        range_m=1,
        tail_m=0,
        tail_split_size=0,
        tail_reduce_size=0,
    )


@lru_cache(maxsize=4)
def _constants(device):
    rows = 128
    # Only tiles crossing the causal diagonal use the mask. Its row index is
    # the distance of the query from this KV tile, offset by one query block.
    mask = torch.full((KV_TILE + 2 * rows, KV_TILE), -float("inf"), device=device, dtype=torch.float16).triu_(1 - rows)
    return (mask, device_plan(_build_matmul_tiling(rows, KV_TILE, 128, True),
                              device), device_plan(_build_matmul_tiling(rows, 128, KV_TILE, False),
                                                   device), device_plan(_build_softmax_tiling(), device))


@lru_cache(maxsize=64)
def _geometry(rows, prefix, device, batch=1):
    block_rows = 128
    chunks = (rows + block_rows - 1) // block_rows
    tasks = batch * 32 * chunks
    cores = min(20, tasks)
    costs = [
        min(block_rows, rows - i % chunks * block_rows) *
        ((prefix + min(rows, (i % chunks + 1) * block_rows) + KV_TILE - 1) // KV_TILE) for i in range(tasks)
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
    return cores, chunks, bounds, *_constants(device)


@asc.jit
def read_page_rows(raw, address, offset, valid, nz: asc.ConstExpr):
    src = asc.GlobalTensor()
    src.set_global_buffer(address + offset)
    if nz:
        for d in asc.static_range(8):
            asc.data_copy(raw[d * 16:], src[d * 2048:], asc.DataCopyParams(valid, 1, 0, 7))
    else:
        asc.data_copy(raw, src, asc.DataCopyParams(valid, 8, 56, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_heads(query: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress, pages: asc.GlobalAddress,
               q_out: asc.GlobalAddress, k_out: asc.GlobalAddress, v_out: asc.GlobalAddress, qrows: int, qstride: int,
               length: int, kstride: int, page_size: asc.ConstExpr[int], lane_offset: int, table_stride: int,
               nz: asc.ConstExpr[bool], tile_rows: asc.ConstExpr[int]):
    lane = asc.get_block_idx() + lane_offset
    qtiles = qstride // tile_rows
    ktiles = kstride // tile_rows
    per_request = 32 * qtiles + 16 * ktiles
    request = lane // per_request
    lane = lane % per_request
    src, dst, table = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    table.set_global_buffer(pages + request * table_stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile_rows * 128 * 8)
    raw = buf.get(asc.bfloat16)
    fp32 = buf.get(asc.float32)[tile_rows * 64:]
    half = buf.get(asc.float16)[tile_rows * 384:]
    valid = lane - lane
    if lane < 32 * qtiles:
        head = lane // qtiles
        start = (lane % qtiles) * tile_rows
        valid = qrows - start
        if valid > 0:
            if valid > tile_rows:
                valid = lane - lane + tile_rows
            src.set_global_buffer(query + ((request * qrows + start) * 32 + head) * 128)
            asc.data_copy(raw, src, asc.DataCopyParams(valid, 8, 248, 0))
    else:
        item = lane - 32 * qtiles
        head = item // ktiles
        start = item % ktiles * tile_rows
        valid = length - start
        h = head % 8
        if valid > 0:
            if valid > tile_rows:
                valid = lane - lane + tile_rows
            page = table.get_value(start // page_size)
            offset = ((page * page_size + start % page_size) * 8 + h) * 128
            if nz:
                offset = (page * 8 + h) * 16384 + start % 128 * 16
            if head < 8:
                read_page_rows(raw, key, offset, valid, nz)
            else:
                read_page_rows(raw, value, offset, valid, nz)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if valid <= 0:
        asc.duplicate(half, 0.0, count=tile_rows * 128)
    else:
        asc.cast(fp32, raw, asc.RoundMode.CAST_NONE, count=tile_rows * 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(half, fp32, asc.RoundMode.CAST_RINT, count=tile_rows * 128)
        if valid < tile_rows:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(half[valid * 128:], 0.0, count=(tile_rows - valid) * 128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if lane < 32 * qtiles:
        head = lane // qtiles
        start = lane % qtiles * tile_rows
        dst.set_global_buffer(q_out + ((request * 32 + head) * qstride + start) * 128)
        asc.data_copy(dst, half, count=tile_rows * 128)
    else:
        item = lane - 32 * qtiles
        off = ((request * 8 + item // ktiles % 8) * kstride + item % ktiles * tile_rows) * 128
        if item < 8 * ktiles:
            dst.set_global_buffer(k_out + off)
            asc.data_copy(dst, half, count=tile_rows * 128)
        else:
            dst.set_global_buffer(v_out + off)
            asc.data_copy(dst, half, count=tile_rows * 128)


def cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False):
    """Compute equal-length request chunks using their individual page tables."""
    batch = 1 if blocks.ndim == 1 else blocks.shape[0]
    if packed_query:
        n = q.shape[1]
        if q.shape != (batch * 32, n, 128) or q.dtype != torch.float16 or n % 64 or prefix % 64:
            raise ValueError("Expected aligned head-major FP16 queries")
    else:
        n, remainder = divmod(len(q), batch)
        if remainder or q.shape[1:] != (32, 128):
            raise ValueError("Expected token-major Qwen3-8B queries")
    if prefix < 0 or not n:
        raise ValueError("Expected a nonnegative prefix and positive Qwen3-8B query length")
    # Add at most 63 ignored query rows so all Cube tails and DMA strides align.
    leading = prefix % 64
    rows = (leading + n + 63) // 64 * 64
    aligned_prefix = prefix - leading
    nz = key.ndim == 5
    page_size = 128 if nz else key.shape[1]
    if page_size % 16:
        raise ValueError("The dense Cube path needs 16-aligned cache pages")
    if leading:
        q = torch.nn.functional.pad(q.view(batch, n, 32, 128), (0, 0, 0, 0, leading, 0))
    kstride = rows + aligned_prefix
    qh = q if packed_query else q.new_empty((batch * 32, rows, 128), dtype=torch.float16)
    kh = qh.new_empty((batch * 8, kstride, 128))
    vh = torch.empty_like(kh)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Both padded strides are multiples of 64. An NZ tile stays within its
    # 128-row physical page even when the final transfer has fewer valid rows.
    tile_rows = 64 if nz else 16
    # A zero query stride schedules only KV gathers when prepare_rows already
    # emitted the FP16 query in the order consumed by the Cube.
    qstride = 0 if packed_query else rows
    query_source = key if packed_query else q  # Unused BF16 source when only KV tiles are scheduled.
    tiles = batch * (32 * qstride + 16 * kstride) // tile_rows
    table_stride = blocks.stride(0) if blocks.ndim == 2 else 0
    for begin in range(0, tiles, 65535):
        pack_heads[min(tiles - begin, 65535),
                   stream](query_source, key, value, blocks, qh, kh, vh, n + leading, qstride, prefix + n, kstride,
                           page_size, begin, table_stride, nz, tile_rows)
    return attend_packed_heads(qh, kh, vh, n, aligned_prefix, leading, output)


def attend_packed_heads(qh, kh, vh, n, prefix=0, leading=0, output=None):
    """Consume head-major FP16 queries and KV, and write token-major BF16."""
    batch, rows = qh.size(0) // 32, qh.size(1)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    cores, chunks, bounds, mask, qk, pv, softmax = _geometry(rows, prefix, qh.device, batch)
    scores = qh.new_empty(cores * PIPE_SLOTS * 128 * KV_TILE)
    probs = torch.empty_like(scores)
    partial = qh.new_empty(cores * PIPE_SLOTS * 128 * 128)
    scratch = qh.new_empty(WORKSPACE_BYTES, dtype=torch.uint8)
    result = qh.new_empty(
        (batch * n, 32, 128), dtype=torch.bfloat16) if output is None else output.view(batch * n, 32, 128)
    out = result if n == rows else result.new_empty((batch, rows, 32, 128))
    fused_infer_attention_kernel[cores, stream](qh, kh, vh, mask, out, scores, probs, partial, scratch, qk, pv, softmax,
                                                softmax, bounds, bounds[1:], rows, 128, 128**-0.5, 128, chunks, prefix)
    if n != rows:
        result.view(batch, n, 32, 128).copy_(out[:, leading:leading + n])
    return result
