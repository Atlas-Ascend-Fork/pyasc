# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Two adjacent Q heads share one 512-token K tile and one V tile in L1.

AIC issues QK(s) then PV(s-2). The two lanes of a pair alternate. Three
score/probability slots let FIX publish QK(s) while PV(s-2) is pending.
Flags 0/2/4 publish scores, 1/3/5 publish probabilities, 6/7 publish PV.
"""

import asc

from .cube_prefill import KV_TILE
from .raw_prefill_tiles_opt import TILE, _fix, _load_right, drain_slots, prime_slots, pv_depth, qk_columns

PAIR_SLOTS = 3
# 128 tokens per NZ KV page (4 pages per 512-token KV_TILE).
PAGES = KV_TILE // 128


@asc.jit
def pair_job(plan, core, job, rows, chunks, prefix):
    task = plan.get_value(job)
    # 4 Q heads per KV group, split across two adjacent cores (2 heads/core); 128 Q rows per chunk.
    head = task // chunks * 4 + core % 2 * 2
    start = task % chunks * 128
    live = rows - start
    if live > 128:
        # Keep a runtime integer value for PyAsc tracing.
        live = job * 0 + 128
    end = prefix + start + live
    return head, start, live, end, (end + KV_TILE - 1) // KV_TILE


@asc.jit
def _prefetch(dst, src, pages, zeros, base, head, first, length, cols, event: asc.ConstExpr[int]):
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, event)
    # Fetch full 128-token NZ pages plus an optional 64-token tail (cols is 64-aligned).
    for idx in asc.range(cols // 128):
        page = first + idx
        _load_right(dst[idx * TILE:], src, pages, zeros, base, head, page, length - page * 128, True, 128)
    if cols % 128:
        page = first + cols // 128
        _load_right(dst[cols // 128 * TILE:], src, pages, zeros, base, head, page, length - page * 128, True, 64)


@asc.jit
def _pair_step(left, right, a2, b2, co, dest, rows, cols, idx, pv: asc.ConstExpr[bool], width: asc.ConstExpr[int]):
    slot = idx % 2
    off = slot * TILE
    asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
    # L0 turns over every 128 columns. L1 stays live through the second head.
    if pv:
        pv_depth(left[idx * TILE:], a2[off:], right[idx * TILE:], b2[off:], co, rows, idx, slot, width, False)
    else:
        qk_columns(left, a2, right[idx * TILE:], b2[off:], co[off:], dest, rows, cols, idx, slot, width, False)


@asc.jit
def _product(left, right, dest, rows, cols, pv: asc.ConstExpr[bool]):
    # Double-buffered L0: A2/B2 = 2 * TILE = 32768 BF16 (64 KiB each); CO1 = 2 * TILE FP32 (128 KiB).
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * TILE)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * TILE)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 2 * TILE)
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
    # Step full 128-column L0 tiles plus an optional 64-column tail (cols is 64-aligned).
    for idx in asc.range(cols // 128):
        _pair_step(left, right, a2, b2, co, dest, rows, cols, idx, pv, 128)
    if cols % 128:
        _pair_step(left, right, a2, b2, co, dest, rows, cols, cols // 128, pv, 64)
    if pv:
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 3)
        _fix(dest, co, rows, 128, 0, 128)
    else:
        # Both B slots read the same query in A2[0].
        asc.set_flag(asc.HardEvent.M_MTE1, 5)
        asc.wait_flag(asc.HardEvent.M_MTE1, 5)


@asc.jit
def pair_cube(query, key, value, pages, zeros, scores, probs, partial, plan, core, begin, stop, rows, chunks, prefix,
              table_stride, length):
    # L1 byte offsets. Q occupies 64 KiB. K, V and P each occupy 128 KiB.
    # L1 (BF16 = 2 B, TILE = 16384): Q [65536, 131072), K [131072, 262144), V [262144, 393216), P [393216, 524288).
    q1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 65536, 2 * TILE)
    k1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 131072, PAGES * TILE)
    v1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 262144, PAGES * TILE)
    p1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 393216, PAGES * TILE)
    prime_slots()
    # Reverse MTE1->MTE2 events protect Q, K and V respectively. P uses 3.
    for event in asc.static_range(5, 8):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, event)
    for job in asc.range(begin, stop):
        head, start, live, end, tiles = pair_job(plan, core, job, rows, chunks, prefix)
        # 4:1 GQA with 8 KV heads and 32 Q heads per request; head_dim=128.
        kv_head = head // 4 % 8
        base = head // 32 * table_stride
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 5)
        # Nd2NzParams: nd_num=1, n=live, d=128, src_nd_stride=0, src_d=128, dst_nz_c0_stride=128, n_stride=1, 0.
        for h in asc.static_range(2):
            asc.data_copy(q1[h * TILE:], query[((head + h) * rows + start) * 128:],
                          asc.Nd2NzParams(1, live, 128, 0, 128, 128, 1, 0))
        for step in asc.range(2 * tiles + 2):
            inner = step // 2
            lane = step % 2
            if inner < tiles:
                cols = end - inner * KV_TILE
                if cols > KV_TILE:
                    cols = inner * 0 + KV_TILE
                slot = step % PAIR_SLOTS
                if lane == 0:
                    _prefetch(k1, key, pages, zeros, base, kv_head, inner * PAGES, length, cols, 6)
                _product(q1[lane * TILE:], k1, scores[slot * 128 * KV_TILE:], live, cols, False)
                if lane == 1:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 6)
                if step + 1 == 2 * tiles:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 5)
                # mode_id=2 signals intra-core AIC->AIV; 128 * KV_TILE elems per score/prob slot.
                asc.cross_core_set_flag(slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            if inner > 0:
                prev = (step - 2) % PAIR_SLOTS
                pv_cols = end - (inner - 1) * KV_TILE
                if pv_cols > KV_TILE:
                    pv_cols = inner * 0 + KV_TILE
                if lane == 0:
                    _prefetch(v1, value, pages, zeros, base, kv_head, (inner - 1) * PAGES, length, pv_cols, 7)
                asc.cross_core_wait_flag(prev * 2 + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, 3)
                # Nd2NzParams: nd_num=1, n=live, d=pv_cols, src_nd_stride=0, src_d=pv_cols, c0_stride=128, 1, 0.
                asc.data_copy(p1, probs[prev * 128 * KV_TILE:], asc.Nd2NzParams(1, live, pv_cols, 0, pv_cols, 128, 1,
                                                                                0))
                _product(p1, v1, partial[lane * TILE:], live, pv_cols, True)
                if lane == 1:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 7)
                asc.cross_core_set_flag(6 + lane, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
    for event in asc.static_range(5, 8):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, event)
    drain_slots()
