# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Split-K decode for Flash-Verify, with no context-sized score array.

Fast reads each K and V tile once and merges independent online softmax
states. Beyond the normal two-slot decode scratch it needs 136 FP32 values
per Q head per split. Ordered adds a QK-only prefix pass and retains each
tile's PV, running max and local sum to reproduce serial BF16 rounding.
"""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .cube_decode import fence
from .flash_verify import (CUBE_CORES, PV_READY_BASE, SCALE, _accum_partial, _load_q_to_l0a, _online_boundary_row,
                           _online_full_chunk, _pv_tile, _qk_tile, _visible_end)
from kernels.vector_reduce import reduce_row


@asc.jit
def _cube(q, k, v, table, scores, probs, partial, owner, row, head, stride, end, begin, stop, base,
          pages: asc.ConstExpr[int], prefix_only: asc.ConstExpr[bool], fast: asc.ConstExpr[bool]):
    query, key, value, blocks = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(k)
    value.set_global_buffer(v)
    blocks.set_global_buffer(table)
    sc, pr, pv = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sc.set_global_buffer(scores)
    pr.set_global_buffer(probs)
    pv.set_global_buffer(partial)
    # L1 (114688 B = 112 KiB), L0A (49152 B = 48 KiB), L0B (65536 B = 64 KiB), L0C (65536 B = 64 KiB).
    # Offsets are bytes, counts are elements (sized to match shared flash_verify helpers):
    #   qa: A1 [0..16384 B), 8192 bf16; pa: A1 [16384..49152 B), 2 x 8192 bf16; kv: B1 [49152..114688 B), 2 x 16384 bf16
    #   qa2/pa2 mirror qa/pa in L0A; kv2 mirrors kv in L0B; co: CO1 [0..65536 B), 2 x 8192 fp32
    qa = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 8192)
    pa = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 16384, 16384)
    kv = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 49152, 32768)
    qa2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 8192)
    pa2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 16384, 16384)
    kv2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16384)
    # Single-token decode: row_count=1, m_fracts=1, m_aligned=16, grouped=False, gqa_ratio=4.
    _load_q_to_l0a(qa, qa2, query, row, 1, head, 1, 16, False, 4)
    page_count = (end + 127) // 128
    # Two score slots. Wait for tile i-1 before recycling its slot at i+1.
    # In fast mode AIV consumes PV[t] before it can send PROB_READY[t+2].
    # That same wait protects the two PV slots, including across consecutive jobs.
    for i in asc.range(begin, stop + 1):
        if i < stop:
            slot = i % 2
            first = i * pages
            last = first + pages
            if last > page_count:
                last = page_count
            # 4 Q heads x pages * 128 tokens per score slot; q_rows=4, m_aligned=16.
            _qk_tile(qa2, kv, kv2, co, key, blocks, sc[slot * 4 * pages * 128:], owner, head, stride, first, last, end,
                     4, 16, (last - first) * 128)
            # Cross-core flags (mode_id=2 intra-core AIC<->AIV): 0/2 = QK ready, 1/3 = probs ready, 4/6 = PV ready.
            asc.cross_core_set_flag(slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        if i > begin:
            prev = i - 1
            ps = prev % 2
            asc.cross_core_wait_flag(1 + ps * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            if not prefix_only:
                p0 = prev * pages
                p1 = p0 + pages
                if p1 > page_count:
                    p1 = page_count
                dest = ps if fast else prev
                # 512 = 4 Q heads x head_dim=128 fp32 per PV tile.
                _pv_tile(pa, pa2, kv, kv2, co, pr[ps * 4 * pages * 128:], value, blocks, pv[(base + dest) * 512:],
                         owner, head, stride, p0, p1, end, 4, 1, 16, (p1 - p0) * 128, False)
                if fast:
                    asc.cross_core_set_flag(PV_READY_BASE + ps * 2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)


@asc.jit
def _vector(buf, scores, probs, maxima, stats, group, part, end, begin, stop, base, pages: asc.ConstExpr[int],
            splits: asc.ConstExpr[int], prefix_only: asc.ConstExpr[bool]):
    width = pages * 128
    sub = asc.get_sub_block_idx()
    sc, pr, seeds, states = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sc.set_global_buffer(scores)
    pr.set_global_buffer(probs)
    # seeds: 32 fp32/prefix job (2 subcores x 2 Q heads x 8-lane max); states: 64 fp32/tile (high[0..32), den[32..64)).
    seeds.set_global_buffer(maxima + group * 2 * (splits - 1) * 32 + sub * 16)
    states.set_global_buffer(stats + base * 64 + sub * 16)
    # UB layout (24576 B = 6144 fp32, from _split_kernel): x fp32[0..2048) (8192 B, 2 heads x max 1024 cols),
    # high [2048..2064) (64 B), den [2064..2080) (64 B), alpha [2080..2112) (128 B), reduced [2112..3136) (4096 B),
    # scalars [3136..3152) (64 B), nxt [3152..3216) (256 B), factor [3216..3280) (256 B),
    # scratch [3280..4096) (3264 B), prob bf16[8192..10240) = byte [16384..20480) (4096 B); 4096 B spare tail.
    x = buf.get(asc.float32)
    high, den, alpha = x[2048:], x[2064:], x[2080:]
    reduced, scalars, nxt, factor, scratch = x[2112:], x[3136:], x[3152:], x[3216:], x[3280:]
    prob = buf.get(asc.bfloat16)[8192:]
    # -1e30 initial max sentinel; 16 = 2 Q heads x 8 replicated fp32 lanes (one 32B block/head).
    asc.duplicate(high, -1e30, count=16)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if not prefix_only:
        # Two independent jobs cover each complete preceding split.
        for p in asc.range(0, part * 2):
            asc.data_copy(nxt, seeds[p * 32:], count=16)
            fence(asc.HardEvent.MTE2_V)
            asc.max(high, high, nxt, count=16)
            fence(asc.HardEvent.V_MTE2)
    for i in asc.range(begin, stop):
        slot = i % 2
        valid = end - i * width
        cols = (valid + 127) // 128 * 128
        if cols > width:
            cols = i - i + width
        offset = slot * 4 * width + sub * 2 * cols
        asc.cross_core_wait_flag(slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
        asc.data_copy(x, sc[offset:], count=2 * cols)
        fence(asc.HardEvent.MTE2_V)
        if prefix_only:
            # Only full, unmasked tiles precede the final split.
            asc.muls(x, x, SCALE, count=2 * width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for h in asc.static_range(2):
                reduce_row(scalars, x[h * width:], scratch, width, True)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                # BrcbRepeatParams(dst_blk_stride=1, dst_rep_stride=8): broadcast 8 scalars to 8 x 32B blocks.
                asc.brcb(nxt, scalars, 1, asc.BrcbRepeatParams(1, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.max(high[h * 8:], high[h * 8:], nxt, count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Order the score read before the AIC is allowed to reuse this slot.
            fence(asc.HardEvent.V_MTE3)
        else:
            # Reset only the denominator. P is rounded against the running
            # maximum. The ordered merge supplies the previous denominator.
            asc.duplicate(den, 0.0, count=16)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if valid >= cols:
                _online_full_chunk(prob, x, den, high, alpha, reduced, scalars, nxt, factor, 2, cols, i == 0, i == 0
                                   and cols < width, 1, False)
            else:
                for h in asc.static_range(2):
                    _online_boundary_row(prob[h * cols:], x[h * cols:], den[h * 8:], high[h * 8:], alpha[h * 8:],
                                         reduced, scalars, nxt, factor, scratch, valid, cols, width, i == 0)
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(pr[offset:], prob, count=2 * cols)
            asc.data_copy(states[i * 64:], high, count=16)
            asc.data_copy(states[i * 64 + 32:], den, count=16)
            fence(asc.HardEvent.MTE3_V)
        fence(asc.HardEvent.V_MTE2)
        asc.cross_core_set_flag(1 + slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    if prefix_only:
        fence(asc.HardEvent.V_MTE3)
        asc.data_copy(seeds[part * 32:], high, count=16)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def _split_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                  slots: asc.GlobalAddress, positions: asc.GlobalAddress, scores: asc.GlobalAddress,
                  probs: asc.GlobalAddress, maxima: asc.GlobalAddress, partial: asc.GlobalAddress,
                  stats: asc.GlobalAddress, rows: int, stride: int, capacity: int, pages: asc.ConstExpr[int],
                  splits: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool], prefix_only: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    indices, lengths = asc.GlobalTensor(), asc.GlobalTensor()
    indices.set_global_buffer(slots)
    lengths.set_global_buffer(positions)
    # Prefix pass halves each of the (splits - 1) preceding splits into 2 jobs; 2 slots x 4 Q heads x tile width.
    per_group = 2 * (splits - 1) if prefix_only else splits
    divisor = 2 * splits if prefix_only else splits
    offset = core * 2 * 4 * pages * 128
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # 24576 B = 24 KiB (6144 fp32); partitioned in _vector.
        pipe.init_buffer(buf, 24576)
        for job in asc.range(core, rows * 8 * per_group, CUBE_CORES):
            group = job // per_group
            part = job % per_group
            end = _visible_end(lengths, indices, group // 8, scheduled)
            tiles = (end + pages * 128 - 1) // (pages * 128)
            begin = tiles * part // divisor
            stop = tiles * (part + 1) // divisor
            _vector(buf, scores + offset, probs + offset, maxima, stats, group, part, end, begin, stop,
                    group * capacity, pages, splits, prefix_only)
    if asc.ascend_is_aic():
        for job in asc.range(core, rows * 8 * per_group, CUBE_CORES):
            group = job // per_group
            row = group // 8
            part = job % per_group
            end = _visible_end(lengths, indices, row, scheduled)
            tiles = (end + pages * 128 - 1) // (pages * 128)
            begin = tiles * part // divisor
            stop = tiles * (part + 1) // divisor
            if begin < stop:
                owner = row if scheduled else indices.get_value(row).cast(asc.int32)
                _cube(q, k, v, table, scores + offset, probs + offset, partial, owner, row, group % 8, stride, end,
                      begin, stop, group * capacity, pages, prefix_only, False)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge(slots: asc.GlobalAddress, positions: asc.GlobalAddress, partial: asc.GlobalAddress, stats: asc.GlobalAddress,
           output: asc.GlobalAddress, capacity: int, pages: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool]):
    head = asc.get_block_idx()
    indices, lengths, pv, states, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                         asc.GlobalTensor())
    indices.set_global_buffer(slots)
    lengths.set_global_buffer(positions)
    # 4 Q heads/KV-head group; partial = 512 fp32/tile (4x128), stats = 64 fp32/tile (2 x 4 x 8), 32 Q heads/row.
    base = head // 4 * capacity
    pv.set_global_buffer(partial + base * 512 + head % 4 * 128)
    states.set_global_buffer(stats + base * 64 + head % 4 * 8)
    dst.set_global_buffer(output + head * 128)
    end = _visible_end(lengths, indices, head // 32, scheduled)
    tiles = (end + pages * 128 - 1) // (pages * 128)
    # At most 160 tiles even at 2 pages/tile (320 pages = 40960 tokens max in flash_decode). One AIV per Q head.
    bound = 320 // pages
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout ((bound * 152 + 256) * 4 B; 152 = 128 + 8 + 8 + 8 fp32/tile, max 98304 B = 96 KiB at bound=160):
    # x [0..128b), high [128b..136b), den [136b..144b), alpha [144b..152b), acc [152b..152b+128),
    # out bf16[(152b+128)*2..(152b+128)*2+128) (256 B) + 256 B pad (b = bound).
    pipe.init_buffer(buf, (bound * 152 + 256) * 4)
    x = buf.get(asc.float32)
    high, den, alpha = x[bound * 128:], x[bound * 136:], x[bound * 144:]
    acc = x[bound * 152:]
    out = buf.get(asc.bfloat16)[(bound * 152 + 128) * 2:]
    if tiles > 0:
        # DataCopyParams in 32B blocks (8 fp32/block): pv 16 blocks (skip 3 siblings = 48); stats 1 block (skip 7).
        asc.data_copy(x, pv, asc.DataCopyParams(tiles, 16, 48, 0))
        asc.data_copy(high, states, asc.DataCopyParams(tiles, 1, 7, 0))
        asc.data_copy(den, states[32:], asc.DataCopyParams(tiles, 1, 7, 0))
        fence(asc.HardEvent.MTE2_V)
        asc.adds(acc, x, 0.0, count=128)
        if tiles > 1:
            asc.sub(alpha, high, high[8:], count=(tiles - 1) * 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(alpha, alpha, count=(tiles - 1) * 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for i in asc.range(1, tiles):
                a = alpha[(i - 1) * 8:]
                # mask=64, repeat_times=2 covers 128 fp32; (1,0,1,8,0,8) broadcasts one 8-fp32 block across acc.
                asc.mul(acc, a, acc, 64, 2, asc.BinaryRepeatParams(1, 0, 1, 8, 0, 8))
                asc.mul(den, den, a, count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(acc, x[i * 128:], acc, count=128)
                asc.add(den, den, den[i * 8:], count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # (1,1,0,8,8,0) broadcasts the 8-fp32 den block across both 64-lane repeats (128 fp32).
        asc.div(acc, acc, den, 64, 2, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=128)
    else:
        asc.duplicate(out.reinterpret_cast(asc.float16), 0.0, count=128)
    fence(asc.HardEvent.V_MTE3)
    asc.data_copy(dst, out, count=128)


@asc.jit
def _vector_fast(buf, scores, probs, pv_tiles, partial, job, end, begin, stop, pages: asc.ConstExpr[int]):
    """Each AIV owns two heads and keeps their unnormalized FP32 states in UB."""
    width = pages * 128
    sub = asc.get_sub_block_idx()
    sc, pr, pv, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sc.set_global_buffer(scores)
    pr.set_global_buffer(probs)
    pv.set_global_buffer(pv_tiles)
    # 136 = 128 numerator + 8-fp32 (32B block) [max, sum] per (job, Q head).
    dst.set_global_buffer(partial + (job * 4 + sub * 2) * 136)
    # UB layout (20480 B = 5120 fp32, from _split_fast): fp32[0..3280) matches _vector, then scratch [3280..3584)
    # (1216 B), tile [3584..3840) (1024 B, 2x128 PV), acc [3840..4096) (1024 B, 2x128),
    # prob bf16[8192..10240) = byte [16384..20480) (4096 B, 2x1024 bf16).
    x = buf.get(asc.float32)
    high, den, alpha = x[2048:], x[2064:], x[2080:]  # two alpha slots of 2 * 8 lanes
    reduced, scalars, nxt, factor, scratch = x[2112:], x[3136:], x[3152:], x[3216:], x[3280:]
    tile, acc = x[3584:], x[3840:]
    prob = buf.get(asc.bfloat16)[8192:]
    # Empty splits (including masked rows) must overwrite any previous graph replay.
    asc.duplicate(high, -1e30, count=16)
    asc.duplicate(den, 0.0, count=16)
    asc.duplicate(acc, 0.0, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for i in asc.range(begin, stop + 1):
        if i < stop:
            slot = i % 2
            valid = end - i * width
            cols = (valid + 127) // 128 * 128
            if cols > width:
                cols = i - i + width
            offset = slot * 4 * width + sub * 2 * cols
            asc.cross_core_wait_flag(slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            asc.data_copy(x, sc[offset:], count=2 * cols)
            fence(asc.HardEvent.MTE2_V)
            if valid >= cols:
                _online_full_chunk(prob, x, den, high, alpha[slot * 16:], reduced, scalars, nxt, factor, 2, cols,
                                   i == begin, False, 1, False)
            else:
                # Even a one-tile tail needs its true max and sum for the merge.
                # Start the recurrence at (-1e30, 0) to bypass short-row pre-normalization.
                for h in asc.static_range(2):
                    _online_boundary_row(prob[h * cols:], x[h * cols:], den[h * 8:], high[h * 8:],
                                         alpha[slot * 16 + h * 8:], reduced, scalars, nxt, factor, scratch, valid, cols,
                                         width, False)
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(pr[offset:], prob, count=2 * cols)
            fence(asc.HardEvent.MTE3_V)
            fence(asc.HardEvent.V_MTE2)
            asc.cross_core_set_flag(1 + slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
        if i > begin:
            prev = (i - 1) % 2
            asc.cross_core_wait_flag(PV_READY_BASE + prev * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            _accum_partial(tile, pv[prev * 512:], acc, alpha[prev * 16:], sub * 2, 2, i == begin + 1)

    # Pack max and sum in one aligned 32-byte block after each numerator.
    fence(asc.HardEvent.V_S)
    for h in asc.static_range(2):
        high.set_value(h * 8 + 1, den.get_value(h * 8))
    fence(asc.HardEvent.S_MTE3)
    fence(asc.HardEvent.V_MTE3)
    # 32B blocks (8 fp32): 16-block numerator skipping 1 stat block; 1-block [max, sum] skipping next 16-block num.
    asc.data_copy(dst, acc, asc.DataCopyParams(2, 16, 0, 1))
    asc.data_copy(dst[128:], high, asc.DataCopyParams(2, 1, 0, 16))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def _split_fast(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                slots: asc.GlobalAddress, positions: asc.GlobalAddress, scores: asc.GlobalAddress,
                probs: asc.GlobalAddress, pv_tiles: asc.GlobalAddress, partial: asc.GlobalAddress, rows: int,
                stride: int, pages: asc.ConstExpr[int], splits: asc.ConstExpr[int], scheduled: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    indices, lengths = asc.GlobalTensor(), asc.GlobalTensor()
    indices.set_global_buffer(slots)
    lengths.set_global_buffer(positions)
    offset = core * 2 * 4 * pages * 128
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # 5120 * 4 = 20480 B (20 KiB); partitioned in _vector_fast.
        pipe.init_buffer(buf, 5120 * 4)
        for job in asc.range(core, rows * 8 * splits, CUBE_CORES):
            group = job // splits
            part = job % splits
            end = _visible_end(lengths, indices, group // 8, scheduled)
            tiles = (end + pages * 128 - 1) // (pages * 128)
            begin = tiles * part // splits
            stop = tiles * (part + 1) // splits
            # 1024 = 2 ping-pong slots x 4 Q heads x head_dim=128 fp32 PV scratch per core.
            _vector_fast(buf, scores + offset, probs + offset, pv_tiles + core * 1024, partial, job, end, begin, stop,
                         pages)
    if asc.ascend_is_aic():
        for job in asc.range(core, rows * 8 * splits, CUBE_CORES):
            group = job // splits
            row = group // 8
            part = job % splits
            end = _visible_end(lengths, indices, row, scheduled)
            tiles = (end + pages * 128 - 1) // (pages * 128)
            begin = tiles * part // splits
            stop = tiles * (part + 1) // splits
            if begin < stop:
                owner = row if scheduled else indices.get_value(row).cast(asc.int32)
                _cube(q, k, v, table, scores + offset, probs + offset, pv_tiles, owner, row, group % 8, stride, end,
                      begin, stop, core * 2, pages, False, True)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_fast(partial: asc.GlobalAddress, output: asc.GlobalAddress, splits: asc.ConstExpr[int]):
    """One strided read per Q head. Rescale both numerator and denominator by exp(m_i - max(m))."""
    head = asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(partial + (head // 4 * splits * 4 + head % 4) * 136)
    dst.set_global_buffer(output + head * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Up to five splits (4608 B = 1152 fp32): x [0..680) (5*136), expanded [680..1000) (5*64),
    # peak [1000..1008) (8), weights [1008..1048) (5*8), out bf16[2176..2304) = byte [4352..4608) (256 B).
    pipe.init_buffer(buf, 1152 * 4)
    x = buf.get(asc.float32)
    expanded, peak, weights = x[680:], x[1000:], x[1008:]
    out = buf.get(asc.bfloat16)[2176:]
    # 32B blocks (8 fp32): 17 blocks (136 fp32) per split; src_stride=51 skips 3 sibling Q heads (3 * 17).
    asc.data_copy(x, src, asc.DataCopyParams(splits, 17, 51, 0))
    fence(asc.HardEvent.MTE2_V)
    # Broadcast each split's 8-fp32 stat tail to 8 x 32B blocks (64 fp32): [0..8) = max, [8..16) = sum.
    for s in asc.static_range(splits):
        asc.brcb(expanded[s * 64:], x[s * 136 + 128:], 1, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.max(peak, expanded, expanded[64:], count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for s in asc.static_range(2, splits):
        asc.max(peak, peak, expanded[s * 64:], count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for s in asc.static_range(splits):
        asc.sub(weights[s * 8:], expanded[s * 64:], peak, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(weights, weights, count=splits * 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for s in asc.static_range(splits):
        num, den = x[s * 136:], expanded[s * 64 + 8:]
        asc.mul(num, weights[s * 8:], num, 64, 2, asc.BinaryRepeatParams(1, 0, 1, 8, 0, 8))
        asc.mul(den, den, weights[s * 8:], count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for s in asc.static_range(1, splits):
        asc.add(x, x, x[s * 136:], count=128)
        asc.add(expanded[8:], expanded[8:], expanded[s * 64 + 8:], count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    fence(asc.HardEvent.V_S)
    if expanded.get_value(8) > 0.0:
        asc.div(x, x, expanded[8:], 64, 2, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, x, asc.RoundMode.CAST_RINT, count=128)
    fence(asc.HardEvent.V_MTE3)
    asc.data_copy(dst, out, count=128)


def run_splitk(q, k, v, table, slots, positions, out, tile_pages, splits, scheduled, *, ordered=False):
    rows = len(q)
    scores = q.new_empty(CUBE_CORES * 2 * 4 * tile_pages * 128, dtype=torch.float32)
    probs = q.new_empty(scores.shape)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if not ordered:
        # 2 ping-pong slots x 4 Q heads x 128 fp32 PV tiles; 32 Q heads x splits x 136 fp32 packed partials.
        pv_tiles = q.new_empty(CUBE_CORES * 2 * 4 * 128, dtype=torch.float32)
        partial = q.new_empty(rows * 32 * splits * 136, dtype=torch.float32)
        _split_fast[CUBE_CORES, stream](
            q,
            k,
            v,
            table,
            slots,
            positions,
            scores,
            probs,
            pv_tiles,
            partial,
            rows,
            table.stride(0),
            tile_pages,
            splits,
            scheduled,
        )
        _merge_fast[rows * 32, stream](partial, out, splits)
        return out

    capacity = (table.size(1) + tile_pages - 1) // tile_pages
    # 8 KV heads: maxima 2*(splits-1) x 32 fp32, partial capacity x 512 fp32 (4x128), stats capacity x 64 fp32.
    maxima = q.new_empty(rows * 8 * 2 * (splits - 1) * 32, dtype=torch.float32)
    partial = q.new_empty(rows * 8 * capacity * 512, dtype=torch.float32)
    stats = q.new_empty(rows * 8 * capacity * 64, dtype=torch.float32)
    for prefix_only in (True, False):
        _split_kernel[CUBE_CORES, stream](
            q,
            k,
            v,
            table,
            slots,
            positions,
            scores,
            probs,
            maxima,
            partial,
            stats,
            rows,
            table.stride(0),
            capacity,
            tile_pages,
            splits,
            scheduled,
            prefix_only,
        )
    _merge[rows * 32, stream](slots, positions, partial, stats, out, capacity, tile_pages, scheduled)
    return out
