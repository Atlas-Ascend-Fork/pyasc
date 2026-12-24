# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged GQA using double-buffered L1/L0 pages and one softmax per split.

Each Cube core computes QK for four queries sharing one KV head. Two Vector
subcores form probabilities while the Cube core waits. It then accumulates PV
in L0C across the split. A single short split writes BF16 output directly.
Longer contexts merge FP32 partials in a fixed order.
"""

import ctypes
import asc
from kernels.vector_reduce import reduce_row
import asc.runtime.config as config
import torch
from kernels.attention.cube_decode import fence
from kernels.attention.decode_paged_attn import merge_kernel

# Ascend 910B4 AIC count (40 AIVs at 1:2 mix ratio).
CUBE_CORES = 20


@asc.jit
def tile_mm(
    query,
    cache,
    pages,
    stage,
    partial,
    job,
    group,
    head,
    first,
    stop,
    owner,
    stride,
    width,
    length,
    pv: asc.ConstExpr,
    nz: asc.ConstExpr,
    rows: asc.ConstExpr,
):
    # Alternate 4x128 (or 16x128) query/probability tiles and 128x128 KV tiles.
    # The A1/B1 offsets share the same byte-addressed L1 (73728 B = 72 KiB total; counts in elements):
    #   a1: A1 [0..8192 B), 4096 bf16 = 2 ping-pong slots x [16, 128] (2048 bf16 = 4 KiB each)
    #   b1: B1 [8192..73728 B), 32768 bf16 = 2 ping-pong slots x [128, 128] (16384 bf16 = 32 KiB each)
    #   a2: A2 [0..8192 B), 4096 bf16; b2: B2 [0..65536 B), 32768 bf16 (64 KiB)
    #   co: CO1 [0..16384 B), 4096 fp32 = 2 ping-pong QK slots x [16, 128] (2048 fp32 each; slot 0 accumulates PV)
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 4096)
    if not pv:
        # Nd2NzParams(nd_num=1, n_value=rows, d_value=128, ..., src_d_value=128, dst_nz_c0_stride=16, ...).
        asc.data_copy(a1, query[group * rows * 128:], asc.Nd2NzParams(1, rows, 128, 0, 128, 16, 1, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        # LoadData2DParams: repeat_times=8 (128/16 fractals of 16x16), src_stride=1, if_transpose=False.
        asc.load_data(a2, a1, asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
    # Only signal slot reuse when a later page will consume the event.
    for page in asc.range(first, stop):
        slot = (page - first) % 2
        physical = pages.get_value(owner * stride + page)
        off = (page - first) * 128
        if page >= first + 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        if pv:
            # 2048 bf16 = [16, 128] per slot; Nd2NzParams copies [rows, 128] with src_d_value=width.
            asc.data_copy(a1[slot * 2048:], stage[off:], asc.Nd2NzParams(1, rows, 128, 0, width, 16, 1, 0))
        if nz:
            # NZ KV page (8 kv_heads, 8 C1, 128 tokens, 16 C0): 8 * 128 * 16 = 16384 bf16 (32 KiB) per head.
            addr = (physical * 8 + head) * 16384
            # Each NZ channel stripe has 128 token slots (128 x 32B blocks). Move only live 16-token
            # blocks on a short tail (<= half page), keeping the same L1 stride and MMAD order.
            remaining = length - page * 128
            if remaining <= 64:
                blocks = (remaining + 15) // 16 * 16
                asc.data_copy(b1[slot * 16384:], cache[addr:], asc.DataCopyParams(8, blocks, 128 - blocks,
                                                                                  128 - blocks))
            else:
                asc.data_copy(b1[slot * 16384:], cache[addr:], count=16384)
        else:
            # Token-major page (128 tokens, 8 kv_heads, 128): 1024 = 128 * 8 (and src_d_value = 8 * 128 bf16).
            addr = (physical * 1024 + head) * 128
            asc.data_copy(b1[slot * 16384:], cache[addr:], asc.Nd2NzParams(1, 128, 128, 0, 1024, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if page >= first + 2:
            # 910B4 TPipe reserves M_MTE1 IDs 0..2; use 3 and 4 for the two L0 ping-pong slots.
            asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
        if pv:
            asc.load_data(a2[slot * 2048:], a1[slot * 2048:], asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
            # Transpose V [128, 128] across 8 K-fractal rows: 256 bf16/fractal, 2048 bf16 (8 fractals)/stripe.
            for tile in asc.static_range(8):
                asc.load_data(
                    b2[slot * 16384 + tile * 2048:],
                    b1[slot * 16384 + tile * 256:],
                    asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0),
                )
        else:
            # 64 = 8 x 8 fractals of 16x16 (128x128); if_transpose=False yields Q @ K^T.
            asc.load_data(b2[slot * 16384:], b1[slot * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        if page + 2 < stop:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        if pv:
            valid = length - page * 128
            if valid > 128:
                valid = page - page + 128
            asc.mmad(
                co,
                a2[slot * 2048:],
                b2[slot * 16384:],
                asc.MmadParams(m=rows, n=128, k=valid, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=(page == first)),
            )
        else:
            if page >= first + 2:
                asc.wait_flag(asc.HardEvent.FIX_M, slot)
            asc.mmad(
                co[slot * 2048:],
                a2,
                b2[slot * 16384:],
                asc.MmadParams(m=rows, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True),
            )
            asc.set_flag(asc.HardEvent.M_FIX, slot)
            asc.wait_flag(asc.HardEvent.M_FIX, slot)
            # src_stride=16 matches the 16-row padded CO1 height; slot * 2048 = 16 * 128 fp32.
            asc.fixpipe(
                stage[off:],
                co[slot * 2048:],
                asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=16, dst_stride=width),
                asc.FixpipeConfig.cfg_row_major(),
            )
            if page + 2 < stop:
                asc.set_flag(asc.HardEvent.FIX_M, slot)
        if page + 2 < stop:
            asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
    if pv and first < stop:
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        if partial.dtype == asc.bfloat16:
            asc.fixpipe(
                partial[job * rows * 128:],
                co,
                asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=16, dst_stride=128,
                                      quant_pre=asc.QuantModes.F322BF16),
                asc.FixpipeConfig.cfg_row_major(),
            )
        else:
            # 544 = 4 Q heads x 136 fp32 (128 numerator + 8-fp32 slot for [max, sum]); src_stride=16 padded CO1 rows.
            asc.fixpipe(
                partial[job * 544:],
                co,
                asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=16, dst_stride=136),
                asc.FixpipeConfig.cfg_row_major(),
            )
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def visible_length(lengths, indices, row, scheduled: asc.ConstExpr):
    length = lengths.get_value(row).cast(asc.int32)
    if scheduled:
        length += 1
        if indices.get_value(row) < 0:
            length = row - row
    return length


@asc.jit
def single_split_product(query, cache, pages, scratch, output, indices, lengths, job, stride, width, pv: asc.ConstExpr,
                         nz: asc.ConstExpr, scheduled: asc.ConstExpr):
    row = job // 8
    length = visible_length(lengths, indices, row, scheduled)
    if length > 0:
        owner = row if scheduled else indices.get_value(row)
        # Each score slot has two flags. Cube signals QK completion with
        # the even flag. Both Vector subcores signal probabilities with the odd flag.
        slot = job // CUBE_CORES % 2
        if pv:
            asc.cross_core_wait_flag(1 + 2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
        tile_mm(query, cache, pages, scratch[slot * 4 * width:], output, job, job, job % 8, 0, (length + 127) // 128,
                owner, stride, width, length, pv, nz, 4)
        if not pv:
            asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)


@asc.jit
def run_cube(q, k, v, table, owners, ends, scores, probs, part, jobs, splits: asc.ConstExpr, stride, width,
             nz: asc.ConstExpr, scheduled: asc.ConstExpr, score_slots: asc.ConstExpr):
    query, key, value, pages, ids, lengths, sc, pr, partial = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    core = asc.get_block_idx() // asc.get_task_ratio()
    query.set_global_buffer(q)
    key.set_global_buffer(k)
    value.set_global_buffer(v)
    pages.set_global_buffer(table)
    ids.set_global_buffer(owners)
    lengths.set_global_buffer(ends)
    sc.set_global_buffer(scores + core * score_slots * 4 * width)
    pr.set_global_buffer(probs + core * score_slots * 4 * width)
    partial.set_global_buffer(part)
    if score_slots == 2:
        # Look ahead by one KV head while the Vector cores normalize the
        # current one. Large batches with long contexts saturate HBM already.
        ahead = (core - core) + CUBE_CORES
        # Disable lookahead when >= 16 requests (16 * 8 KV heads) and context > 2048 tokens (16 pages).
        if jobs >= 16 * 8:
            if visible_length(lengths, ids, core // 8, scheduled) > 2048:
                ahead = core - core
        for job in asc.range(core, jobs + ahead, CUBE_CORES):
            if job < jobs:
                single_split_product(query, key, pages, sc, partial, ids, lengths, job, stride, width, False, nz,
                                     scheduled)
            if job >= ahead:
                single_split_product(query, value, pages, pr, partial, ids, lengths, job - ahead, stride, width, True,
                                     nz, scheduled)
    else:
        for job in asc.range(core, jobs, CUBE_CORES):
            group = job // splits
            row = group // 8
            head = group % 8
            split = job % splits
            owner = row if scheduled else ids.get_value(row)
            length = visible_length(lengths, ids, row, scheduled)
            num = (length + 127) // 128
            first = num * split // splits
            stop = num * (split + 1) // splits
            if first < stop:
                tile_mm(query, key, pages, sc, partial, job, group, head, first, stop, owner, stride, width, length,
                        False, nz, 4)
                # Cross-core sync (mode_id=2 intra-core AIC<->AIV): flag 0 = QK ready, flag 1 = probs ready.
                asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                tile_mm(query, value, pages, pr, partial, job, group, head, first, stop, owner, stride, width, length,
                        True, nz, 4)


@asc.jit
def run_vec(owners, ends, scores, probs, part, jobs, splits: asc.ConstExpr, width, scheduled: asc.ConstExpr):
    pipe = asc.TPipe()
    core = asc.get_block_idx() // asc.get_task_ratio()
    sub = asc.get_sub_block_idx()
    lengths, sc, pr, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    lengths.set_global_buffer(ends)
    indices = asc.GlobalTensor()
    indices.set_global_buffer(owners)
    sc.set_global_buffer(scores + (core * 4 + sub * 2) * width)
    pr.set_global_buffer(probs + (core * 4 + sub * 2) * width)
    partial.set_global_buffer(part)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (65536 B = 64 KiB = 16384 fp32): x fp32[0..4096) (16384 B, 4096-token score chunk),
    # tmp [4096..4128) (128 B, scalar / [high, den]), scratch [4128..8192) (4064 fp32 for reduce_row),
    # raw bf16[16384..20480) = byte [32768..40960) (8192 B, 4096 bf16 probs).
    pipe.init_buffer(buf, 65536)
    x = buf.get(asc.float32)
    tmp = x[4096:]
    scratch = x[4128:]
    raw = buf.get(asc.bfloat16)[16384:]
    for job in asc.range(core, jobs, CUBE_CORES):
        row = job // (splits * 8)
        split = job % splits
        length = visible_length(lengths, indices, row, scheduled)
        num = (length + 127) // 128
        first = num * split // splits * 128
        stop = num * (split + 1) // splits * 128
        if stop > length:
            stop = length
        n = stop - first
        if n > 0:
            asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
        # 2 of 4 Q heads per AIV subcore; 136 = 128 numerator + 8-fp32 [high, den]; -1e30 sentinel max.
        for h in asc.static_range(2):
            dest = (job * 4 + sub * 2 + h) * 136
            tmp.set_value(0, -1e30)
            high = tmp.get_value(0)
            den = high * 0.0
            for off in asc.range(0, n, 4096):
                size = n - off
                if size > 4096:
                    size = off - off + 4096
                # 32B DMA alignment = 8 fp32 elements.
                asc.data_copy(x, sc[h * width + off:], count=(size + 7) // 8 * 8)
                fence(asc.HardEvent.MTE2_V)
                reduce_row(tmp, x, scratch, size, True)
                fence(asc.HardEvent.V_S)
                mx = tmp.get_value(0)
                if mx > high:
                    high = mx
                fence(asc.HardEvent.V_MTE2)
            # Attention scale 1 / sqrt(128) for head_dim=128.
            high = high * 0.08838834764831845
            for off in asc.range(0, n, 4096):
                size = n - off
                if size > 4096:
                    size = off - off + 4096
                # Short splits still have their complete score row in UB.
                if n > 4096:
                    asc.data_copy(x, sc[h * width + off:], count=(size + 7) // 8 * 8)
                    fence(asc.HardEvent.MTE2_V)
                asc.muls(x, x, 0.08838834764831845, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.adds(x, x, 0.0 - high, count=size)
                # 32B DMA alignment = 16 bf16 elements.
                asc.duplicate(raw, 0.0, count=(size + 15) // 16 * 16)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(x, x, count=size)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                reduce_row(tmp, x, scratch, size, False)
                asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=size)
                fence(asc.HardEvent.V_S)
                den = den + tmp.get_value(0)
                fence(asc.HardEvent.V_MTE3)
                asc.data_copy(pr[h * width + off:], raw, count=(size + 15) // 16 * 16)
                fence(asc.HardEvent.MTE3_V)
                fence(asc.HardEvent.V_MTE2)
            if n <= 0:
                asc.duplicate(x, 0.0, count=128)
                fence(asc.HardEvent.V_MTE3)
                asc.data_copy(partial[dest:], x, count=128)
                fence(asc.HardEvent.MTE3_V)
            tmp.set_value(0, high)
            tmp.set_value(1, den)
            fence(asc.HardEvent.S_MTE3)
            # Store trailing 32B block (8 fp32) with [high, den] after the 128-fp32 numerator.
            asc.data_copy(partial[dest + 128:], tmp, count=8)
            fence(asc.HardEvent.MTE3_S)
        if n > 0:
            asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)


@asc.jit
def single_split_softmax(owners, ends, scores, probs, out, jobs, width, scheduled: asc.ConstExpr,
                         score_slots: asc.ConstExpr):
    """Normalize a complete head in UB so the Cube can store PV directly."""
    core = asc.get_block_idx() // asc.get_task_ratio()
    sub = asc.get_sub_block_idx()
    lengths, sc, pr, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    lengths.set_global_buffer(ends)
    indices = asc.GlobalTensor()
    indices.set_global_buffer(owners)
    sc.set_global_buffer(scores + (core * score_slots * 4 + sub * 2) * width)
    pr.set_global_buffer(probs + (core * score_slots * 4 + sub * 2) * width)
    output.set_global_buffer(out)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (98304 B = 96 KiB = 24576 fp32): x fp32[0..8192) (32768 B, max 8192-token score row),
    # scalar [8192..8224) (128 B), scratch [8224..16384) (8160 fp32 for reduce_row),
    # raw bf16[32768..40960) = byte [65536..81920) (16384 B, 8192 bf16 probs); 16384 B spare tail.
    pipe.init_buffer(buf, 98304)
    x = buf.get(asc.float32)
    scalar = x[8192:]
    scratch = x[8224:]
    raw = buf.get(asc.bfloat16)[32768:]
    for job in asc.range(core, jobs, CUBE_CORES):
        slot = job // CUBE_CORES % score_slots
        n = visible_length(lengths, indices, job // 8, scheduled)
        if n > 0:
            asc.cross_core_wait_flag(slot * 2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            # 2 of 4 Q heads per AIV subcore; 32B alignment = 8 fp32 (scores) / 16 bf16 (probs).
            for h in asc.static_range(2):
                asc.data_copy(x, sc[(slot * 4 + h) * width:], count=(n + 7) // 8 * 8)
                fence(asc.HardEvent.MTE2_V)
                reduce_row(scalar, x, scratch, n, True)
                fence(asc.HardEvent.V_S)
                # Attention scale 1 / sqrt(128) for head_dim=128.
                high = scalar.get_value(0) * 0.08838834764831845
                asc.muls(x, x, 0.08838834764831845, count=n)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.adds(x, x, 0.0 - high, count=n)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(x, x, count=n)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                reduce_row(scalar, x, scratch, n, False)
                fence(asc.HardEvent.V_S)
                inv = 1.0 / scalar.get_value(0)
                asc.muls(x, x, inv, count=n)
                asc.duplicate(raw, 0.0, count=(n + 15) // 16 * 16)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=n)
                fence(asc.HardEvent.V_MTE3)
                asc.data_copy(pr[(slot * 4 + h) * width:], raw, count=(n + 15) // 16 * 16)
                fence(asc.HardEvent.MTE3_V)
                fence(asc.HardEvent.V_MTE2)
            asc.cross_core_set_flag(1 + slot * 2, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
        else:
            # Zero 256 = 2 Q heads x 128 head_dim bf16 outputs for an empty row.
            asc.duplicate(raw, 0.0, count=256)
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(output[(job * 4 + sub * 2) * 128:], raw, count=256)
            fence(asc.HardEvent.MTE3_V)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def fused(
    q: asc.GlobalAddress,
    k: asc.GlobalAddress,
    v: asc.GlobalAddress,
    table: asc.GlobalAddress,
    owners: asc.GlobalAddress,
    ends: asc.GlobalAddress,
    scores: asc.GlobalAddress,
    probs: asc.GlobalAddress,
    part: asc.GlobalAddress,
    jobs: int,
    splits: asc.ConstExpr[int],
    stride: int,
    width: int,
    nz: asc.ConstExpr[bool],
    scheduled: asc.ConstExpr[bool],
    score_slots: asc.ConstExpr[int],
):
    if asc.ascend_is_aic():
        run_cube(q, k, v, table, owners, ends, scores, probs, part, jobs, splits, stride, width, nz, scheduled,
                 score_slots)
    if asc.ascend_is_aiv():
        if part.dtype == asc.bfloat16:
            single_split_softmax(owners, ends, scores, probs, part, jobs, width, scheduled, score_slots)
        else:
            run_vec(owners, ends, scores, probs, part, jobs, splits, width, scheduled)


def split_decode(q, k, v, table, owners, ends, splits=2, *, output=None, scheduled=False):
    """With scheduled=True, each row owns a request and the metadata inputs are its slot and position."""
    # q: (B, 32 Q heads, 128); k/v: token-major (128, 8, 128) or NZ (8 kv_heads, 8 C1, 128 tokens, 16 C0).
    if (q.ndim != 3 or q.shape[1:] != (32, 128) or k.shape[1:] not in ((128, 8, 128), (8, 8, 128, 16)) or q.size(0) == 0
            or v.shape != k.shape or table.ndim != 2 or table.stride(1) != 1 or owners.shape != ends.shape
            or owners.shape != q.shape[:1] or splits not in (1, 2, 4, 8, 16)):
        raise ValueError("Expected a packed Qwen3 decode batch with 128-token KV pages")
    batch = len(q)
    stride = table.stride(0)
    jobs = batch * 8 * splits
    # Each Cube owns four score rows per slot, one for each query head in its group.
    width = ((table.shape[1] + splits - 1) // splits) * 128
    # 8192 tokens (64 pages) max fits one 32 KiB FP32 row in single_split_softmax UB.
    direct_output = splits == 1 and width <= 8192
    # A short prefill can present several query rows from one page table.
    # Overlap independent requests in decode, with one page-table row per query.
    score_slots = 2 if direct_output and jobs > CUBE_CORES and table.size(0) == batch else 1
    scores = q.new_empty(CUBE_CORES * score_slots * 4 * width, dtype=torch.float32)
    probs = q.new_empty(scores.shape)
    out = torch.empty_like(q) if output is None else output
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError("Expected a contiguous output matching the query")
    st = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if direct_output:
        fused[CUBE_CORES, st](q, k, v, table, owners, ends, scores, probs, out, jobs, splits, stride, width,
                              k.ndim == 5, scheduled, score_slots)
        return out
    # 544 = 4 Q heads x 136 fp32 (128 numerator + 8-fp32 [max, sum]) per job.
    partial = q.new_empty(jobs * 544, dtype=torch.float32)
    fused[CUBE_CORES, st](q, k, v, table, owners, ends, scores, probs, partial, jobs, splits, stride, width,
                          k.ndim == 5, scheduled, score_slots)
    # 2047 = 65535 // 32 rows per launch (32 Q heads/row, uint16 max grid block count).
    for start in range(0, batch, 2047):
        rows = min(2047, batch - start)
        merge_kernel[rows * 32, st](partial[start * 8 * splits * 544:], out[start:], splits)
    return out
