# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Select the highest-scoring 512 QSA groups in parallel across vector cores."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit
def _sort_runs(scores, labels, pairs, temp, runs: asc.ConstExpr[int]):
    # sort32 outputs 32 (score: fp32, label: u32) pairs = 64 fp32 words per run;
    # repeat_time=16 * runs sorts 512 items per run, then valid_bit=15 (0b1111) merges 4x32->128 and 4x128->512.
    asc.sort32(pairs, scores, labels, repeat_time=16 * runs)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Merge sixteen sorted runs of 32 into four runs of 128, then one run of 512.
    src32 = asc.MrgSortSrcList(asc.float32, pairs, pairs[64:], pairs[128:], pairs[192:])
    asc.mrg_sort(temp, src32,
                 asc.MrgSort4Info([32, 32, 32, 32], if_exhausted_suspension=False, valid_bit=15, repeat_times=4 * runs))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    src128 = asc.MrgSortSrcList(asc.float32, temp, temp[256:], temp[512:], temp[768:])
    asc.mrg_sort(pairs, src128,
                 asc.MrgSort4Info([128, 128, 128, 128], if_exhausted_suspension=False, valid_bit=15, repeat_times=runs))
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_groups_ub(
    scores: asc.GlobalAddress,
    offsets: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    queries: int,
    cols: int,
    start: int,
    tiles: int,
):
    """Evaluate the exact 4-ary merge tree up to 256 tiles (512K context) entirely inside UB."""
    src, ix, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ix.set_global_buffer(offsets)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (110624 B = 27656 4-byte words):
    #   [0..4096)     fp32 vals_both (2 ping-pong banks x 4 tiles x 512 scores)
    #   [4096..6144)  u32  labels    (4 tiles x 512 group indices)
    #   [6144..6656)  u32  lane      (0..511 within-tile offsets)
    #   [6656..7168)  u32  ids       (512 gather byte-offsets into (score, id) pairs)
    #   [7168..11264) fp32 pairs     (4 tiles x 512 sorted pairs = 4096 words)
    #   [11264..15360) fp32 temp     (4096-word merge scratch)
    #   [15360..27648) fp32 lv1/lv2/lv3 (three 4-ary tree levels x 4096 words, up to 256 tiles)
    #   [27648..27656) i32  info     (32B-aligned 2-word trailer: [valid_tokens, 0])
    pipe.init_buffer(buf, 110624)
    vals_both = buf.get(asc.float32)
    labels = buf.get(asc.uint32)[4096:]
    lane = buf.get(asc.uint32)[6144:]
    ids = buf.get(asc.uint32)[6656:]
    pairs = vals_both[7168:]
    temp = vals_both[11264:]
    lv1 = vals_both[15360:]
    lv2 = vals_both[19456:]
    lv3 = vals_both[23552:]
    info = buf.get(asc.int32)[27648:]

    asc.data_copy(lane, ix, count=512)
    asc.data_copy(ids, ix[1024:], count=512)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)

    n_lv1 = tiles.ceildiv(4)
    n_lv2 = n_lv1.ceildiv(4)
    n_lv3 = n_lv2.ceildiv(4)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()

    for row in asc.range(bid, rows, bnum):
        stop = (start + row % queries + 1) // 4
        cnt1 = row * 0
        cnt2 = row * 0
        cnt3 = row * 0

        nt0 = tiles.min(4)
        v0 = stop.max(0).min(nt0 * 512)
        if v0 < nt0 * 512:
            asc.duplicate(vals_both, -float("inf"), count=nt0 * 512)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        if v0 > 0:
            src.set_global_buffer(scores + row * cols)
            asc.data_copy_pad(vals_both, src, asc.DataCopyExtParams(1, v0 * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        # Restore invalid lanes in a partial 32-byte DMA block (8 fp32) to -inf.
        if v0 % 8:
            asc.set_flag(asc.HardEvent.MTE2_S, 0)

        for g1 in asc.range(n_lv1):
            bank = g1 % 2
            nbank = 1 - bank
            t0 = g1 * 4
            nt = (tiles - t0).min(4)
            col0 = t0 * 512
            valid = (stop - col0).max(0).min(nt * 512)
            vals = vals_both[bank * 2048:]

            if g1 + 1 < n_lv1:
                t1 = (g1 + 1) * 4
                nt1 = (tiles - t1).min(4)
                col1 = t1 * 512
                v1 = (stop - col1).max(0).min(nt1 * 512)
                if g1 >= 1:
                    asc.wait_flag(asc.HardEvent.V_MTE2, nbank)
                if v1 < nt1 * 512:
                    asc.duplicate(vals_both[nbank * 2048:], -float("inf"), count=nt1 * 512)
                    asc.set_flag(asc.HardEvent.V_MTE2, 3)
                    asc.wait_flag(asc.HardEvent.V_MTE2, 3)
                if v1 > 0:
                    src.set_global_buffer(scores + row * cols + col1)
                    asc.data_copy_pad(vals_both[nbank * 2048:], src, asc.DataCopyExtParams(1, v1 * 4, 0, 0, 0),
                                      asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
                asc.set_flag(asc.HardEvent.MTE2_V, nbank)
                if v1 % 8:
                    asc.set_flag(asc.HardEvent.MTE2_S, nbank)

            if valid % 8:
                asc.wait_flag(asc.HardEvent.MTE2_S, bank)
                for ii in asc.range(valid, valid.ceildiv(8) * 8):
                    vals.set_value(ii, -float("inf"))
                asc.set_flag(asc.HardEvent.S_V, bank)
                asc.wait_flag(asc.HardEvent.S_V, bank)
            asc.wait_flag(asc.HardEvent.MTE2_V, bank)

            for k in asc.range(nt):
                asc.adds(labels[k * 512:].reinterpret_cast(asc.int32), lane.reinterpret_cast(asc.int32), col0 + k * 512,
                         count=512)
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            if nt == 4:
                _sort_runs(vals, labels, pairs, temp, 4)
            else:
                if nt == 3:
                    _sort_runs(vals, labels, pairs, temp, 3)
                else:
                    if nt == 2:
                        _sort_runs(vals, labels, pairs, temp, 2)
                    else:
                        _sort_runs(vals, labels, pairs, temp, 1)
                asc.duplicate(pairs[nt * 1024:], -float("inf"), count=(4 - nt) * 1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)

            if g1 + 2 < n_lv1:
                asc.set_flag(asc.HardEvent.V_MTE2, bank)

            s0 = asc.MrgSortSrcList(asc.float32, pairs, pairs[1024:], pairs[2048:], pairs[3072:])
            asc.mrg_sort(
                temp, s0,
                asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15, repeat_times=1))
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            if n_lv1 == 1:
                asc.adds(pairs, temp, 0.0, count=1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            else:
                asc.adds(lv1[cnt1 * 1024:], temp, 0.0, count=1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                cnt1 = cnt1 + 1
                if cnt1 == 4 or g1 + 1 == n_lv1:
                    if cnt1 < 4:
                        asc.duplicate(lv1[cnt1 * 1024:], -float("inf"), count=(4 - cnt1) * 1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                    s1 = asc.MrgSortSrcList(asc.float32, lv1, lv1[1024:], lv1[2048:], lv1[3072:])
                    asc.mrg_sort(
                        temp, s1,
                        asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15,
                                         repeat_times=1))
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    cnt1 = row * 0
                    if n_lv2 == 1:
                        asc.adds(pairs, temp, 0.0, count=1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                    else:
                        asc.adds(lv2[cnt2 * 1024:], temp, 0.0, count=1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        cnt2 = cnt2 + 1
                        if cnt2 == 4 or g1 + 1 == n_lv1:
                            if cnt2 < 4:
                                asc.duplicate(lv2[cnt2 * 1024:], -float("inf"), count=(4 - cnt2) * 1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                            s2 = asc.MrgSortSrcList(asc.float32, lv2, lv2[1024:], lv2[2048:], lv2[3072:])
                            asc.mrg_sort(
                                temp, s2,
                                asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15,
                                                 repeat_times=1))
                            asc.pipe_barrier(asc.PipeID.PIPE_V)
                            cnt2 = row * 0
                            if n_lv3 == 1:
                                asc.adds(pairs, temp, 0.0, count=1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                            else:
                                asc.adds(lv3[cnt3 * 1024:], temp, 0.0, count=1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                                cnt3 = cnt3 + 1
                                if g1 + 1 == n_lv1:
                                    if cnt3 < 4:
                                        asc.duplicate(lv3[cnt3 * 1024:], -float("inf"), count=(4 - cnt3) * 1024)
                                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                                    s3 = asc.MrgSortSrcList(asc.float32, lv3, lv3[1024:], lv3[2048:], lv3[3072:])
                                    asc.mrg_sort(
                                        pairs, s3,
                                        asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False,
                                                         valid_bit=15, repeat_times=1))
                                    asc.pipe_barrier(asc.PipeID.PIPE_V)

        # Output row layout: 512 sorted int32 group IDs (2048 B) + 2-int32 trailer [valid_tokens, 0] (8 B) = 514 words.
        dst.set_global_buffer(output + row * 514)
        out_ids = labels.reinterpret_cast(asc.int32)
        asc.gather(out_ids, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(vals_both, out_ids, asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(vals_both, vals_both, -1.0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _sort_runs(vals_both, out_ids.reinterpret_cast(asc.uint32), pairs, temp, 1)
        asc.gather(out_ids, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(dst, out_ids, asc.DataCopyExtParams(1, 2048, 0, 0, 0))
        info.set_value(0, start + row % queries + 1)
        info.set_value(1, 0)
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(dst[512:], info, asc.DataCopyExtParams(1, 8, 0, 0, 0))
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        asc.set_flag(asc.HardEvent.MTE3_S, 0)
        asc.wait_flag(asc.HardEvent.MTE3_S, 0)
        asc.set_flag(asc.HardEvent.V_MTE2, 3)
        asc.wait_flag(asc.HardEvent.V_MTE2, 3)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _sort_tiles(scores: asc.GlobalAddress, offsets: asc.GlobalAddress, output: asc.GlobalAddress, queries: int,
                cols: int, start: int, tiles: int, first: int):
    job = first + asc.get_block_idx()
    row = job // tiles
    col = job % tiles * 512
    stop = (start + row % queries + 1) // 4
    count = (stop - col).max(0).min(512)
    src, ix, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    src.set_global_buffer(scores + row * cols + col)
    ix.set_global_buffer(offsets)
    dst.set_global_buffer(output + job * 1024)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B = 3072 words): values[0..512), labels[512..1024), pairs[1024..2048), temp[2048..3072).
    pipe.init_buffer(buf, 12288)
    values = buf.get(asc.float32)
    labels = buf.get(asc.uint32)[512:]
    pairs = values[1024:]
    temp = values[2048:]
    asc.data_copy(labels, ix, count=512)
    # DMA pads a partial final 32-byte block. Restore its invalid lanes before sorting.
    if count < 512:
        asc.duplicate(values, -float("inf"), count=512)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    if count > 0:
        asc.data_copy_pad(values, src, asc.DataCopyExtParams(1, count * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
    if count % 8:
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        for i in asc.range(count, count.ceildiv(8) * 8):
            values.set_value(i, -float("inf"))
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.adds(labels.reinterpret_cast(asc.int32), labels.reinterpret_cast(asc.int32), col, count=512)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _sort_runs(values, labels, pairs, temp, 1)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, pairs, count=1024)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_tiles(src: asc.GlobalAddress, offsets: asc.GlobalAddress, dst: asc.GlobalAddress, queries: int, lists: int,
                 start: int, first: int, final: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    tasks = lists.ceildiv(4)
    row = job // tasks
    part = job % tasks * 4
    count = (lists - part).min(4)
    source, ix, out = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    source.set_global_buffer(src + (row * lists + part) * 1024)
    ix.set_global_buffer(offsets + 1024)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (40960 B = 10240 words): data[0..4096) (4 x 512 pairs), pairs[4096..8192), aux[8192..10240) (info/ids).
    pipe.init_buffer(buf, 40960)
    data = buf.get(asc.float32)
    pairs = data[4096:]
    aux = data[8192:]
    ids = aux.reinterpret_cast(asc.uint32)[512:]
    if count < 4:
        asc.duplicate(data, -float("inf"), count=4096)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.data_copy(data, source, count=count * 1024)
    if final:
        asc.data_copy(ids, ix, count=512)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    srcs = asc.MrgSortSrcList(asc.float32, data, data[1024:], data[2048:], data[3072:])
    asc.mrg_sort(pairs, srcs,
                 asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15, repeat_times=1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if final:
        # Order the winning groups by key position so windows can use a binary search.
        out.set_global_buffer(dst + row * 514)
        labels = data.reinterpret_cast(asc.int32)[512:]
        asc.gather(labels, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(data, labels, asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(data, data, -1.0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _sort_runs(data, labels.reinterpret_cast(asc.uint32), pairs, data[2048:], 1)
        asc.gather(labels, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(out, labels, asc.DataCopyExtParams(1, 2048, 0, 0, 0))
        info = aux.reinterpret_cast(asc.int32)
        info.set_value(0, start + row % queries + 1)
        info.set_value(1, 0)
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(out[512:], info, asc.DataCopyExtParams(1, 8, 0, 0, 0))
    else:
        out.set_global_buffer(dst + job * 1024)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out, pairs, count=1024)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_groups_with_runs(
    scores: asc.GlobalAddress,
    offsets: asc.GlobalAddress,
    qk_runs: asc.GlobalAddress,
    pv_runs: asc.GlobalAddress,
    rows: int,
    queries: int,
    cols: int,
    start: int,
    tiles: int,
    page_size: asc.ConstExpr[int],
):
    """Evaluate exact 4-ary merge tree in UB and emit 1-int32 packed same-page runs for QK and PV."""
    src, ix, qkr, pvr = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ix.set_global_buffer(offsets)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (115200 B = 28800 words): [0..27648) matches _merge_groups_ub; 32B-aligned run buffers follow:
    #   [27656..28200) i32 qk_ub (32 16-group QK tiles x (1 count + 16 runs) = 544 i32)
    #   [28200..28720) i32 pv_ub (8 64-group PV strips x (1 count + 64 runs) = 520 i32)
    pipe.init_buffer(buf, 115200)
    vals_both = buf.get(asc.float32)
    labels = buf.get(asc.uint32)[4096:]
    lane = buf.get(asc.uint32)[6144:]
    ids = buf.get(asc.uint32)[6656:]
    pairs = vals_both[7168:]
    temp = vals_both[11264:]
    lv1 = vals_both[15360:]
    lv2 = vals_both[19456:]
    lv3 = vals_both[23552:]
    qk_ub = buf.get(asc.int32)[27656:]
    pv_ub = buf.get(asc.int32)[28200:]

    asc.data_copy(lane, ix, count=512)
    asc.data_copy(ids, ix[1024:], count=512)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)

    n_lv1 = tiles.ceildiv(4)
    n_lv2 = n_lv1.ceildiv(4)
    n_lv3 = n_lv2.ceildiv(4)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    pg_groups = page_size // 4 if page_size else 1

    for row in asc.range(bid, rows, bnum):
        stop = (start + row % queries + 1) // 4
        cnt1 = row * 0
        cnt2 = row * 0
        cnt3 = row * 0

        nt0 = tiles.min(4)
        v0 = stop.max(0).min(nt0 * 512)
        if v0 < nt0 * 512:
            asc.duplicate(vals_both, -float("inf"), count=nt0 * 512)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        if v0 > 0:
            src.set_global_buffer(scores + row * cols)
            asc.data_copy_pad(vals_both, src, asc.DataCopyExtParams(1, v0 * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        # Restore invalid lanes in a partial 32-byte DMA block (8 fp32) to -inf.
        if v0 % 8:
            asc.set_flag(asc.HardEvent.MTE2_S, 0)

        for g1 in asc.range(n_lv1):
            bank = g1 % 2
            nbank = 1 - bank
            t0 = g1 * 4
            nt = (tiles - t0).min(4)
            col0 = t0 * 512
            valid = (stop - col0).max(0).min(nt * 512)
            vals = vals_both[bank * 2048:]

            if g1 + 1 < n_lv1:
                t1 = (g1 + 1) * 4
                nt1 = (tiles - t1).min(4)
                col1 = t1 * 512
                v1 = (stop - col1).max(0).min(nt1 * 512)
                if g1 >= 1:
                    asc.wait_flag(asc.HardEvent.V_MTE2, nbank)
                if v1 < nt1 * 512:
                    asc.duplicate(vals_both[nbank * 2048:], -float("inf"), count=nt1 * 512)
                    asc.set_flag(asc.HardEvent.V_MTE2, 3)
                    asc.wait_flag(asc.HardEvent.V_MTE2, 3)
                if v1 > 0:
                    src.set_global_buffer(scores + row * cols + col1)
                    asc.data_copy_pad(vals_both[nbank * 2048:], src, asc.DataCopyExtParams(1, v1 * 4, 0, 0, 0),
                                      asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
                asc.set_flag(asc.HardEvent.MTE2_V, nbank)
                if v1 % 8:
                    asc.set_flag(asc.HardEvent.MTE2_S, nbank)

            if valid % 8:
                asc.wait_flag(asc.HardEvent.MTE2_S, bank)
                for ii in asc.range(valid, valid.ceildiv(8) * 8):
                    vals.set_value(ii, -float("inf"))
                asc.set_flag(asc.HardEvent.S_V, bank)
                asc.wait_flag(asc.HardEvent.S_V, bank)
            asc.wait_flag(asc.HardEvent.MTE2_V, bank)

            for k in asc.range(nt):
                asc.adds(labels[k * 512:].reinterpret_cast(asc.int32), lane.reinterpret_cast(asc.int32), col0 + k * 512,
                         count=512)
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            if nt == 4:
                _sort_runs(vals, labels, pairs, temp, 4)
            else:
                if nt == 3:
                    _sort_runs(vals, labels, pairs, temp, 3)
                else:
                    if nt == 2:
                        _sort_runs(vals, labels, pairs, temp, 2)
                    else:
                        _sort_runs(vals, labels, pairs, temp, 1)
                asc.duplicate(pairs[nt * 1024:], -float("inf"), count=(4 - nt) * 1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)

            if g1 + 2 < n_lv1:
                asc.set_flag(asc.HardEvent.V_MTE2, bank)

            s0 = asc.MrgSortSrcList(asc.float32, pairs, pairs[1024:], pairs[2048:], pairs[3072:])
            asc.mrg_sort(
                temp, s0,
                asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15, repeat_times=1))
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            if n_lv1 == 1:
                asc.adds(pairs, temp, 0.0, count=1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            else:
                asc.adds(lv1[cnt1 * 1024:], temp, 0.0, count=1024)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                cnt1 = cnt1 + 1
                if cnt1 == 4 or g1 + 1 == n_lv1:
                    if cnt1 < 4:
                        asc.duplicate(lv1[cnt1 * 1024:], -float("inf"), count=(4 - cnt1) * 1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                    s1 = asc.MrgSortSrcList(asc.float32, lv1, lv1[1024:], lv1[2048:], lv1[3072:])
                    asc.mrg_sort(
                        temp, s1,
                        asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15,
                                         repeat_times=1))
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    cnt1 = row * 0
                    if n_lv2 == 1:
                        asc.adds(pairs, temp, 0.0, count=1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                    else:
                        asc.adds(lv2[cnt2 * 1024:], temp, 0.0, count=1024)
                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                        cnt2 = cnt2 + 1
                        if cnt2 == 4 or g1 + 1 == n_lv1:
                            if cnt2 < 4:
                                asc.duplicate(lv2[cnt2 * 1024:], -float("inf"), count=(4 - cnt2) * 1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                            s2 = asc.MrgSortSrcList(asc.float32, lv2, lv2[1024:], lv2[2048:], lv2[3072:])
                            asc.mrg_sort(
                                temp, s2,
                                asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False, valid_bit=15,
                                                 repeat_times=1))
                            asc.pipe_barrier(asc.PipeID.PIPE_V)
                            cnt2 = row * 0
                            if n_lv3 == 1:
                                asc.adds(pairs, temp, 0.0, count=1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                            else:
                                asc.adds(lv3[cnt3 * 1024:], temp, 0.0, count=1024)
                                asc.pipe_barrier(asc.PipeID.PIPE_V)
                                cnt3 = cnt3 + 1
                                if g1 + 1 == n_lv1:
                                    if cnt3 < 4:
                                        asc.duplicate(lv3[cnt3 * 1024:], -float("inf"), count=(4 - cnt3) * 1024)
                                        asc.pipe_barrier(asc.PipeID.PIPE_V)
                                    s3 = asc.MrgSortSrcList(asc.float32, lv3, lv3[1024:], lv3[2048:], lv3[3072:])
                                    asc.mrg_sort(
                                        pairs, s3,
                                        asc.MrgSort4Info([512, 512, 512, 512], if_exhausted_suspension=False,
                                                         valid_bit=15, repeat_times=1))
                                    asc.pipe_barrier(asc.PipeID.PIPE_V)

        out_ids = labels.reinterpret_cast(asc.int32)
        asc.gather(out_ids, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(vals_both, out_ids, asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(vals_both, vals_both, -1.0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _sort_runs(vals_both, out_ids.reinterpret_cast(asc.uint32), pairs, temp, 1)
        asc.gather(out_ids, pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)

        # Pack each same-page run into one non-negative int32:
        # tok_group (19b, up to 2M context) + g_start (6b) * 2^19 (524288) + (run_len - 1) (6b) * 2^25 (33554432).
        # 8 PV strips x 65 words (count + <=64 runs) = 520; 32 QK tiles x 17 words (count + <=16 runs) = 544.
        for s in asc.range(8):
            pv_base = s * 65
            pv_nr = row * 0
            pv_gs = row * 0
            pv_ts = out_ids.get_value(s * 64)
            pv_rl = row * 0 + 1
            for sub in asc.static_range(4):
                ct = s * 4 + sub
                qk_base = ct * 17
                qk_nr = row * 0
                qk_gs = row * 0
                qk_ts = out_ids.get_value(ct * 16)
                qk_rl = row * 0 + 1
                if sub > 0:
                    same_pv = qk_ts == pv_ts + pv_rl
                    if page_size:
                        same_pv = same_pv and ((qk_ts // pg_groups) == (pv_ts // pg_groups))
                    if same_pv:
                        pv_rl = pv_rl + 1
                    else:
                        pv_ub.set_value(pv_base + 1 + pv_nr, pv_ts + pv_gs * 524288 + (pv_rl - 1) * 33554432)
                        pv_nr = pv_nr + 1
                        pv_gs = row * 0 + sub * 16
                        pv_ts = qk_ts
                        pv_rl = row * 0 + 1
                for g in asc.range(1, 16):
                    tg = out_ids.get_value(ct * 16 + g)
                    same_qk = tg == qk_ts + qk_rl
                    if page_size:
                        same_qk = same_qk and ((tg // pg_groups) == (qk_ts // pg_groups))
                    if same_qk:
                        qk_rl = qk_rl + 1
                    else:
                        qk_ub.set_value(qk_base + 1 + qk_nr, qk_ts + qk_gs * 524288 + (qk_rl - 1) * 33554432)
                        qk_nr = qk_nr + 1
                        qk_gs = g
                        qk_ts = tg
                        qk_rl = row * 0 + 1
                    same_pv2 = tg == pv_ts + pv_rl
                    if page_size:
                        same_pv2 = same_pv2 and ((tg // pg_groups) == (pv_ts // pg_groups))
                    if same_pv2:
                        pv_rl = pv_rl + 1
                    else:
                        pv_ub.set_value(pv_base + 1 + pv_nr, pv_ts + pv_gs * 524288 + (pv_rl - 1) * 33554432)
                        pv_nr = pv_nr + 1
                        pv_gs = row * 0 + sub * 16 + g
                        pv_ts = tg
                        pv_rl = row * 0 + 1
                qk_ub.set_value(qk_base + 1 + qk_nr, qk_ts + qk_gs * 524288 + (qk_rl - 1) * 33554432)
                qk_ub.set_value(qk_base, qk_nr + 1)
            pv_ub.set_value(pv_base + 1 + pv_nr, pv_ts + pv_gs * 524288 + (pv_rl - 1) * 33554432)
            pv_ub.set_value(pv_base, pv_nr + 1)

        qkr.set_global_buffer(qk_runs + row * 544)
        pvr.set_global_buffer(pv_runs + row * 520)
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy(qkr, qk_ub, count=544)
        asc.data_copy(pvr, pv_ub, count=520)
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        asc.set_flag(asc.HardEvent.MTE3_S, 0)
        asc.wait_flag(asc.HardEvent.MTE3_S, 0)
        asc.set_flag(asc.HardEvent.V_MTE2, 3)
        asc.wait_flag(asc.HardEvent.V_MTE2, 3)


def merge_groups_with_runs(scores, offsets, query_start, tiles, page_size):
    """Select Top-512 groups and directly emit packed same-page runs for QK and compact PV."""
    batch, queries, keys = scores.shape
    rows = batch * queries
    # 524288 = 2^19 (19-bit tok_group capacity); 544 = 32*17 QK runs; 520 = 8*65 PV runs; 56 AIV cores on 950PR.
    if not (2 <= tiles <= 256 and rows >= 16 and (query_start + queries) // 4 <= 524288):
        return None, None
    if not scores.is_contiguous():
        scores = scores.contiguous()
    qk_runs = scores.new_empty((rows, 544), dtype=torch.int32)
    pv_runs = scores.new_empty((rows, 520), dtype=torch.int32)
    launch(_merge_groups_with_runs, min(56, rows), (scores, offsets, qk_runs, pv_runs), (page_size, ),
           dimensions=(rows, queries, keys, query_start, tiles))
    return qk_runs, pv_runs


def merge_groups(scores, offsets, query_start, tiles):
    batch, queries, keys = scores.shape
    rows = batch * queries
    # 514 = 512 selected group IDs + 2-word trailer; 65535 = hardware max grid blocks per kernel launch.
    if 2 <= tiles <= 256 and rows >= 16:
        if not scores.is_contiguous():
            scores = scores.contiguous()
        output = scores.new_empty((batch, queries, 514), dtype=torch.int32)
        launch(_merge_groups_ub, min(56, rows), (scores, offsets, output), (),
               dimensions=(rows, queries, keys, query_start, tiles))
        return output
    sorted_tiles = scores.new_empty((rows, tiles, 1024))
    for first in range(0, rows * tiles, 65535):
        launch(_sort_tiles, min(65535, rows * tiles - first), (scores, offsets, sorted_tiles), (),
               dimensions=(queries, keys, query_start, tiles, first))
    while tiles > 1:
        merged = (tiles + 3) // 4
        if merged == 1:
            output = scores.new_empty((batch, queries, 514), dtype=torch.int32)
        else:
            output = scores.new_empty((rows, merged, 1024))
        for first in range(0, rows * merged, 65535):
            launch(_merge_tiles, min(65535, rows * merged - first), (sorted_tiles, offsets, output), (merged == 1, ),
                   dimensions=(queries, tiles, query_start, first))
        tiles, sorted_tiles = merged, output
    return sorted_tiles
