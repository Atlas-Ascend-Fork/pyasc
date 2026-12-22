# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 5:1 grouped-query attention over caller-validated BSND page layouts."""

import asc
from asc.runtime.config import KernelType

from qwen3_14b.kernels.attention.paged_attention import HF_DECODE_BUCKET, _hf_probability_rows, _qk_intervals
from qwen3_14b.kernels.launch import launch


@asc.jit
def _paged_pv(cache, pages, stage, partial, job, head, owner, stride, width, length, capacity,
              head_major: asc.ConstExpr[bool]):
    first = 0
    stop = (length + 127) // 128
    # Alternate 5x128 query/probability tiles and 128x128 KV tiles.
    # The A1/B1 offsets share the same byte-addressed L1.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 4096)
    # Only signal slot reuse when a later page will consume the event.
    for page in asc.range(first, stop):
        slot = (page - first) % 2
        physical = pages.get_value(owner * stride + page).cast(asc.int32).max(0).min(capacity - 1)
        off = (page - first) * 128
        if page >= first + 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.data_copy(a1[slot * 2048:], stage[off:], asc.Nd2NzParams(1, 5, 128, 0, width, 16, 1, 0))
        addr = (physical * 8 + head) * 16384 if head_major else (physical * 1024 + head) * 128
        valid = (length - page * 128).min(128)
        asc.data_copy(b1[slot * 16384:], cache[addr:],
                      asc.Nd2NzParams(1, valid, 128, 0, 128 if head_major else 1024, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if page >= first + 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, slot)
        asc.load_data(a2[slot * 2048:], a1[slot * 2048:], asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
        for tile in asc.static_range(8):
            asc.load_data(
                b2[slot * 16384 + tile * 2048:],
                b1[slot * 16384 + tile * 256:],
                asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0),
            )
        if page + 2 < stop:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        asc.mmad(
            co,
            a2[slot * 2048:],
            b2[slot * 16384:],
            asc.MmadParams(m=5, n=128, k=valid, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(page == first)),
        )
        if page + 2 < stop:
            asc.set_flag(asc.HardEvent.M_MTE1, slot)
    if first < stop:
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(
            partial[job * 640:],
            co,
            asc.FixpipeParamsV220(n_size=128, m_size=5, src_stride=16, dst_stride=128,
                                  quant_pre=asc.QuantModes.F322BF16),
            asc.FixpipeConfig.cfg_row_major(),
        )
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _paged_qk(query, keys, pages, ranges, score, job, owner, stride, width, length, capacity,
              head_major: asc.ConstExpr[bool]):
    # Two query layouts share the same physical page. The HF interval is 16-column aligned.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 4096)
    qoff = job * 640
    left = ranges.get_value(2 * length).cast(asc.int32)
    right = ranges.get_value(2 * length + 1).cast(asc.int32)
    asc.data_copy(a1, query[qoff:], asc.Nd2NzParams(1, 5, 128, 0, 128, 16, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.load_data(a2, a1, asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
    if right > left:
        asc.load_data(a2[2048:], a1[1024:], asc.LoadData2DParams(0, 4, 1, 0, 0, False, 0))
        asc.load_data(a2[3072:], a1, asc.LoadData2DParams(0, 4, 1, 0, 0, False, 0))
    count = (length + 127) // 128
    for page in asc.range(count):
        slot = page % 2
        base = slot * 16384
        if page >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        start = page * 128
        valid = (length - start).min(128)
        physical = pages.get_value(owner * stride + page).cast(asc.int32).max(0).min(capacity - 1)
        addr = (physical * 8 + job % 8) * 16384 if head_major else (physical * 1024 + job % 8) * 128
        asc.data_copy(b1[base:], keys[addr:], asc.Nd2NzParams(1, valid, 128, 0, 128 if head_major else 1024, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
        lo = (left - start).max(0).min(valid)
        hi = (right - start).max(0).min(valid)
        for swap in asc.static_range(2):
            if (swap == 0 and ((hi == lo or lo > 0) or hi < valid)) or (swap == 1 and hi > lo):
                if page >= 2 or (swap == 1 and (lo > 0 or hi < valid)):
                    asc.wait_flag(asc.HardEvent.FIX_MTE1, slot)
                if swap == 0:
                    asc.load_data(b2[base:], b1[base:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                else:
                    asc.load_data(b2[base:], b1[base + 8192:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
                    asc.load_data(b2[base + 8192:], b1[base:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
                # Both versions of a boundary page share the same K tile.
                if page + 2 < count and (swap == 1 or hi == lo):
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)
                asc.mmad(co[slot * 2048:], a2[swap * 2048:], b2[base:],
                         asc.MmadParams(m=16, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 0)
                asc.wait_flag(asc.HardEvent.M_FIX, 0)
                if swap == 0:
                    asc.fixpipe(
                        score[start:], co[slot * 2048:],
                        asc.FixpipeParamsV220(n_size=valid, m_size=5, src_stride=16, dst_stride=width,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                else:
                    asc.fixpipe(
                        score[start + lo:], co[slot * 2048 + lo * 16:],
                        asc.FixpipeParamsV220(n_size=hi - lo, m_size=5, src_stride=16, dst_stride=width,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
                # A second ordering of this page reuses the same bank immediately.
                # Otherwise the next page can issue LoadData during Fixpipe.
                if page + 2 < count or (swap == 0 and hi > lo):
                    asc.set_flag(asc.HardEvent.FIX_MTE1, slot)


@asc.jit(matmul_cube_only=True, kernel_type=KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def mixed_head_kernel(q: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                      pages: asc.GlobalAddress, positions: asc.GlobalAddress, scores: asc.GlobalAddress,
                      probs: asc.GlobalAddress, out: asc.GlobalAddress, stride: int, offset: int, capacity: int,
                      width: int, jobs: int, ranges: asc.GlobalAddress, narrow: asc.ConstExpr[bool],
                      head_major: asc.ConstExpr[bool] = False):
    query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score, prob, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    table, pos = asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(keys)
    value.set_global_buffer(values)
    score.set_global_buffer(scores)
    prob.set_global_buffer(probs)
    output.set_global_buffer(out)
    table.set_global_buffer(pages)
    pos.set_global_buffer(positions)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, pos)
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    if asc.ascend_is_aic():
        bounds = asc.GlobalTensor()
        bounds.set_global_buffer(ranges)
        for first in asc.range(core, jobs, 2 * cores):
            for slot in asc.static_range(2):
                job = first + slot * cores
                if job < jobs:
                    row = job // 8
                    end = pos.get_value(row).cast(asc.int32).max(0).min(width - 1).min(stride * 128 - 1) + 1
                    _paged_qk(query, key, table, bounds, score[job * 5 * width:], job, row + offset, stride, width, end,
                              capacity, head_major)
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                    asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            for slot in asc.static_range(2):
                job = first + slot * cores
                if job < jobs:
                    asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    row = job // 8
                    end = pos.get_value(row).cast(asc.int32).max(0).min(width - 1).min(stride * 128 - 1) + 1
                    _paged_pv(value, table, prob[job * 5 * width:], output, job, job % 8, row + offset, stride, width,
                              end, capacity, head_major)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    if asc.ascend_is_aiv():
        for first in asc.range(core, jobs, 2 * cores):
            for slot in asc.static_range(2):
                job = first + slot * cores
                if job < jobs:
                    asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    start = pos.get_value(job // 8).cast(asc.int32).max(0).min(width - 1)
                    if asc.get_sub_block_idx() == 0:
                        _hf_probability_rows(scores + job * 5 * width, probs + job * 5 * width, 0, start, 1, width, 3,
                                             narrow=narrow)
                    else:
                        _hf_probability_rows(scores + job * 5 * width, probs + job * 5 * width, 3, start, 1, width, 2,
                                             narrow=narrow)
                    asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def grouped_decode_attention(q, keys, values, table, positions, sequences):
    batch = len(sequences)
    offset = sequences[0][0]
    if (q.shape != (batch, 40, 128) or positions.shape != (batch, ) or any(
        (owner, first, count) != (offset + i, i, 1) for i, (owner, first, count, _) in enumerate(sequences))):
        raise ValueError('Expected one query per consecutive request')
    width = (max(s[3] for s in sequences) // HF_DECODE_BUCKET + 1) * HF_DECODE_BUCKET
    jobs = batch * 8

    scores = q.new_empty((jobs, 5, width))
    probs = q.new_empty((jobs, 5, width))
    out = q.new_empty((batch, 5120))
    args = table.shape[1], offset, keys.shape[0], width
    head_major = keys.stride(1) == 128
    # The same page-table kernel covers continuous and fragmented BSND/BNSD
    # pools. The per-length swap interval is read at replay time on the NPU.
    launch(mixed_head_kernel, min(20, jobs), q.device, q, keys, values, table, positions, scores, probs, out, *args,
           jobs, _qk_intervals(q.device), width // 8 <= 255, head_major)
    return out
