# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify four causal positions against the same paged KV head in one Cube tile."""

import ctypes

import asc
from kernels.vector_reduce import reduce_row
import asc.runtime.config as config
import torch

from .cube_decode import fence
from .split_decode import CUBE_CORES, tile_mm


@asc.jit
def cube(q, k, v, table, ends, scores, probs, output, jobs, stride, width):
    query, key, value, pages = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    lengths, sc, pr, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    core = asc.get_block_idx() // asc.get_task_ratio()
    query.set_global_buffer(q)
    key.set_global_buffer(k)
    value.set_global_buffer(v)
    pages.set_global_buffer(table)
    lengths.set_global_buffer(ends)
    sc.set_global_buffer(scores + core * 16 * width)
    pr.set_global_buffer(probs + core * 16 * width)
    dst.set_global_buffer(output)
    for job in asc.range(core, jobs, CUBE_CORES):
        group = job // 8
        stop = lengths.get_value(group * 4 + 3).cast(asc.int32)
        blocks = (stop + 127) // 128
        tile_mm(query, key, pages, sc, dst, job, job, job % 8, 0, blocks, group, stride, width, stop, False, True, 16)
        asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
        tile_mm(query, value, pages, pr, dst, job, job, job % 8, 0, blocks, group, stride, width, stop, True, True, 16)


@asc.jit
def vector(ends, scores, probs, jobs, width):
    core = asc.get_block_idx() // asc.get_task_ratio()
    sub = asc.get_sub_block_idx()
    lengths, sc, pr = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    lengths.set_global_buffer(ends)
    sc.set_global_buffer(scores + core * 16 * width)
    pr.set_global_buffer(probs + core * 16 * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 98304)
    x = buf.get(asc.float32)
    scalar = x[8192:]
    scratch = x[8224:]
    raw = buf.get(asc.bfloat16)[32768:]
    for job in asc.range(core, jobs, CUBE_CORES):
        group = job // 8
        last = lengths.get_value(group * 4 + 3).cast(asc.int32)
        aligned = (last + 15) // 16 * 16
        asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
        for i in asc.range(0, 8):
            row = sub * 8 + i
            length = lengths.get_value(group * 4 + row // 4).cast(asc.int32)
            asc.data_copy(x, sc[row * width:], count=(length + 7) // 8 * 8)
            fence(asc.HardEvent.MTE2_V)
            reduce_row(scalar, x, scratch, length, True)
            fence(asc.HardEvent.V_S)
            high = scalar.get_value(0) * 0.08838834764831845
            asc.muls(x, x, 0.08838834764831845, count=length)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(x, x, 0.0 - high, count=length)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(x, x, count=length)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            reduce_row(scalar, x, scratch, length, False)
            fence(asc.HardEvent.V_S)
            inv = 1.0 / scalar.get_value(0)
            asc.muls(x, x, inv, count=length)
            asc.duplicate(raw, 0.0, count=aligned)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=length)
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(pr[row * width:], raw, count=aligned)
            fence(asc.HardEvent.MTE3_V)
            fence(asc.HardEvent.V_MTE2)
        asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def grouped_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, pages: asc.GlobalAddress,
                   ends: asc.GlobalAddress, scores: asc.GlobalAddress, probs: asc.GlobalAddress,
                   output: asc.GlobalAddress, jobs: int, stride: int, width: int):
    if asc.ascend_is_aic():
        cube(q, k, v, pages, ends, scores, probs, output, jobs, stride, width)
    if asc.ascend_is_aiv():
        vector(ends, scores, probs, jobs, width)


def grouped_verify(query, key, value, pages, ends, source_rows, restore_rows):
    """Each group contains 1..4 positions of one request, with its last row repeated as padding."""
    groups, columns = pages.shape
    width = columns * 128
    if not 0 < width <= 8192 or ends.shape != (groups, 4) or source_rows.numel() != groups * 4:
        raise ValueError("Expected four verifier rows per group and at most 8192 cached tokens")
    ordered = query.index_select(0, source_rows).view(groups, 4, 8, 4, 128).transpose(1, 2).contiguous()
    output = torch.empty_like(ordered)
    scores = query.new_empty(CUBE_CORES * 16 * width, dtype=torch.float32)
    probs = query.new_empty(CUBE_CORES * 16 * width)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    grouped_kernel[CUBE_CORES, stream](ordered, key, value, pages, ends, scores, probs, output, groups * 8,
                                       pages.stride(0), width)
    flat = output.transpose(1, 2).reshape(groups * 4, 32, 128)
    return flat.index_select(0, restore_rows)
