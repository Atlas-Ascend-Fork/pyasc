# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 5:1 grouped-query attention over verified contiguous BSND pages."""

import asc
import asc.lib.runtime as rt
from asc.runtime.config import KernelType
from qwen3_pyasc.kernels.attention.hf_paged_attention import _hf_probability_rows, _tiling
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.model.scheduling import HF_DECODE_BUCKET
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument


@asc.jit(matmul_cube_only=True)
def _head_product(x: asc.GlobalAddress, kv: asc.GlobalAddress, pages: asc.GlobalAddress, positions: asc.GlobalAddress,
                  out: asc.GlobalAddress, workspace: asc.GlobalAddress, tiling: asc.adv.TCubeTiling, stride: int,
                  offset: int, physical_pages: int, width: asc.ConstExpr[int], pv: asc.ConstExpr[bool]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    table, pos = asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(kv)
    c.set_global_buffer(out)
    table.set_global_buffer(pages)
    pos.set_global_buffer(positions)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, pos)
    job = asc.get_block_idx()
    row = job // 8
    end = pos.get_value(row).cast(asc.int32).max(0).min(width - 1).min(stride * 128 - 1) + 1
    first_page = table.get_value((row + offset) * stride).cast(asc.int32)
    count = (end + 127) // 128
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, x.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, kv.dtype, not pv),
                        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, out.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    if first_page >= 0 and first_page <= physical_pages - count:
        # One BSND token stores eight 128-channel KV heads.
        first = (first_page * 1024 + job % 8) * 128
        if pv:
            mm.set_org_shape(5, 1024, width, width, 128)
            mm.set_tail(5, 128, end)
            mm.set_tensor_a(a[job * 5 * width:], False)
            mm.set_tensor_b(b[first:], False)
            mm.iterate_all(c[job * 640:])
        else:
            mm.set_org_shape(5, width, 128, 1024, width)
            mm.set_tail(5, end, 128)
            mm.set_tensor_a(a[job * 640:], False)
            mm.set_tensor_b(b[first:], True)
            mm.iterate_all(c[job * 5 * width:])
    mm.end()


@asc.jit(kernel_type=KernelType.AIV_ONLY)
def _normalize(scores: asc.GlobalAddress, probs: asc.GlobalAddress, positions: asc.GlobalAddress,
               width: asc.ConstExpr[int]):
    lane = asc.get_block_idx()
    job = lane // 2
    pos = asc.GlobalTensor()
    pos.set_global_buffer(positions)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, pos)
    start = pos.get_value(job // 8).cast(asc.int32).max(0).min(width - 1)
    if lane % 2 == 0:
        _hf_probability_rows(scores + job * 5 * width, probs + job * 5 * width, 0, start, 1, width, 3)
    else:
        _hf_probability_rows(scores + job * 5 * width, probs + job * 5 * width, 3, start, 1, width, 2)


def contiguous_decode_attention(q, keys, values, table, positions, sequences):
    batch = len(sequences)
    offset = sequences[0][0]
    if (q.shape != (batch, 40, 128) or positions.shape != (batch, ) or any(
        (owner, first, count) != (offset + i, i, 1) for i, (owner, first, count, _) in enumerate(sequences))):
        raise ValueError('Expected one query per consecutive request')
    width = (max(s[3] for s in sequences) // HF_DECODE_BUCKET + 1) * HF_DECODE_BUCKET
    jobs = batch * 8

    def scratch(name, shape):
        return decode_empty(('contiguous_decode', name), shape, dtype=q.dtype, device=q.device)

    scores = scratch('scores', (jobs, 5, width))
    probs = scratch('probs', (jobs, 5, width))
    out = scratch('output', (batch, 5120))
    device, soc = rt.current_device(), rt.get_soc_version()
    qk = readonly_launch_argument(_tiling(5, width, 128, True, device, soc))
    pv = readonly_launch_argument(_tiling(5, 128, width, False, device, soc))
    workspace = _workspace(q.device)
    args = table.shape[1], offset, keys.shape[0], width
    launch(_head_product, jobs, q.device, q, keys, table, positions, scores, workspace, qk, *args, False)
    launch(_normalize, jobs * 2, q.device, scores, probs, positions, width)
    launch(_head_product, jobs, q.device, probs, values, table, positions, out, workspace, pv, *args, True)
    return out
