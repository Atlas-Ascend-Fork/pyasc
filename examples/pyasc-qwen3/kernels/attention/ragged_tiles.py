# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pack ragged Q/K/V tiles once per layer and scatter the valid attention output."""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .cube_prefill import _constants, fused_infer_attention_kernel, read_page_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_ragged(
    query: asc.GlobalAddress,
    key: asc.GlobalAddress,
    value: asc.GlobalAddress,
    table: asc.GlobalAddress,
    tiles: asc.GlobalAddress,
    q_out: asc.GlobalAddress,
    k_out: asc.GlobalAddress,
    v_out: asc.GlobalAddress,
    table_stride: int,
):
    plan, pages, q = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    plan.set_global_buffer(tiles)
    pages.set_global_buffer(table)
    q.set_global_buffer(query)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16384 B): raw [0:8192] BF16 (64 rows x 128 head_dim x 2 B).
    pipe.init_buffer(buf, 64 * 128 * 2)
    raw = buf.get(asc.bfloat16)
    lane = asc.get_block_idx()
    # 32 Q heads per tile across 40 AIV cores (Ascend 910B4). Plan[0] = tile count; each record is 8 int32s:
    # (kind, source, dst, stride, start, count, offset, owner). kind=0: Q (32 heads); kind=1: K (0..7), V (8..15).
    jobs = plan.get_value(0) * 32
    for job in asc.range(lane, jobs, 40):
        idx, head = 1 + job // 32 * 8, job % 32
        kind = plan.get_value(idx)
        if kind == 0 or head < 16:
            source = plan.get_value(idx + 1)
            dst = plan.get_value(idx + 2)
            stride = plan.get_value(idx + 3)
            start = plan.get_value(idx + 4)
            count = plan.get_value(idx + 5)
            offset = plan.get_value(idx + 6)
            owner = plan.get_value(idx + 7)
            if count < 64:
                asc.duplicate(raw.reinterpret_cast(asc.float16), 0.0, count=8192)
                asc.set_flag(asc.HardEvent.V_MTE2, 0)
                asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            if kind == 0:
                if count > 0:
                    # DataCopyParams: count rows x 8 blocks (128 BF16), src_stride = (32 - 1) * 8 = 248 blocks.
                    asc.data_copy(raw[offset * 128:], q[(source * 32 + head) * 128:],
                                  asc.DataCopyParams(count, 8, 248, 0))
            else:
                # 128-token NZ KV page: 8 KV heads/page, 8 * 128 * 16 = 16384 BF16/page-head, 16 BF16/row in C0.
                page = pages.get_value(owner * table_stride + source // 128)
                addr = (page * 8 + head % 8) * 16384 + (source % 128) * 16
                if count > 0:
                    if head < 8:
                        read_page_rows(raw, key, addr, count, True)
                    else:
                        read_page_rows(raw, value, addr, count, True)
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            if kind == 0:
                target_q = asc.GlobalTensor()
                target_q.set_global_buffer(q_out + (dst * 32 + head * stride + start) * 128)
                asc.data_copy(target_q, raw, count=8192)
            elif head < 8:
                target_k = asc.GlobalTensor()
                target_k.set_global_buffer(k_out + (dst * 8 + head * stride + start) * 128)
                asc.data_copy(target_k, raw, count=8192)
            else:
                target_v = asc.GlobalTensor()
                target_v.set_global_buffer(v_out + (dst * 8 + (head - 8) * stride + start) * 128)
                asc.data_copy(target_v, raw, count=8192)
            asc.set_flag(asc.HardEvent.MTE3_V, 0)
            asc.wait_flag(asc.HardEvent.MTE3_V, 0)
            asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def scatter_ragged(src: asc.GlobalAddress, dst: asc.GlobalAddress, indices: asc.GlobalAddress):
    row = asc.get_block_idx()
    index, a, b = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    index.set_global_buffer(indices)
    origin = index.get_value(row)
    # Negative indices (-1) mark reserved/decode rows to skip.
    if origin >= 0:
        # One token across 32 Q heads: 32 * 128 = 4096 BF16 (8192 B).
        a.set_global_buffer(src + origin * 4096)
        b.set_global_buffer(dst + row * 4096)
        pipe = asc.TPipe()
        q = asc.TQue(asc.TPosition.VECIN, 1)
        pipe.init_buffer(q, 1, 8192)
        tile = q.alloc_tensor(asc.bfloat16)
        asc.data_copy(tile, a, count=4096)
        q.enque(tile)
        tile = q.deque(asc.bfloat16)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(b, tile, count=4096)
        q.free_tensor(tile)


def ragged_attention(query, key, value, table, plan, out):
    tiles, tasks, bounds, scatter, qcap, kcap = plan
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Packed BF16 buffers: Q = 32 * 128 = 4096 elems/row, K/V = 8 * 128 = 1024 elems/row; 40 AIV cores.
    q = query.new_empty(qcap * 4096, dtype=torch.bfloat16)
    k = q.new_empty(kcap * 1024)
    v = torch.empty_like(k)
    pack_ragged[40, stream](query, key, value, table, tiles, q, k, v, table.stride(0))
    finish_attention(q, k, v, plan, out)


def finish_attention(q, k, v, plan, out):
    _, tasks, bounds, scatter, qcap, kcap = plan[:6]
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Scratch for 20 AIC cores x 2 slots: 128 Q rows x 512 KV_TILE (score 10 MiB, prob 5 MiB), partial 2.5 MiB.
    score = q.new_empty(20 * 2 * 128 * 512, dtype=torch.float32)
    prob = q.new_empty(score.shape, dtype=torch.bfloat16)
    partial = q.new_empty(20 * 2 * 128 * 128, dtype=torch.float32)
    packed = out.new_empty((qcap, 4096))
    # Trailing args: seq_len=128 (overridden), head_dim=128, scale=128**-0.5, block_rows=128, chunks=1, prefix=0,
    # task_plan=tasks, ragged=True, nz_rows=0, q_heads=32.
    fused_infer_attention_kernel[20, stream](
        q,
        k,
        v,
        _constants(q.device),
        packed,
        score,
        prob,
        partial,
        bounds,
        bounds[1:],
        128,
        128,
        128**-0.5,
        128,
        1,
        0,
        tasks,
        True,
        0,
        32,
    )
    scatter_ragged[len(scatter), stream](packed, out, scatter)


def prepare_and_attend(packed, qw, kw, rope, positions, slots, key, value, table, plan, out):
    from kernels.norm_rope.fused_qknorm_rope_kv import prepare_rows

    tiles, _, _, _, qcap, kcap, destinations = plan
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    q = packed.new_empty(qcap * 4096, dtype=torch.bfloat16)
    k = q.new_empty(kcap * 1024)
    v = torch.empty_like(k)
    # Populate only old KV and the 64-row padding tiles before writing new rows.
    pack_ragged[40, stream](packed, key, value, table, tiles, q, k, v, table.stride(0))
    # Trailing args: rows_per_request=0, dense=False, nz=True, query_only=False, ragged=True, q_heads=32.
    prepare_rows[len(packed), stream](packed, q, key, value, qw, kw, rope, positions, slots, k, v, destinations, 0,
                                      False, True, False, True, 32)
    finish_attention(q, k, v, plan, out)
