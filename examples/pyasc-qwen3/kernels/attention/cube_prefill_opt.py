# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pipelined dense prefill control and shared dense/NZ mixed kernel."""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .cube_prefill import (
    FLAGS_PER_SLOT,
    KV_TILE,
    PIPE_SLOTS,
    PROB_READY_FLAG_BASE,
    PV_DONE_FLAG_BASE,
    PV_READY_FLAG_BASE,
    QK_READY_FLAG_BASE,
    _aiv_path,
    _bf16_heads,
    _gather_and_attend,
    _geometry,
)
from .raw_prefill_tiles_opt import TILE, drain_slots, prime_slots, product

# Attention scale 1 / sqrt(head_dim) for head_dim=128.
SCALE = 128**-0.5


@asc.jit
def _task(query, key, value, pages, zeros, scores, probs, partial, job, rows, chunks, prefix, table_stride, length,
          packed: asc.ConstExpr[bool], paged: asc.ConstExpr[bool], kv_tile: asc.ConstExpr[int]):
    head = job // chunks
    # 128 Q rows per chunk; 4:1 GQA with 8 KV heads and 32 Q heads per request, head_dim=128.
    start = job % chunks * 128
    live = rows - start
    if live > 128:
        live = job * 0 + 128
    end = prefix + start + live
    tiles = (end + kv_tile - 1) // kv_tile
    kv_head = head // 4 % 8
    if paged:
        table_base = head // 32 * table_stride
    else:
        table_base = head // 4 * (prefix + rows) * 128

    # Q is fetched once per job. Its first B1 publish also orders this DMA.
    # L1 A1 [131072, 163840) B = [128 KiB, 160 KiB), TILE = 16384 BF16 (32 KiB); P/KV occupy [0, 128 KiB).
    q1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 131072, TILE)
    if packed:
        # Nd2NzParams: nd_num=1, n=live, d=128, src_nd_stride=0, src_d=128, dst_nz_c0_stride=128, n_stride=1, 0.
        asc.data_copy(q1, query[(head * rows + start) * 128:], asc.Nd2NzParams(1, live, 128, 0, 128, 128, 1, 0))
    else:
        row = head // 32 * rows + start
        # Token-major Q: src_d_value = 32 Q heads * 128 head_dim = 4096.
        asc.data_copy(q1, query[(row * 32 + head % 32) * 128:], asc.Nd2NzParams(1, live, 128, 0, 4096, 128, 1, 0))

    # Produce QK(i) and consume P(i-1). The extra iteration flushes the
    # last PV. The FIX pipe publishes completed writes, including all reads
    # of P(i-1) before QK(i+1) allows the Vector cores to reuse that slot.
    for inner in asc.range(tiles + 1):
        if inner < tiles:
            slot = inner % PIPE_SLOTS
            cols = end - inner * kv_tile
            if cols > kv_tile:
                cols = inner * 0 + kv_tile
            # 128 tokens/page; score/prob slot stride is 128 * kv_tile. mode_id=2 signals intra-core AIC->AIV.
            product(q1, probs, key, scores[slot * 128 * kv_tile:], pages, zeros, table_base, kv_head,
                    inner * (kv_tile // 128), length, live, cols, False, paged)
            asc.cross_core_set_flag(QK_READY_FLAG_BASE + slot * FLAGS_PER_SLOT, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        if inner > 0:
            prev = inner - 1
            prev_slot = prev % PIPE_SLOTS
            prev_cols = end - prev * kv_tile
            if prev_cols > kv_tile:
                prev_cols = inner * 0 + kv_tile
            if prev >= PIPE_SLOTS:
                asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + prev_slot * FLAGS_PER_SLOT, mode_id=0,
                                         pipe=asc.PipeID.PIPE_S)
            asc.cross_core_wait_flag(PROB_READY_FLAG_BASE + prev_slot * FLAGS_PER_SLOT, mode_id=0,
                                     pipe=asc.PipeID.PIPE_S)
            product(q1, probs[prev_slot * 128 * kv_tile:], value, partial[prev_slot * TILE:], pages, zeros, table_base,
                    kv_head, prev * (kv_tile // 128), length, live, prev_cols, True, paged)
            asc.cross_core_set_flag(PV_READY_FLAG_BASE + prev_slot * FLAGS_PER_SLOT, mode_id=2,
                                    pipe=asc.PipeID.PIPE_FIX)
    # Each active slot has exactly one outstanding partial. The last DONE
    # also implies all MTE1 reads of q1 completed before the next job.
    for s in asc.static_range(PIPE_SLOTS):
        if tiles > s:
            asc.cross_core_wait_flag(PV_DONE_FLAG_BASE + s * FLAGS_PER_SLOT, mode_id=0, pipe=asc.PipeID.PIPE_S)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2)
def prefill_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress,
                   pad: asc.GlobalAddress, mask: asc.GlobalAddress, out: asc.GlobalAddress,
                   score_addr: asc.GlobalAddress, prob_addr: asc.GlobalAddress, partial_addr: asc.GlobalAddress,
                   bounds: asc.GlobalAddress, rows: int, chunks: int, prefix: int, table_stride: int, length: int,
                   packed: asc.ConstExpr[bool], paged: asc.ConstExpr[bool], kv_tile: asc.ConstExpr[int]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    plan = asc.GlobalTensor()
    plan.set_global_buffer(bounds)
    begin = plan.get_value(core)
    stop = plan.get_value(core + 1)
    if asc.ascend_is_aiv():
        pipe = asc.TPipe()
        if begin < stop:
            # Args: head_dim=128, scale=SCALE, block_rows=128, ..., ragged=False, kv_tile, nz_rows=0, q_heads=32.
            _aiv_path(pipe, mask, out, score_addr, prob_addr, partial_addr, core, begin, stop, rows, 128, SCALE, 128,
                      chunks, prefix, plan, False, kv_tile, 0, 32)
    if asc.ascend_is_aic():
        query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        pages, zeros = asc.GlobalTensor(), asc.GlobalTensor()
        scores, probs, partial = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        query.set_global_buffer(q)
        key.set_global_buffer(k)
        value.set_global_buffer(v)
        pages.set_global_buffer(table)
        zeros.set_global_buffer(pad)
        scores.set_global_buffer(score_addr + core * PIPE_SLOTS * 128 * kv_tile)
        probs.set_global_buffer(prob_addr + core * PIPE_SLOTS * 128 * kv_tile)
        partial.set_global_buffer(partial_addr + core * PIPE_SLOTS * TILE)
        prime_slots()
        for job in asc.range(begin, stop):
            _task(query, key, value, pages, zeros, scores, probs, partial, job, rows, chunks, prefix, table_stride,
                  length, packed, paged, kv_tile)
        drain_slots()


def _launch(q, key, value, blocks, batch, rows, n, prefix, leading, output, packed, kv_tile):
    if kv_tile not in (512, 1024):
        raise ValueError("Expected 512 or 1024 KV columns")
    if output is not None and (output.dtype != torch.bfloat16 or output.device != q.device
                               or not output.is_contiguous() or output.numel() != batch * n * 4096):
        raise ValueError("Expected a contiguous BF16 output with 4096 elements per token")
    cores, chunks, bounds, mask = _geometry(rows, prefix, q.device, batch, kv_tile)
    paged = blocks is not None
    stride = blocks.stride(0) if paged and blocks.ndim == 2 else 0
    length = prefix + leading + n
    # At most 63 missing KV rows. Aligned paths never dereference pad.
    pad = q.new_zeros(64 * 128) if paged and length % 64 else q
    # Per-call scratch stays stream/graph local. No allocation scales with prefix.
    # Per-core GM scratch: scores/probs = PIPE_SLOTS * 128 * kv_tile, partial = PIPE_SLOTS * 16384 FP32.
    scores = q.new_empty(cores * PIPE_SLOTS * 128 * kv_tile, dtype=torch.float32)
    probs = q.new_empty(scores.shape)
    partial = q.new_empty(cores * PIPE_SLOTS * TILE, dtype=torch.float32)
    result = q.new_empty((batch * n, 32, 128)) if output is None else output.view(batch * n, 32, 128)
    out = result if rows == n else q.new_empty((batch, rows, 32, 128))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    prefill_kernel[cores, stream](
        q,
        key,
        value,
        blocks if paged else bounds,
        pad,
        mask,
        out,
        scores,
        probs,
        partial,
        bounds,
        rows,
        chunks,
        prefix,
        stride,
        length,
        packed,
        paged,
        kv_tile,
    )
    if rows != n:
        result.view(batch, n, 32, 128).copy_(out[:, leading:leading + n])
    return result


def attend_packed_heads(qh, kh, vh, n, prefix=0, leading=0, output=None, *, kv_tile=KV_TILE):
    """Drop-in dense A/B path with the same head-major inputs as cube_prefill."""
    qh, kh, vh = _bf16_heads(qh), _bf16_heads(kh), _bf16_heads(vh)
    batch, rows = qh.size(0) // 32, qh.size(1)
    if (not batch or n <= 0 or prefix < 0 or prefix % 64 or leading < 0 or rows % 64 or n + leading > rows
            or qh.shape != (batch * 32, rows, 128) or kh.shape != (batch * 8, prefix + rows, 128)
            or vh.shape != kh.shape or any(t.device != qh.device or not t.is_contiguous() for t in (qh, kh, vh))):
        raise ValueError("Expected contiguous, 64-aligned head-major Q and KV on one device")
    return _launch(qh, kh, vh, None, batch, rows, n, prefix, leading, output, True, kv_tile)


def cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False):
    """Gather as in the baseline, changing only the attention kernel."""
    return _gather_and_attend(q, key, value, blocks, prefix, output, packed_query, attend_packed_heads)
