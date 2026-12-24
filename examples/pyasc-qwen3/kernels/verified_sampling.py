# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Commit verified greedy draft IDs and the first target correction per request."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def commit_rows(selected: asc.GlobalAddress, candidates: asc.GlobalAddress, cumulative: asc.GlobalAddress,
                targets: asc.GlobalAddress, bonuses: asc.GlobalAddress, output: asc.GlobalAddress,
                stride: asc.ConstExpr[int], id_stride: asc.ConstExpr[int] = 1):
    row = asc.get_block_idx()
    _commit_row(selected, candidates, cumulative, targets, bonuses, output, row, stride, stride, id_stride)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _commit_packed(selected: asc.GlobalAddress, packed: asc.GlobalAddress, header: asc.GlobalAddress,
                   output: asc.GlobalAddress, id_stride: asc.ConstExpr[int] = 1):
    row = asc.get_block_idx()
    meta = asc.GlobalTensor()
    meta.set_global_buffer(header)
    # 4-int32 verify header: [0] num_descriptors, [1] actual_tokens, [2] commit_stride, [3] num_requests.
    requests = meta.get_value(3).cast(asc.int32)
    if row < requests:
        actual = meta.get_value(1).cast(asc.int32)
        stride = meta.get_value(2).cast(asc.int32)
        # FastSyncInputPrep layout: three request arrays, all sampled logits,
        # then actual - requests target indices and as many draft token IDs.
        # packed: [0..R) cu_draft, [R..2R) cu_sampled, [2R..3R) bonus, [3R..3R+actual) logits_idx, then targets/drafts.
        # capacity = 64 int32 (max 63 drafts + 1 bonus = 256 B).
        targets = 3 * requests + actual
        candidates = targets + actual - requests
        _commit_row(selected, packed + candidates, packed, packed + targets, packed + 2 * requests, output, row, stride,
                    64, id_stride)


@asc.jit
def _commit_row(selected, candidates, cumulative, targets, bonuses, output, row, stride, capacity: asc.ConstExpr[int],
                id_stride: asc.ConstExpr[int] = 1):
    ids, draft, stops, target, bonus, result = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    ids.set_global_buffer(selected)
    draft.set_global_buffer(candidates)
    stops.set_global_buffer(cumulative)
    target.set_global_buffer(targets)
    bonus.set_global_buffer(bonuses)
    result.set_global_buffer(output + row * stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (capacity * 4 B): i32 tokens[0..capacity); fill with -1 sentinel for uncommitted slots.
    # Sync V -> S and S -> MTE3 on HardEvent ID 0.
    pipe.init_buffer(buf, capacity * 4)
    tokens = buf.get(asc.int32)
    asc.duplicate(tokens, -1, count=capacity)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    begin = row * 0
    if row > 0:
        begin = stops.get_value(row - 1)
    end = stops.get_value(row)
    matching = row * 0 + 1
    for i in asc.range(begin, end):
        if matching != 0:
            token = ids.get_value(target.get_value(i) * id_stride)
            tokens.set_value(i - begin, token)
            if token != draft.get_value(i):
                matching = row * 0
    if matching != 0:
        tokens.set_value(end - begin, ids.get_value(bonus.get_value(row) * id_stride))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(result, tokens, count=stride)


def commit_greedy(selected, metadata, *, trim=True):
    rows = len(metadata.num_draft_tokens)
    width = metadata.max_spec_len + 1
    # Round row stride up to 8 int32 (32 B DMA block) for aligned MTE3 store.
    stride = (width + 7) // 8 * 8
    output = selected.new_empty((rows, stride), dtype=torch.int32)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    commit_rows[rows, stream](selected, metadata.draft_token_ids, metadata.cu_num_draft_tokens,
                              metadata.target_logits_indices, metadata.bonus_logits_indices, output, stride,
                              selected.stride(0))
    if not trim or width == stride:
        return output
    return output[:, :width].contiguous()


def commit_greedy_active(selected, packed, header):
    """Capture one dynamic commit for synchronous greedy windows of up to 63 drafts."""
    bucket = len(selected)
    # Max bucket = 512; packed uses 3R + actual + 2*(actual - R) <= 4*bucket int32; header has 4 int32.
    # selected stride(0) is 1 (compact) or 16 (64 B cache-line-strided from greedy(..., compact=False)).
    # Reserve 64 int32/row (63 drafts + 1 bonus).
    if (not 0 < bucket <= 512 or packed.numel() < 4 * bucket or header.numel() < 4 or selected.ndim != 1
            or selected.dtype != torch.int32 or selected.stride(0) not in (1, 16)
            or any(t.dtype != torch.int32 or t.device != selected.device or not t.is_contiguous()
                   for t in (packed, header))):
        raise ValueError("Expected compact or cache-line-strided int32 IDs and contiguous metadata")
    out = selected.new_empty(bucket * 64)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    _commit_packed[bucket, stream](selected, packed, header, out, selected.stride(0))
    return out


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _commit_pairs(selected: asc.GlobalAddress, tokens: asc.GlobalAddress, ends: asc.GlobalAddress,
                  header: asc.GlobalAddress, output: asc.GlobalAddress, id_stride: asc.ConstExpr[int] = 1):
    # Four requests share a single aligned DMA. Never race scalar stores
    # from distinct cores on the same GM cache line.
    # 4 requests/block x 2 int32 [accepted_count, next_token] = 8 int32 = 32 B (1 DMA block).
    first = asc.get_block_idx() * 4
    meta, ids, inputs, stops, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                     asc.GlobalTensor())
    meta.set_global_buffer(header)
    ids.set_global_buffer(selected)
    inputs.set_global_buffer(tokens)
    stops.set_global_buffer(ends)
    dst.set_global_buffer(output + first * 2)
    # P2/P3 uses pitches 1..64. Compact mode stores 64 + requests
    # in that word and sets the conventional request count to zero.
    pitch = meta.get_value(2).cast(asc.int32)
    if pitch > 64 + first:
        count = pitch - 64 - first
        if count > 4:
            count = first - first + 4
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (32 B): i32 pairs[0..8) (4 x [accepted_count, next_token]); sync S -> MTE3 on HardEvent ID 0.
        pipe.init_buffer(buf, 32)
        pairs = buf.get(asc.int32)
        for i in asc.range(count):
            row = first + i
            begin = row * 0
            if row > 0:
                begin = stops.get_value(row - 1)
            end = stops.get_value(row)
            winner = begin + 0
            for j in asc.range(begin, end - 1):
                if winner == j:
                    if ids.get_value(j * id_stride) == inputs.get_value(j + 1).cast(asc.int32):
                        winner = j + 1
            pairs.set_value(2 * i, winner - begin)
            pairs.set_value(2 * i + 1, ids.get_value(winner * id_stride))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy(dst, pairs, count=8)


def commit_greedy_pairs(selected, tokens, ends, header, output):
    """Emit accepted draft count and the first correction (or bonus) for dense rows."""
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # 8 int32 = 4 (accepted_count, next_token) pairs per 32 B DMA block.
    _commit_pairs[output.numel() // 8, stream](selected, tokens, ends, header, output, selected.stride(0))
