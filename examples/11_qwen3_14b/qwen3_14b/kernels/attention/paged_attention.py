# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Five-query-per-KV-head BF16 attention over previously written 128-token BSND pages."""
import math
from functools import lru_cache

import asc
import asc.lib.runtime as rt
import asc.runtime.config as config
import torch
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType

from qwen3_14b.config import HF_MAX_CONTEXT, KV_PAGE_STRIDES
from qwen3_14b.kernels.gemm.cube import product, query_key
from qwen3_14b.kernels.launch import launch

HF_DECODE_BUCKET = 256
PAGE_SIZE = 128
_HEAD_DIM = 128
_KV_HEADS = 8
_SCALE = 1.0 / math.sqrt(128)

# Native singleton BMM uses two 64-channel K fragments. These inclusive history
# ranges cover every changed output stripe measured for the supported 4224 positions.
_QK_SWAP = (
    (2817, 2832, 720, 1440),
    (3265, 3296, 832, 1664),
    (3393, 3408, 864, 1728),
    (3457, 3488, 880, 1760),
    (4081, 4096, 1024, 3072),
    (4097, 4144, 1040, 2080),
    (4145, 4160, 1040, 3120),
    (4161, 4176, 1056, 2112),
)


@lru_cache(maxsize=8)
def _qk_intervals(device):
    rows = [(0, 0)] * (HF_MAX_CONTEXT + 1)
    for lo, hi, begin, end in _QK_SWAP:
        rows[lo:hi + 1] = [(begin, end)] * (hi - lo + 1)
    return torch.tensor(rows, dtype=torch.int32, device=device)


@asc.jit
def _load_paged_tile(k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
                     keys: asc.GlobalAddress, values: asc.GlobalAddress, task: int, core: int, tile_index: int,
                     history_end: int, table_stride: int, physical_pages: int, tile_rows: int = 512,
                     parallel_pages: asc.ConstExpr[bool] = False, query_parts: asc.ConstExpr[int] = 1,
                     query_part: int = 0, reorder: asc.ConstExpr[bool] = False, origin: int = 0, direction: int = 1,
                     swap_scores: asc.ConstExpr[bool] = False, swap_begin: int = 0, swap_end: int = 0,
                     head_major: asc.ConstExpr[bool] = False):
    kgm, vgm = asc.GlobalTensor(), asc.GlobalTensor()
    table, key_tile, value_tile = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    kgm.set_global_buffer(k_cache)
    vgm.set_global_buffer(v_cache)
    table.set_global_buffer(block_table)
    key_tile.set_global_buffer(keys)
    value_tile.set_global_buffer(values)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table)
    batch, head = task // _KV_HEADS, task % _KV_HEADS
    # One strided DMA gathers each head from a page into a contiguous Cube
    # operand. Incomplete pages need zero padding because unused KV may contain NaNs.
    kl = asc.LocalTensor(k_cache.dtype, asc.TPosition.VECCALC, 0, 128 * _HEAD_DIM)
    vl = asc.LocalTensor(v_cache.dtype, asc.TPosition.VECCALC, 128 * _HEAD_DIM * 2, 128 * _HEAD_DIM)
    first_page = query_part * 2 + asc.get_sub_block_idx() if parallel_pages else 0
    page_stride = 2 * query_parts if parallel_pages else 1
    for subpage in asc.range(first_page, tile_rows // 128, page_stride):
        position = tile_index * tile_rows + subpage * 128
        page = position * 0 - 1
        valid_rows = (history_end - position).min(128)
        if valid_rows > 0:
            page = table.get_value(batch * table_stride + position // 128)
        output_offset = (core * tile_rows + subpage * 128) * _HEAD_DIM
        if valid_rows < 128 or (page < 0 or page >= physical_pages):
            asc.duplicate(kl, 0.0, count=128 * _HEAD_DIM)
            asc.duplicate(vl, 0.0, count=128 * _HEAD_DIM)
            asc.set_flag(asc.HardEvent.V_MTE2)
            asc.wait_flag(asc.HardEvent.V_MTE2)
        if (valid_rows > 0 and page >= 0) and page < physical_pages:
            source = (page * 128 * _KV_HEADS + head) * _HEAD_DIM
            if head_major:
                source = (page * _KV_HEADS + head) * 128 * _HEAD_DIM
            params = asc.DataCopyParams(block_count=valid_rows, block_len=_HEAD_DIM * 2 // 32,
                                        src_stride=0 if head_major else (_KV_HEADS - 1) * _HEAD_DIM * 2 // 32,
                                        dst_stride=0)
            asc.set_flag(asc.HardEvent.S_MTE2)
            asc.wait_flag(asc.HardEvent.S_MTE2)
            asc.data_copy(kl, kgm[source:], params)
            asc.data_copy(vl, vgm[source:], params)
            asc.set_flag(asc.HardEvent.MTE2_MTE3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        else:
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
        if swap_scores:
            lower = (swap_begin - position).max(0).min(128)
            upper = (swap_end - position).max(0).min(128)
            if lower < upper:
                if lower > 0:
                    asc.data_copy(key_tile[output_offset:], kl, count=lower * _HEAD_DIM)
                dst = output_offset + lower * _HEAD_DIM
                source = lower * _HEAD_DIM
                halves = asc.DataCopyParams(upper - lower, 4, 4, 4)
                asc.data_copy(key_tile[dst:], kl[source + 64:], halves)
                asc.data_copy(key_tile[dst + 64:], kl[source:], halves)
                if upper < 128:
                    asc.data_copy(key_tile[output_offset + upper * _HEAD_DIM:], kl[upper * _HEAD_DIM:],
                                  count=(128 - upper) * _HEAD_DIM)
            else:
                asc.data_copy(key_tile[output_offset:], kl, count=128 * _HEAD_DIM)
        else:
            asc.data_copy(key_tile[output_offset:], kl, count=128 * _HEAD_DIM)
        value_offset = output_offset
        if reorder:
            groups = tile_rows // 256
            dest = ((subpage // 2 - origin) * direction + groups) % groups
            value_offset = (core * tile_rows + dest * 256 + subpage % 2 * 128) * _HEAD_DIM
        asc.data_copy(value_tile[value_offset:], vl, count=128 * _HEAD_DIM)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                  block_table: torch.Tensor, slot_mapping: torch.Tensor, sequences: list[tuple[int, int, int, int]],
                  token_indices: torch.Tensor | None, cache_layout: str, *,
                  cached_kv=False) -> tuple[int, int, int, int, int]:
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("require q[T,Q,D] and k/v[T,KV,D]")
    tokens, q_heads, head_dim = q.shape
    if k.shape[0] != tokens or k.shape[2] != head_dim:
        raise ValueError("Q/K/V token counts and head dimensions must agree")
    kv_heads = k.shape[1]
    if kv_heads < 1 or q_heads < 1 or q_heads % kv_heads or head_dim < 16 or head_dim % 16:
        raise ValueError("Q heads must be divisible by KV heads and D must be 16 aligned")
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v, k_cache, v_cache)):
        raise TypeError("Q/K/V and caches must be BF16")
    cache_tail = (PAGE_SIZE, kv_heads, head_dim) if cache_layout == 'BSND' else (kv_heads, PAGE_SIZE, head_dim)
    if k_cache.ndim != 4 or k_cache.shape[1:] != cache_tail or v_cache.shape != k_cache.shape:
        raise ValueError(f"cache shape must be [physical pages,{cache_tail}] for {cache_layout}")
    physical_pages = k_cache.shape[0]
    if physical_pages < 1 or block_table.ndim != 2 or min(block_table.shape) < 1:
        raise ValueError("physical pages and block_table dimensions must be positive")
    if block_table.dtype not in (torch.int32, torch.int64) or slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError("block_table and slot_mapping must be int32 or int64")
    if slot_mapping.ndim != 1 or (token_indices is None and slot_mapping.numel() < tokens):
        raise ValueError("slot_mapping must contain every original token index")
    if token_indices is not None and (token_indices.ndim != 1 or token_indices.numel() != tokens
                                      or token_indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("token_indices must be an int32/int64 vector of length T")
    # After a fused cache write, K and V can be columns in the combined QKV
    # projection. Attention reads physical cache storage in that case.
    if (k_cache.device != q.device or v_cache.device != q.device or k_cache.stride() != v_cache.stride()
            or (k_cache.stride() not in KV_PAGE_STRIDES if cache_layout == 'BSND' else not k_cache.is_contiguous())):
        raise ValueError("Expected matching dense KV page layouts on the query device")
    tensors = [q, block_table, slot_mapping]
    if cached_kv:
        if any(x.device != q.device or x.stride()[1:] != (head_dim, 1) or x.stride(0) < kv_heads * head_dim
               for x in (k, v)):
            raise ValueError('Invalid projected K/V row layout')
    else:
        tensors.extend((k, v))
    if token_indices is not None:
        tensors.append(token_indices)
    if any(tensor.device != q.device or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all tensors must be contiguous and on the same device")
    if not isinstance(sequences, list):
        raise TypeError("sequences must be a list of (batch, row_start, count, absolute_start)")
    covered = [False] * tokens
    for segment in sequences:
        if not isinstance(segment, tuple) or len(segment) != 4 or any(not isinstance(value, int) for value in segment):
            raise TypeError("each sequence must be a tuple of four integers")
        batch, row_start, count, absolute_start = segment
        if batch < 0 or batch >= block_table.shape[0] or row_start < 0 or count < 0 or absolute_start < 0:
            raise ValueError("sequence has an invalid batch, row offset, count, or absolute position")
        end = absolute_start + count
        if row_start + count > tokens or end > block_table.shape[1] * PAGE_SIZE:
            raise ValueError("sequence exceeds token rows or block_table capacity")
        for row in range(row_start, row_start + count):
            if covered[row]:
                raise ValueError("sequence segments overlap in packed Q rows")
            covered[row] = True
    if not all(covered):
        raise ValueError("nonempty sequence segments must cover every packed Q row")
    return tokens, q_heads, kv_heads, head_dim, physical_pages


_SHORT_FOLD_LIMIT = 76


@asc.jit
def _hf_probability_rows(scores: asc.GlobalAddress, probs: asc.GlobalAddress, first: int, start: int, queries: int,
                         width: int, group: asc.ConstExpr[int], reorder: asc.ConstExpr[bool] = False, origin: int = 0,
                         direction: int = 1, native_columns: int = 0, check_short: asc.ConstExpr[bool] = True,
                         capacity: asc.ConstExpr[int] = 4352, narrow: asc.ConstExpr[bool] = False):
    sg, pg = asc.GlobalTensor(), asc.GlobalTensor()
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    # Each row retains its own HF max, 64-lane sum and BF16 rounding.
    total = group * width
    storage = group * capacity
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, storage)
    fp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2 * storage, storage)
    exp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 6 * storage, storage)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10 * storage, capacity)
    stat = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10 * storage + 4 * capacity, 8 * group)
    asc.data_copy(raw, sg[first * width:], count=total)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.cast(fp, raw, asc.RoundMode.CAST_NONE, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(fp, fp, _SCALE, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, fp, asc.RoundMode.CAST_RINT, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(fp, raw, asc.RoundMode.CAST_NONE, count=total)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        valid = start + (first + row) % queries + 1
        aligned = (valid + 7) // 8 * 8
        for col in asc.range(valid, aligned):
            fp.set_value(row * width + col, -3e38)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    for row in range(group):
        valid = start + (first + row) % queries + 1
        aligned = (valid + 7) // 8 * 8
        if aligned < width:
            asc.duplicate(fp[row * width + aligned:], -3e38, count=width - aligned)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in range(group):
        asc.reduce_max(stat[row * 8:], fp[row * width:], tmp, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        maximum = stat.get_value(row * 8)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.adds(fp[row * width:], fp[row * width:], -maximum, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(exp, fp, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(fp, 0.0, count=64 * group)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for col in asc.range(0, width, 64):
        if group == 1:
            asc.add(fp, fp, exp[col:], count=64)
        elif narrow:
            params = asc.BinaryRepeatParams(1, 1, 1, 8, 8, width // 8)
            asc.add(fp, fp, exp[col:], 64, group, params)
        else:
            for row in range(group):
                asc.add(fp[row * 64:], fp[row * 64:], exp[row * width + col:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in range(group):
        asc.reduce_sum(stat[row * 8:], fp[row * 64:], tmp, count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        denominator = stat.get_value(row * 8)
        if check_short:
            columns = native_columns
            if columns == 0:
                columns = start + (first + row) % queries + 1
            if columns <= _SHORT_FOLD_LIMIT and columns % 8 != 0:
                # SoftmaxV2 accumulates complete eight-float blocks by lane, then appends the tail.
                complete = columns // 8 * 8
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
                asc.duplicate(tmp, 0.0, count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for block_start in asc.range(0, complete, 8):
                    asc.add(tmp, tmp, exp[row * width + block_start:], count=8)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.set_flag(asc.HardEvent.V_S)
                asc.wait_flag(asc.HardEvent.V_S)
                denominator = tmp.get_value(0)
                for lane_id in asc.static_range(1, 8):
                    denominator = denominator + tmp.get_value(lane_id)
                for col in asc.range(complete, columns):
                    denominator = denominator + exp.get_value(row * width + col)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.duplicate(fp[row * width:], denominator, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(exp, exp, fp, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, exp, asc.RoundMode.CAST_RINT, count=total)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    if reorder:
        # Apply the same K permutation to P and V after softmax has rounded to BF16.
        groups = width // 256
        for source in asc.range(groups):
            dest = ((source - origin) * direction + groups) % groups
            for row in range(group):
                asc.data_copy(pg[(first + row) * width + dest * 256:], raw[row * width + source * 256:], count=256)
    else:
        asc.data_copy(pg[first * width:], raw, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _hf_probability(scores: asc.GlobalAddress, probs: asc.GlobalAddress, row: int, valid: int,
                    width: asc.ConstExpr[int]):
    _hf_probability_rows(scores, probs, row, valid - 1, 1, width, 1)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _hf_attention_kernel(
        q: asc.GlobalAddress, k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
        request_positions: asc.GlobalAddress, queries: asc.GlobalAddress, keys: asc.GlobalAddress,
        values: asc.GlobalAddress, scores: asc.GlobalAddress, probs: asc.GlobalAddress, pv_output: asc.GlobalAddress,
        output: asc.GlobalAddress, batch: int, count: int, parts: asc.ConstExpr[int], padded: int, width: int,
        table_stride: int, physical_pages: int, batch_offset: int, single: asc.ConstExpr[bool], tm: asc.ConstExpr[int],
        group: asc.ConstExpr[int], capacity: asc.ConstExpr[int], narrow: asc.ConstExpr[bool],
        device_lengths: asc.ConstExpr[bool], shared_parts: asc.ConstExpr[int], start: int, history_end: int,
        reorder: asc.ConstExpr[bool], origin: int, direction: int, intervals: asc.GlobalAddress,
        swap_scores: asc.ConstExpr[bool], fixed_swap: asc.ConstExpr[bool], fixed_left: int, fixed_right: int,
        native_columns: int, check_short: asc.ConstExpr[bool], head_major: asc.ConstExpr[bool] = False):
    core = asc.get_block_idx() // asc.get_task_ratio()
    kv_core = core // shared_parts
    cores = asc.get_block_num()
    qg, ag, kg, vg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sg, pg, cg, og = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    qg.set_global_buffer(q)
    ag.set_global_buffer(queries)
    kg.set_global_buffer(keys)
    vg.set_global_buffer(values)
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    cg.set_global_buffer(pv_output)
    og.set_global_buffer(output)
    posg = asc.GlobalTensor()
    posg.set_global_buffer(request_positions)
    ranges = asc.GlobalTensor()
    ranges.set_global_buffer(intervals)
    if device_lengths and (asc.ascend_is_aiv() or swap_scores):
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, posg)
    # One strided DMA covers all query positions for a head (at most 32 KiB).
    local = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, 128 * 128)
    gather = asc.DataCopyParams(block_count=count, block_len=8, src_stride=39 * 8, dst_stride=0)
    scatter = asc.DataCopyParams(block_count=count, block_len=8, src_stride=0, dst_stride=39 * 8)
    for wave in asc.range((batch * 8 * parts + cores - 1) // cores):
        task = wave * cores + core
        active = task < batch * 8 * parts
        request_head = task // parts
        first_row = (task % parts) * count
        first_token = (request_head // 8) * count * parts + first_row
        request_start = start + first_row
        request_end = history_end
        if device_lengths and (asc.ascend_is_aiv() or swap_scores):
            if active:
                request_start = posg.get_value(request_head // 8).max(0).min(width - 1).min(table_stride * 128 - 1)
                request_end = request_start + 1
        swap_begin = core * 0
        swap_end = core * 0
        if fixed_swap:
            swap_begin = fixed_left.min(width)
            swap_end = fixed_right.min(width)
        elif swap_scores and active:
            swap_begin = ranges.get_value(request_end * 2)
            swap_end = ranges.get_value(request_end * 2 + 1)
        if asc.ascend_is_aiv():
            if (swap_scores and single) and (active and asc.get_sub_block_idx() == 0):
                if swap_begin < swap_end:
                    src = (first_token * 40 + request_head % 8 * 5) * 128
                    dst = core * padded * 128
                    asc.data_copy(local, qg[src:], count=5 * 128)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    halves = asc.DataCopyParams(5, 4, 4, 4)
                    asc.data_copy(ag[dst:], local[64:], halves)
                    asc.data_copy(ag[dst + 64:], local, halves)
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            if active and not single:
                for head in asc.range(asc.get_sub_block_idx(), 5, 2):
                    src = (first_token * 40 + request_head % 8 * 5 + head) * 128
                    dst = (core * padded + head * count) * 128
                    asc.data_copy(local, qg[src:], gather)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(ag[dst:], local, count=count * 128)
                    if swap_scores:
                        swapped = dst + cores * padded * 128
                        halves = asc.DataCopyParams(count, 4, 4, 4)
                        asc.data_copy(ag[swapped:], local[64:], halves)
                        asc.data_copy(ag[swapped + 64:], local, halves)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            if asc.get_sub_block_idx() == 0 and active:
                if not single and padded > 5 * count:
                    tail = (padded - 5 * count) * 128
                    asc.duplicate(local, 0.0, count=tail)
                    asc.set_flag(asc.HardEvent.V_MTE3)
                    asc.wait_flag(asc.HardEvent.V_MTE3)
                    asc.data_copy(ag[(core * padded + 5 * count) * 128:], local, count=tail)
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            if active:
                offset = kv_core * width * 128
                _load_paged_tile(k_cache, v_cache, block_table, keys + offset, values + offset,
                                 request_head + batch_offset * 8, 0, 0, request_end, table_stride, physical_pages,
                                 width, True, shared_parts, core % shared_parts, reorder, origin, direction,
                                 swap_scores, swap_begin, swap_end, head_major)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if active:
                # A reordered stripe uses the second query bank. Keep the full
                # score pitch even when a stripe ends inside a 128-column tile.
                for section in asc.static_range(3 if swap_scores else 1):
                    left, right = core * 0, core * 0 + width
                    if swap_scores:
                        if section == 0:
                            right = swap_begin
                        elif section == 1:
                            left, right = swap_begin, swap_end
                        else:
                            left = swap_end
                    if right > left:
                        ks = (kv_core * width + left) * 128
                        dst = core * padded * width + left
                        if single and section != 1:
                            src = (first_token * 40 + request_head % 8 * 5) * 128
                            query_key(qg[src:], kg[ks:], sg[dst:], 5, right - left, width, 16)
                        else:
                            bank = core + cores if section == 1 and not single else core
                            query_key(ag[bank * padded * 128:], kg[ks:], sg[dst:], 5 if single else padded,
                                      right - left, width, tm)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if active:
                if single:
                    # The five-row PV product consumes exactly these probabilities.
                    if asc.get_sub_block_idx() == 0:
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width, 0,
                                             request_start, 1, width, 3, reorder, origin, direction, native_columns,
                                             check_short, capacity, narrow)
                    else:
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width, 3,
                                             request_start, 1, width, 2, reorder, origin, direction, native_columns,
                                             check_short, capacity, narrow)
                else:
                    for row_group in asc.range(asc.get_sub_block_idx(), 5 * count // group, 2):
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width,
                                             row_group * group, request_start, count, width, group, reorder, origin,
                                             direction, native_columns, check_short, capacity, narrow)
                    for row_pad in asc.range(5 * count + asc.get_sub_block_idx(), padded, 2):
                        zero = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, capacity)
                        asc.duplicate(zero, 0.0, count=width)
                        asc.set_flag(asc.HardEvent.V_MTE3)
                        asc.wait_flag(asc.HardEvent.V_MTE3)
                        asc.data_copy(pg[(core * padded + row_pad) * width:], zero, count=width)
                        asc.set_flag(asc.HardEvent.MTE3_V)
                        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if active:
                ps = core * padded * width
                vs = kv_core * width * 128
                if single:
                    dest = (first_token * 40 + request_head % 8 * 5) * 128
                    product(pg[ps:], vg[vs:], og[dest:], 5, 128, width, width, 128, 128, False, 16)
                else:
                    product(pg[ps:], vg[vs:], cg[core * padded * 128:], padded, 128, width, width, 128, 128, False, tm)
        if not single:
            asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if active and not single:
                for head_out in asc.range(asc.get_sub_block_idx(), 5, 2):
                    src = (core * padded + head_out * count) * 128
                    dest = (first_token * 40 + request_head % 8 * 5 + head_out) * 128
                    asc.data_copy(local, cg[src:], count=count * 128)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(og[dest:], local, scatter)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.sync_all(is_aiv_only=False)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def query_partition_count(rows):
    return 2 if rows in (128, 256) else 1


def attention_core_groups(batch, parts):
    available = max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
    cores = min(batch * 8 * parts, available)
    # A single wave places all query parts of a KV head on adjacent cores.
    return cores, parts if cores == batch * 8 * parts else 1


def _attend_tile(q, k, v, k_cache, v_cache, block_table, slot_mapping, sequences, indices, *, positions=None, out=None,
                 traversal=None, singleton=True, verified_span=False, fixed_bounds=(0, 0), native_columns=0):
    tokens, qheads, kvheads, dim, physical_pages = _check_inputs(q, k, v, k_cache, v_cache, block_table, slot_mapping,
                                                                 sequences, indices, 'BSND', cached_kv=True)
    batch = len(sequences)
    count = sequences[0][2]
    start = sequences[0][3]
    offset = sequences[0][0]
    if ((qheads, kvheads, dim) != (40, 8, 128) or not (1 <= batch <= 16 or batch == 32)
            or not (1 <= count <= 128 or count == 256) or tokens != batch * count or (batch > 1 and count != 1) or any(
                (b, first, c) != (offset + i, i * count, count) for i, (b, first, c, _) in enumerate(sequences))):
        raise ValueError('HF paged attention requires B1 prefill or 1–16 or 32 single-token decode rows')
    starts = [s for _, _, _, s in sequences]
    ragged = any(s != start for s in starts)
    end = max(starts) + count
    if not 0 < end <= HF_MAX_CONTEXT:
        raise ValueError(f'HF paged context must fit {HF_MAX_CONTEXT}')
    alignment = 128 if count > 1 and traversal is None and not verified_span else HF_DECODE_BUCKET
    width = (end + alignment - 1) // alignment * alignment
    origin, direction = 0, 1
    if traversal is not None:
        origin, direction = traversal
        # Masked groups past the actual context contribute zero to the full product.
        if origin >= width // 256:
            origin = width // 256 - 1 if direction < 0 else 0
    parts = query_partition_count(count)
    rows = count // parts
    padded = (5 * rows + 15) // 16 * 16
    cores, shared_parts = attention_core_groups(batch, parts)

    def alloc(name, shape):
        return torch.empty(shape, dtype=torch.bfloat16, device=q.device)

    fixed_left, fixed_right = fixed_bounds
    fixed_swap = fixed_left < min(fixed_right, end)
    query = alloc('query', (cores * (2 if (verified_span or fixed_swap) and count > 1 else 1), padded, 128))
    keys = alloc('keys', (cores // shared_parts, width, 128))
    values = alloc('values', (cores // shared_parts, width, 128))
    scores = alloc('scores', (cores, padded, width))
    probs = alloc('probs', (cores, padded, width))
    pv = alloc('pv', (cores, padded, 128))
    if out is None:
        out = alloc('output', (tokens, 5120))
    elif out.shape != (tokens, 5120) or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError('HF attention output must have contiguous [tokens,5120] query storage')
    indices_arg = slot_mapping if indices is None else indices
    request_positions = indices_arg
    device_lengths = ragged or (count == 1 and positions is not None)
    if device_lengths:
        request_positions = (torch.tensor(starts, dtype=torch.int32, device=q.device)
                             if positions is None else positions)
        if (request_positions.shape != (batch, ) or request_positions.dtype != torch.int32
                or request_positions.device != q.device or not request_positions.is_contiguous()):
            raise ValueError('Decode positions must be contiguous int32[B] on the query device')
    # A replay can replace a shorter row with any other length in the same maximum-width graph.
    min_history = 1 if batch > 1 else width - HF_DECODE_BUCKET + 1
    swap_scores = singleton and count == 1 and any(lo <= width and hi >= min_history for lo, hi, _, _ in _QK_SWAP)
    if verified_span and count > 1:
        swap_scores = any(lo <= start + 1 <= end <= hi for lo, hi, _, _ in _QK_SWAP)
    swap_scores = swap_scores or fixed_swap
    intervals = _qk_intervals(q.device)
    # Reserve UB by allocation class. All loop bounds, pitches and masks use the live dimensions.
    group = 1
    if parts == 2:
        group = 16 if width <= 512 else 8 if width <= 2048 else 4 if width <= 4096 else 2
    # The largest UB allocation uses 10 * 4 * 4096 + 4 * 4096 + 4 * 8 * 4 bytes.
    capacity = {16: 512, 8: 2048, 4: 4096}.get(group, 4352)
    narrow = (group > 1 or rows == 1) and width // 8 <= 255
    # Use a common Cube tile for nearby short tails. Nd2Nz and Fixpipe
    # still read and write only the live rows in the original workspace.
    tm = 16 if padded == 16 else 64 if padded <= 64 else 128
    launch(_hf_attention_kernel, cores, q.device, q, k_cache, v_cache, block_table, request_positions, query, keys,
           values, scores, probs, pv, out, batch, rows, parts, padded, width, block_table.shape[1], physical_pages,
           offset, rows == 1, tm, group, capacity, narrow, device_lengths, shared_parts, start, end, traversal
           is not None, origin, direction, intervals, swap_scores, fixed_swap, fixed_left, fixed_right, native_columns,
           native_columns == 0 or native_columns <= _SHORT_FOLD_LIMIT and native_columns % 8 != 0,
           k_cache.stride(1) == 128)
    return out


# Measured long BF16 batched-matmul geometry on 910B3. Each query stripe alternates
# forward and reverse 256-token K groups. The query heads share the same schedule.
_PV_TILING = {
    (1024, 4096): (256, 2048, 4),
    (2048, 2048): (512, 1024, 4),
    (2048, 4096): (512, 2048, 4),
    (2560, 2560): (128, 256, 20),
    (3072, 3072): (768, 1536, 4),
    (3584, 3584): (896, 1792, 4),
    (3840, 3840): (384, 768, 10),
    (4096, 4096): (1024, 2048, 4),
}


@lru_cache(maxsize=256)
def _prefill_qk_geometry(rows, depth):
    from qwen3_14b.kernels.gemm.tiling import PREFILL_QK_BANDS
    if rows == depth and rows % 16:
        for begin, end, axis, low, high in PREFILL_QK_BANDS:
            if begin <= rows <= end:
                return axis, low, high
    return None, 0, 0


def attend(q, k, v, key, value, table, slots, sequences, indices, *, positions=None, out=None, logical_rows=None,
           row_offset=0):
    rows = q.shape[0]
    logical_rows = rows if logical_rows is None else logical_rows
    if isinstance(logical_rows, tuple):
        # Geometry is uniform here; the scheduler still supplies a distinct physical table per owner.
        _, _, count, _, length, base = sequences[0]
        if (len(sequences) > 1 and count % 256 == 0 and base % 256 == 0 and rows == count * len(sequences) and all(
            (owner, row, n, logical, offset) == (i, i * count, count, length, base) and seqs == [(0, 0, count, base)]
                for i, (owner, row, n, seqs, logical, offset) in enumerate(sequences))
                and _prefill_qk_geometry(length, length)[0] is None):
            spec = _PV_TILING.get((length, length))
            if spec is None or spec[0] % 256 == 0:
                from qwen3_14b.kernels.attention.prefill import run
                return run(q, key, value, table, base, length, base, out=out, owners=len(sequences))
        result = q.new_empty((rows, 5120)) if out is None else out
        for group_index, (owner, row, count, request_sequences, length, base) in enumerate(sequences):
            sl = slice(row, row + count)
            padded, _, aligned_base = logical_rows[group_index]
            left = base - aligned_base
            right = padded - left - count
            if left:
                result[row - left:row].zero_()
            if right:
                result[row + count:row + count + right].zero_()
            group_table = table[owner:owner + len(request_sequences)]
            if length == 1 and 16 < count < 32:
                for begin in range(0, count, 16):
                    local = request_sequences[begin:begin + 16]
                    part = slice(row + begin, row + begin + len(local))
                    attend(q[part], k[part], v[part], key, value, group_table[begin:begin + len(local)], slots[part],
                           [(j, j, 1, seq[3]) for j, seq in enumerate(local)], indices[:len(local)],
                           positions=positions[part], out=result[part], logical_rows=1)
            else:
                attend(q[sl], k[sl], v[sl], key, value, group_table, slots[sl], request_sequences, indices[:count],
                       positions=positions[sl], out=result[sl], logical_rows=length, row_offset=base)
            if length == 1 and count < 128:
                result[row + count:row + 128].zero_()
        return result
    start = sequences[0][3]
    if logical_rows == 1 and any(n > 1 or owner != sequences[0][0] + i for i, (owner, _, n, _) in enumerate(sequences)):
        # Consecutive singleton segments can still address the same request across a QK boundary.
        result = q.new_empty((rows, 5120)) if out is None else out
        for owner, first, n, p in sequences:
            sl = slice(first, first + n)
            _attend_tile(q[sl], k[sl], v[sl], key, value, table[owner:owner + 1], slots[sl], [(0, 0, n, p)],
                         indices[:n], out=result[sl], verified_span=True)
        return result
    depth = start - row_offset + logical_rows
    spec = _PV_TILING.get((logical_rows, depth)) if len(sequences) == 1 else None
    axis, left, right = _prefill_qk_geometry(logical_rows, depth)
    if axis == "row":
        cut = next((edge - row_offset for edge in (left, right) if row_offset < edge < row_offset + rows), None)
        # A reduction boundary may leave the next stripe starting inside a panel.
        # Peel only this prefix so complete interior panels can use the resident path.
        prefix = -start % 256
        if cut is None and spec is None and start == row_offset and prefix and rows >= prefix + 256:
            cut = prefix
        if cut is not None:
            if out is None:
                out = q.new_empty((rows, 5120))
            for first, stop in ((0, cut), (cut, rows)):
                sl = slice(first, stop)
                attend(q[sl], k[sl], v[sl], key, value, table, slots[sl], [(0, 0, stop - first, start + first)],
                       None if indices is None else indices[:stop - first],
                       positions=None if positions is None else positions[sl], out=out[sl], logical_rows=logical_rows,
                       row_offset=row_offset + first)
            return out
        bounds = (0, (depth + 127) // 128 * 128) if left <= row_offset < right else (0, 0)
    else:
        bounds = (left, right)
    panel_rows = rows // 256 * 256
    if (len(sequences) == 1 and panel_rows and start == row_offset and start % 256 == 0
            and (spec is None or spec[0] % 256 == 0)):
        from qwen3_14b.kernels.attention.prefill import run
        if panel_rows == rows:
            return run(q, key, value, table[0], start, logical_rows, row_offset, out=out, bounds=bounds)
        if out is None:
            out = q.new_empty((rows, 5120))
        run(q[:panel_rows], key, value, table[0], start, logical_rows, row_offset, out=out[:panel_rows], bounds=bounds)
        tail = slice(panel_rows, rows)
        n = rows - panel_rows
        attend(q[tail], k[tail], v[tail], key, value, table, slots[tail], [(0, 0, n, start + panel_rows)],
               None if indices is None else indices[:n], positions=None if positions is None else positions[tail],
               out=out[tail], logical_rows=logical_rows, row_offset=row_offset + panel_rows)
        return out
    if rows <= PAGE_SIZE and spec is None:
        return _attend_tile(q, k, v, key, value, table, slots, sequences, indices, positions=positions, out=out,
                            singleton=logical_rows == 1, fixed_bounds=bounds,
                            native_columns=0 if logical_rows == 1 else depth)
    if len(sequences) != 1:
        raise ValueError("Multi-row prefill windows must belong to one request")
    if out is None:
        out = q.new_empty((rows, 5120))
    if out.shape != (rows, 5120) or not out.is_contiguous() or out.device != q.device or out.dtype != q.dtype:
        raise ValueError("Expected contiguous BF16 attention output rows on the query device")
    offset = 0
    while offset < rows:
        count = min(PAGE_SIZE, rows - offset)
        traversal = None
        if spec is not None:
            span, shift, stripes = spec
            stripe, within = divmod(row_offset + offset, span)
            count = min(count, span - within)
            if stripe < stripes:
                first = (stripe // 2 * shift // 256 - stripe % 2) % ((depth + 255) // 256)
                if first or stripe % 2:
                    traversal = (first, -1 if stripe % 2 else 1)
        sl = slice(offset, offset + count)
        pos = None if positions is None else positions[sl]
        _attend_tile(q[sl], k[sl], v[sl], key, value, table, slots[sl], [(0, 0, count, start + offset)],
                     None if indices is None else indices[:count], positions=pos, out=out[sl], traversal=traversal,
                     singleton=logical_rows == 1, fixed_bounds=bounds, native_columns=0 if logical_rows == 1 else depth)
        offset += count
    return out
