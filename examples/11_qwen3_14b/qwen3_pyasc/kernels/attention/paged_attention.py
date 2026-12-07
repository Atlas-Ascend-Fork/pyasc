# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged BSND Qwen3 GQA attention with PyAsc device computation.

The public cache is [physical page, 128 tokens, KV head, head dimension].
Segments identify one request's packed query rows and absolute positions.
Each segment gathers its block-table history, then processes one 128-token
page at a time with FP32 online maximum, denominator, and output states.
Host tensor operations are limited to allocation, metadata inspection, and
views.
"""

import math

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16, linear_bf16_io
from qwen3_pyasc.kernels.tensor_ops import pack_q_group, scatter_q_group
from qwen3_pyasc.kernels.vector_ops import cast_fp32

PAGE_SIZE = 128
STATE_STRIDE = 128  # FP32 rows occupy separate 512-byte data-cache lines.


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _append_paged_cache_kernel(k: asc.GlobalAddress, v: asc.GlobalAddress, k_cache: asc.GlobalAddress,
                               v_cache: asc.GlobalAddress, slot_mapping: asc.GlobalAddress,
                               token_indices: asc.GlobalAddress, tokens: int, original_tokens: int,
                               kv_heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int],
                               physical_slots: asc.ConstExpr[int], use_indices: asc.ConstExpr[bool],
                               bnsd: asc.ConstExpr[bool]):
    """Write all current K/V tokens to their physical slots before attention."""
    head = asc.get_block_idx()
    k_gm, v_gm = asc.GlobalTensor(), asc.GlobalTensor()
    k_cache_gm, v_cache_gm = asc.GlobalTensor(), asc.GlobalTensor()
    slots_gm, indices_gm = asc.GlobalTensor(), asc.GlobalTensor()
    k_gm.set_global_buffer(k)
    v_gm.set_global_buffer(v)
    k_cache_gm.set_global_buffer(k_cache)
    v_cache_gm.set_global_buffer(v_cache)
    slots_gm.set_global_buffer(slot_mapping)
    indices_gm.set_global_buffer(token_indices)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, slots_gm)
    if use_indices:
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, indices_gm)

    k_local = asc.LocalTensor(k.dtype, asc.TPosition.VECCALC, 0, head_dim)
    v_local = asc.LocalTensor(v.dtype, asc.TPosition.VECCALC, head_dim * 2, head_dim)
    for row in asc.range(tokens):
        original_row = row
        if use_indices:
            original_row = indices_gm.get_value(row)
        if original_row >= 0 and original_row < original_tokens:
            slot = slots_gm.get_value(original_row).max(0)
            if slot < physical_slots:
                source = (row * kv_heads + head) * head_dim
                target = (slot * kv_heads + head) * head_dim
                if bnsd:
                    target = ((slot // PAGE_SIZE * kv_heads + head) * PAGE_SIZE + slot % PAGE_SIZE) * head_dim
                asc.data_copy(k_local, k_gm[source:], count=head_dim)
                asc.data_copy(v_local, v_gm[source:], count=head_dim)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                asc.data_copy(k_cache_gm[target:], k_local, count=head_dim)
                asc.data_copy(v_cache_gm[target:], v_local, count=head_dim)
                asc.set_flag(asc.HardEvent.MTE3_MTE2)
                asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _gather_paged_history_kernel(k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
                                 keys: asc.GlobalAddress, values: asc.GlobalAddress, batch: int, end: int,
                                 aligned_end: int, table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int],
                                 kv_heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int], bnsd: asc.ConstExpr[bool]):
    """Resolve logical pages and gather one KV head's history into ND rows."""
    head = asc.get_block_idx()
    k_cache_gm, v_cache_gm = asc.GlobalTensor(), asc.GlobalTensor()
    table_gm, keys_gm, values_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    k_cache_gm.set_global_buffer(k_cache)
    v_cache_gm.set_global_buffer(v_cache)
    table_gm.set_global_buffer(block_table)
    keys_gm.set_global_buffer(keys)
    values_gm.set_global_buffer(values)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table_gm)

    k_local = asc.LocalTensor(k_cache.dtype, asc.TPosition.VECCALC, 0, head_dim)
    v_local = asc.LocalTensor(v_cache.dtype, asc.TPosition.VECCALC, head_dim * 2, head_dim)
    for position in asc.range(aligned_end):
        output_offset = (head * aligned_end + position) * head_dim
        # PAGE_SIZE is a multiple of the 16-token GEMM alignment, so an
        # aligned tail never crosses into an extra logical page.
        logical_page = position // PAGE_SIZE
        page = position * 0 - 1
        if position < end:
            page = table_gm.get_value(batch * table_stride + logical_page)
        if position < end and (page >= 0 and page < physical_pages):
            slot = page * PAGE_SIZE + position % PAGE_SIZE
            source = (slot * kv_heads + head) * head_dim
            if bnsd:
                source = ((page * kv_heads + head) * PAGE_SIZE + position % PAGE_SIZE) * head_dim
            asc.data_copy(k_local, k_cache_gm[source:], count=head_dim)
            asc.data_copy(v_local, v_cache_gm[source:], count=head_dim)
            asc.set_flag(asc.HardEvent.MTE2_MTE3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            asc.data_copy(keys_gm[output_offset:], k_local, count=head_dim)
            asc.data_copy(values_gm[output_offset:], v_local, count=head_dim)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            # Tail zeroing uses V on the same UB. Prevent it from overtaking
            # valid-row MTE2/MTE3 copies at the branch transition.
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
        else:
            # The aligned tail must be zero: softmax masks its scores, while
            # the following PV matmul still reads the corresponding V rows.
            asc.duplicate(k_local, 0.0, count=head_dim)
            asc.duplicate(v_local, 0.0, count=head_dim)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(keys_gm[output_offset:], k_local, count=head_dim)
            asc.data_copy(values_gm[output_offset:], v_local, count=head_dim)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _page_probability_kernel(scores: asc.GlobalAddress, probabilities: asc.GlobalAddress, max_state: asc.GlobalAddress,
                             sum_state: asc.GlobalAddress, alpha_state: asc.GlobalAddress,
                             beta_state: asc.GlobalAddress, absolute_start: int, tokens: int, page_start: int,
                             first_page: asc.ConstExpr[bool], scale: asc.ConstExpr[float],
                             fp32_scores: asc.ConstExpr[bool], rounded_denominator: asc.ConstExpr[bool],
                             valid_rows: int, attention_tile: asc.ConstExpr[int]):
    """Create BF16 page exponentials and update FP32 online softmax scalars."""
    row = asc.get_block_idx()
    scores_gm, probability_gm = asc.GlobalTensor(), asc.GlobalTensor()
    max_gm, sum_gm = asc.GlobalTensor(), asc.GlobalTensor()
    alpha_gm, beta_gm = asc.GlobalTensor(), asc.GlobalTensor()
    scores_gm.set_global_buffer(scores)
    probability_gm.set_global_buffer(probabilities)
    max_gm.set_global_buffer(max_state)
    sum_gm.set_global_buffer(sum_state)
    alpha_gm.set_global_buffer(alpha_state)
    beta_gm.set_global_buffer(beta_state)
    if row >= valid_rows:
        zero = asc.LocalTensor(probabilities.dtype, asc.TPosition.VECCALC, 0, attention_tile)
        asc.duplicate(zero, 0.0, count=attention_tile)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(probability_gm[row * attention_tile:], zero, count=attention_tile)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    else:
        if not first_page:
            asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, max_gm)
            asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)

        score_bf16 = asc.LocalTensor(scores.dtype, asc.TPosition.VECCALC, 0, attention_tile)
        score_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 4, attention_tile)
        exp_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 8, attention_tile)
        exp_bf16 = asc.LocalTensor(probabilities.dtype, asc.TPosition.VECCALC, attention_tile * 12, attention_tile)
        exp_rounded_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 14, attention_tile)
        max_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18, 8)
        sum_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18 + 32, 8)
        reduce_tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18 + 64, attention_tile)
        alpha_vec = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 22 + 64, 8)
        beta_vec = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 22 + 96, 8)

        valid = (absolute_start + (row % tokens) - page_start + 1).min(attention_tile)
        if valid <= 0:
            asc.duplicate(exp_bf16, 0.0, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(probability_gm[row * attention_tile:], exp_bf16, count=attention_tile)
            alpha_gm.set_value(row * STATE_STRIDE, 1.0)
            beta_gm.set_value(row * STATE_STRIDE, 0.0)
        else:
            if fp32_scores:
                asc.data_copy(score_f32, scores_gm[row * attention_tile:], count=attention_tile)
            else:
                asc.data_copy(score_bf16, scores_gm[row * attention_tile:], count=attention_tile)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            if not fp32_scores:
                asc.cast(score_f32, score_bf16, asc.RoundMode.CAST_NONE, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(score_f32, score_f32, scale, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            for column in asc.range(valid, attention_tile):
                score_f32.set_value(column, -3.0e38)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.reduce_max(max_local, score_f32, reduce_tmp, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            page_max = max_local.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.adds(score_f32, score_f32, -page_max, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(exp_f32, score_f32, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(exp_bf16, exp_f32, asc.RoundMode.CAST_RINT, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # The prefill golden sums BF16-rounded exponentials in FP32.
            asc.cast(exp_rounded_f32, exp_bf16, asc.RoundMode.CAST_NONE, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if rounded_denominator:
                asc.reduce_sum(sum_local, exp_rounded_f32, reduce_tmp, count=attention_tile)
            else:
                asc.reduce_sum(sum_local, exp_f32, reduce_tmp, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            page_sum = sum_local.get_value(0)

            if first_page:
                next_max = page_max
                next_sum = page_sum
                alpha = 0.0
                beta = 1.0
            else:
                old_max = max_gm.get_value(row * STATE_STRIDE)
                old_sum = sum_gm.get_value(row * STATE_STRIDE)
                next_max = old_max
                if page_max > old_max:
                    next_max = page_max
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
                asc.duplicate(alpha_vec, old_max - next_max, count=8)
                asc.duplicate(beta_vec, page_max - next_max, count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(alpha_vec, alpha_vec, count=8)
                asc.exp(beta_vec, beta_vec, count=8)
                asc.set_flag(asc.HardEvent.V_S)
                asc.wait_flag(asc.HardEvent.V_S)
                alpha = alpha_vec.get_value(0)
                beta = beta_vec.get_value(0)
                next_sum = alpha * old_sum + beta * page_sum

            max_gm.set_value(row * STATE_STRIDE, next_max)
            sum_gm.set_value(row * STATE_STRIDE, next_sum)
            alpha_gm.set_value(row * STATE_STRIDE, alpha)
            beta_gm.set_value(row * STATE_STRIDE, beta)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(probability_gm[row * attention_tile:], exp_bf16, count=attention_tile)

        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, max_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _online_output_kernel(page_output: asc.GlobalAddress, output_state: asc.GlobalAddress,
                          alpha_state: asc.GlobalAddress, beta_state: asc.GlobalAddress, head_dim: asc.ConstExpr[int],
                          first_page: asc.ConstExpr[bool]):
    """Merge one FP32 PV page into the FP32 online output state."""
    row = asc.get_block_idx()
    page_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor()
    alpha_gm, beta_gm = asc.GlobalTensor(), asc.GlobalTensor()
    page_gm.set_global_buffer(page_output)
    output_gm.set_global_buffer(output_state)
    alpha_gm.set_global_buffer(alpha_state)
    beta_gm.set_global_buffer(beta_state)
    page_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, head_dim)
    old_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 4, head_dim)
    result_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 8, head_dim)

    asc.data_copy(page_local, page_gm[row * head_dim:], count=head_dim)
    if first_page:
        asc.set_flag(asc.HardEvent.MTE2_MTE3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        asc.data_copy(output_gm[row * head_dim:], page_local, count=head_dim)
    else:
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)
        alpha = alpha_gm.get_value(row * STATE_STRIDE)
        beta = beta_gm.get_value(row * STATE_STRIDE)
        asc.data_copy(old_local, output_gm[row * head_dim:], count=head_dim)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.muls(old_local, old_local, alpha, count=head_dim)
        asc.muls(page_local, page_local, beta, count=head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(result_local, old_local, page_local, count=head_dim)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(output_gm[row * head_dim:], result_local, count=head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _normalize_output_kernel(output_state: asc.GlobalAddress, sum_state: asc.GlobalAddress, result: asc.GlobalAddress,
                             head_dim: asc.ConstExpr[int], reciprocal: asc.ConstExpr[bool]):
    """Divide accumulated FP32 PV by online denominator and round to BF16."""
    row = asc.get_block_idx()
    output_gm, sum_gm, result_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    output_gm.set_global_buffer(output_state)
    sum_gm.set_global_buffer(sum_state)
    result_gm.set_global_buffer(result)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
    denominator = sum_gm.get_value(row * STATE_STRIDE)
    accumulated = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, head_dim)
    normalized = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 4, head_dim)
    rounded = asc.LocalTensor(result.dtype, asc.TPosition.VECCALC, head_dim * 8, head_dim)
    asc.data_copy(accumulated, output_gm[row * head_dim:], count=head_dim)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.duplicate(normalized, denominator, count=head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if reciprocal:
        asc.reciprocal(normalized, normalized, count=head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(normalized, accumulated, normalized, count=head_dim)
    else:
        asc.div(normalized, accumulated, normalized, count=head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=head_dim)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(result_gm[row * head_dim:], rounded, count=head_dim)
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
    tensors = [q, k_cache, v_cache, block_table, slot_mapping]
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


def paged_attention_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor,
                         v_cache: torch.Tensor, block_table: torch.Tensor, slot_mapping: torch.Tensor,
                         sequences: list[tuple[int, int, int, int]], token_indices: torch.Tensor | None = None, *,
                         precision_mode: str = 'prefill', cache_layout: str = 'BSND', attention_tile: int = 128,
                         _cache_writer=None, _history_loader=None, _projection_weight=None,
                         _three_groups=False) -> torch.Tensor:
    """Append packed K/V and evaluate causal paged GQA for all sequence segments.

    `slot_mapping` is indexed by original token row; when `token_indices` is
    present, its value maps each packed row to that original row. Negative
    slots are clamped to physical slot zero.
    """
    if precision_mode not in ('prefill', 'decode', 'a8w8', 'prefill_golden'):
        raise ValueError('precision_mode must be prefill, decode, a8w8 or prefill_golden')
    if cache_layout not in ('BSND', 'BNSD'):
        raise ValueError('cache_layout must be BSND or BNSD')
    if attention_tile not in (16, 128, 512):
        raise ValueError('attention_tile must be 16, 128 or 512')
    # Native prefill and decode accumulate QK/PV in FP32.
    # The prefill reference mode rounds both matmuls to BF16.
    fp32_matmul = precision_mode != 'prefill_golden'
    tokens, q_heads, kv_heads, head_dim, pages = _check_inputs(q, k, v, k_cache, v_cache, block_table, slot_mapping,
                                                               sequences, token_indices, cache_layout)
    from qwen3_pyasc.runtime.decode_buffers import decode_empty
    output = decode_empty('attention.output', (tokens, q_heads * head_dim), dtype=torch.bfloat16, device=q.device)
    projected = None
    if _projection_weight is not None:
        if precision_mode not in ('prefill', 'decode'):
            raise ValueError('attention output projection requires normal BF16 prefill/decode')
        if (_projection_weight.shape[0] != q_heads * head_dim or _projection_weight.dtype != torch.bfloat16
                or _projection_weight.device != q.device or not _projection_weight.is_contiguous()):
            raise ValueError('O weight must be contiguous BF16 IO on the attention device')
        projected = decode_empty('attention.projected', ((tokens + 15) // 16 * 16, _projection_weight.shape[1]),
                                 dtype=torch.float32, device=q.device)
    if tokens == 0:
        return output if projected is None else projected[:tokens]

    indices_arg = slot_mapping if token_indices is None else token_indices
    if _three_groups:
        pass  # Already written by front_group under the same host synchronization.
    elif _cache_writer is None:
        launch(_append_paged_cache_kernel, kv_heads, q.device, k, v, k_cache, v_cache, slot_mapping, indices_arg,
               tokens, slot_mapping.numel(), kv_heads, head_dim, pages * PAGE_SIZE, token_indices is not None,
               cache_layout == 'BNSD')
    else:
        _cache_writer(k, v, k_cache, v_cache, sequences, block_table.shape[1])

    group_size = q_heads // kv_heads
    last_projection_segment = max((i for i, segment in enumerate(sequences) if segment[2] > 0), default=-1)
    for segment_index, (batch, row_start, count, absolute_start) in enumerate(sequences):
        if count == 0:
            continue
        end = absolute_start + count
        aligned_end = (end + max(PAGE_SIZE, attention_tile) - 1) // max(PAGE_SIZE, attention_tile) * max(
            PAGE_SIZE, attention_tile)
        if _history_loader is None:
            keys = decode_empty('attention.history_k', (kv_heads, aligned_end, head_dim), dtype=torch.bfloat16,
                                device=q.device)
            values = decode_empty('attention.history_v', (kv_heads, aligned_end, head_dim), dtype=torch.bfloat16,
                                  device=q.device)
            if not _three_groups:
                launch(_gather_paged_history_kernel, kv_heads, q.device, k_cache, v_cache, block_table, keys, values,
                       batch, end, aligned_end, block_table.shape[1], pages, kv_heads, head_dim, cache_layout == 'BNSD')
        else:
            keys, values = _history_loader(k_cache, v_cache, batch, end, aligned_end, block_table.shape[1])

        segment_q = q[row_start:row_start + count]
        segment_out = output[row_start:row_start + count].view(count, q_heads, head_dim)
        if not fp32_matmul:
            for kv_head in range(kv_heads):
                queries = pack_q_group(segment_q, kv_head, group_size, pad_to=16)
                rows = group_size * count
                state_shape = (rows, STATE_STRIDE)
                max_state = torch.empty(state_shape, dtype=torch.float32, device=q.device)
                sum_state = torch.empty(state_shape, dtype=torch.float32, device=q.device)
                alpha_state = torch.empty(state_shape, dtype=torch.float32, device=q.device)
                beta_state = torch.empty(state_shape, dtype=torch.float32, device=q.device)
                output_state = torch.empty((rows, head_dim), dtype=torch.float32, device=q.device)

                for page in range((end + attention_tile - 1) // attention_tile):
                    page_start = page * attention_tile
                    page_keys = keys[kv_head, page_start:page_start + attention_tile]
                    page_values = values[kv_head, page_start:page_start + attention_tile]
                    scores = linear_bf16(queries, page_keys,
                                         output_dtype=torch.float32 if fp32_matmul else torch.bfloat16)
                    probabilities = torch.empty(scores.shape, dtype=torch.bfloat16, device=q.device)
                    launch(_page_probability_kernel, queries.shape[0], q.device, scores, probabilities, max_state,
                           sum_state, alpha_state, beta_state, absolute_start, count, page_start, page == 0,
                           1.0 / math.sqrt(head_dim), fp32_matmul, precision_mode != 'decode', rows, attention_tile)
                    page_output = linear_bf16_io(probabilities, page_values,
                                                 output_dtype=torch.float32 if fp32_matmul else torch.bfloat16)
                    if not fp32_matmul:
                        page_output = cast_fp32(page_output)
                    launch(_online_output_kernel, rows, q.device, page_output, output_state, alpha_state, beta_state,
                           head_dim, page == 0)

                attended = torch.empty((rows, head_dim), dtype=torch.bfloat16, device=q.device)
                launch(_normalize_output_kernel, rows, q.device, output_state, sum_state, attended, head_dim,
                       precision_mode == 'decode')
                scatter_q_group(attended, segment_out, kv_head, group_size)
            continue
        if precision_mode in ('prefill', 'decode'):
            from qwen3_pyasc.kernels.attention.segment_attention import attention_segment
            # Keep the original whole-window O GEMM. Earlier segments finish
            # their BF16 writes before the last segment performs projection.
            project_here = projected is not None and segment_index == last_projection_segment
            attention_segment(
                segment_q, keys, values, segment_out, absolute_start, count, attention_tile, precision_mode,
                projection_weight=_projection_weight if project_here else None,
                projection_out=projected if project_here else None, projection_input=output if project_here else None,
                projection_rows=tokens if project_here else None,
                history_source=(k_cache, v_cache, block_table, batch, end, block_table.shape[1],
                                pages) if _three_groups else None)
            continue
        from qwen3_pyasc.kernels.gemm.grouped_linear import batched_linear
        rows = group_size * count
        padded_rows = (rows + 15) // 16 * 16
        per_head_bytes = padded_rows * (head_dim * 6 + attention_tile * 6) + rows * (STATE_STRIDE * 16 + head_dim * 6)
        chunk = max(1, min(kv_heads, (16 * 1024 * 1024) // per_head_bytes))
        for first in range(0, kv_heads, chunk):
            heads = min(chunk, kv_heads - first)
            queries = torch.empty((heads, padded_rows, head_dim), dtype=q.dtype, device=q.device)
            states = [torch.empty((heads, rows, STATE_STRIDE), dtype=torch.float32, device=q.device) for _ in range(4)]
            max_state, sum_state, alpha_state, beta_state = states
            output_state = torch.empty((heads, rows, head_dim), dtype=torch.float32, device=q.device)
            for h in range(heads):
                pack_q_group(segment_q, first + h, group_size, pad_to=16, out=queries[h])
            for page in range((end + attention_tile - 1) // attention_tile):
                page_start = page * attention_tile
                offset = first * aligned_end * head_dim + page_start * head_dim
                scores = batched_linear(queries, keys, attention_tile, head_dim, trans=True, weight_offset=offset)
                probabilities = torch.empty(scores.shape, dtype=torch.bfloat16, device=q.device)
                for h in range(heads):
                    launch(_page_probability_kernel, padded_rows, q.device, scores[h], probabilities[h], max_state[h],
                           sum_state[h], alpha_state[h], beta_state[h], absolute_start, count, page_start, page == 0,
                           1.0 / math.sqrt(head_dim), True, precision_mode != 'decode', rows, attention_tile)
                page_output = batched_linear(probabilities, values, head_dim, attention_tile, trans=False,
                                             weight_offset=offset)
                for h in range(heads):
                    launch(_online_output_kernel, rows, q.device, page_output[h], output_state[h], alpha_state[h],
                           beta_state[h], head_dim, page == 0)
            for h in range(heads):
                attended = torch.empty((rows, head_dim), dtype=torch.bfloat16, device=q.device)
                launch(_normalize_output_kernel, rows, q.device, output_state[h], sum_state[h], attended, head_dim,
                       precision_mode == 'decode')
                scatter_q_group(attended, segment_out, first + h, group_size)
    return output if projected is None else projected[:tokens]
