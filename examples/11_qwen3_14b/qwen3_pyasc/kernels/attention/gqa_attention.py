# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 grouped-query attention using PyAsc kernels for every arithmetic step.

The straightforward per-KV-head schedule favours a small, auditable model path
over a fused attention pipeline. Each of the eight KV heads shares keys and
values with its five query heads. All score, softmax, and PV math runs in
PyAsc; PyTorch only allocates buffers and creates views.
"""

import math

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16
from qwen3_pyasc.kernels.tensor_ops import copy_rows, pack_q_group, scatter_q_group, transpose_2d, zeros
from qwen3_pyasc.runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _append_cache_kernel(k: asc.GlobalAddress, v: asc.GlobalAddress, k_cache: asc.GlobalAddress,
                         v_cache: asc.GlobalAddress, start: int, tokens: asc.ConstExpr[int],
                         kv_heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int], capacity: asc.ConstExpr[int]):
    """Copy current-token K/V rows into the contiguous per-head cache."""
    head = asc.get_block_idx()
    k_in, v_in = asc.GlobalTensor(), asc.GlobalTensor()
    k_out, v_out = asc.GlobalTensor(), asc.GlobalTensor()
    k_in.set_global_buffer(k)
    v_in.set_global_buffer(v)
    k_out.set_global_buffer(k_cache)
    v_out.set_global_buffer(v_cache)
    k_local = asc.LocalTensor(k.dtype, asc.TPosition.VECCALC, 0, head_dim)
    v_local = asc.LocalTensor(v.dtype, asc.TPosition.VECCALC, head_dim * 2, head_dim)
    for token in asc.range(tokens):
        source = (token * kv_heads + head) * head_dim
        target = (head * capacity + start + token) * head_dim
        asc.data_copy(k_local, k_in[source:], count=head_dim)
        asc.data_copy(v_local, v_in[source:], count=head_dim)
        asc.set_flag(asc.HardEvent.MTE2_MTE3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        asc.data_copy(k_out[target:], k_local, count=head_dim)
        asc.data_copy(v_out[target:], v_local, count=head_dim)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=True)
def _causal_softmax_kernel(scores: asc.GlobalAddress, probabilities: asc.GlobalAddress, start: int,
                           tokens: asc.ConstExpr[int], width: asc.ConstExpr[int], scale: asc.ConstExpr[float]):
    """Scale one QK row, apply causal mask, and calculate stable FP32 softmax."""
    row = asc.get_block_idx()
    score_gm, prob_gm = asc.GlobalTensor(), asc.GlobalTensor()
    score_gm.set_global_buffer(scores)
    prob_gm.set_global_buffer(probabilities)
    src_bf16 = asc.LocalTensorAuto(scores.dtype, width)
    score_f32 = asc.LocalTensorAuto(asc.float32, width)
    prob_f32 = asc.LocalTensorAuto(asc.float32, width)
    prob_bf16 = asc.LocalTensorAuto(probabilities.dtype, width)
    sum_local = asc.LocalTensorAuto(asc.float32, 8)
    max_local = asc.LocalTensorAuto(asc.float32, 8)
    reduce_tmp = asc.LocalTensorAuto(asc.float32, width)

    asc.data_copy(src_bf16, score_gm[row * width:], count=width)
    asc.cast(score_f32, src_bf16, asc.RoundMode.CAST_NONE, count=width)
    asc.muls(score_f32, score_f32, scale, count=width)
    valid = start + (row % tokens) + 1
    # valid can be any token position. Scalar writes avoid a misaligned vector
    # destination when the causal boundary is not a 32-byte multiple.
    for column in asc.range(valid, width):
        score_f32.set_value(column, -1.0e4)

    # The count overloads reduce all columns to the first local element. A
    # full-width scratch buffer is more than the reduction APIs require and
    # stays within UB even at the 4096-token context ceiling.
    asc.reduce_max(max_local, score_f32, reduce_tmp, count=width)
    max_value = max_local.get_value(0)
    asc.adds(score_f32, score_f32, -max_value, count=width)
    asc.exp(prob_f32, score_f32, count=width)
    asc.reduce_sum(sum_local, prob_f32, reduce_tmp, count=width)
    sum_value = sum_local.get_value(0)
    asc.muls(prob_f32, prob_f32, 1.0 / sum_value, count=width)
    asc.cast(prob_bf16, prob_f32, asc.RoundMode.CAST_RINT, count=width)
    asc.data_copy(prob_gm[row * width:], prob_bf16, count=width)


def _validate_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     start: int) -> tuple[int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or q.shape[0] != 1 or k.shape[0] != 1:
        raise ValueError("require q[1,T,Q,D] and k/v[1,T,KV,D]")
    _, tokens, q_heads, head_dim = q.shape
    if tokens < 1 or k.shape[1] != tokens or k.shape[3] != head_dim:
        raise ValueError("Q/K/V token counts and head dimensions must agree")
    kv_heads = k.shape[2]
    if kv_heads < 1 or q_heads % kv_heads or head_dim % 16:
        raise ValueError("Q heads must divide KV heads and head_dim must be 16 aligned")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("Q/K/V must be BF16")
    capacity = k_cache.shape[2] if k_cache.ndim == 4 else 0
    if k_cache.shape != (1, kv_heads, capacity, head_dim) or v_cache.shape != k_cache.shape:
        raise ValueError("cache shape must be [1,KV,capacity,D]")
    if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise TypeError("KV cache must be BF16")
    if not isinstance(start, int) or start < 0 or start + tokens > capacity:
        raise ValueError("start and token count must fit cache capacity")
    if any(tensor.device != q.device for tensor in (k, v, k_cache, v_cache)):
        raise ValueError("Q/K/V and cache must share a device")
    return tokens, q_heads, kv_heads, head_dim


def attention_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                   start: int) -> torch.Tensor:
    """Append K/V and calculate causal GQA for a prefill chunk or decode token.

    The cache layout is [1, KV heads, context capacity, head dimension]. This
    function only reads cache positions 0..start+T-1, which must have been
    filled by preceding calls. It returns [1,T,Q heads * head_dim].
    """
    tokens, q_heads, kv_heads, head_dim = _validate_inputs(q, k, v, k_cache, v_cache, start)
    end = start + tokens
    width = ((end + 15) // 16) * 16
    group_size = q_heads // kv_heads
    if any(not tensor.is_contiguous() for tensor in (q, k, v, k_cache, v_cache)):
        raise ValueError('Q/K/V and cache must be contiguous')
    launch(_append_cache_kernel, kv_heads, q.device, k, v, k_cache, v_cache, start, tokens, kv_heads, head_dim,
           k_cache.shape[2])

    output = torch.empty((1, tokens, q_heads, head_dim), dtype=torch.bfloat16, device=q.device)
    for kv_head in range(kv_heads):
        # One shared K/V matrix serves every query head in this group.
        keys = zeros((width, head_dim), torch.bfloat16, q.device)
        value_rows = zeros((width, head_dim), torch.bfloat16, q.device)
        copy_rows(k_cache[0, kv_head], keys, end, head_dim, head_dim, head_dim)
        copy_rows(v_cache[0, kv_head], value_rows, end, head_dim, head_dim, head_dim)
        values = transpose_2d(value_rows)
        queries = pack_q_group(q.view(tokens, q_heads, head_dim), kv_head, group_size)
        scores = linear_bf16(queries, keys)
        probabilities = torch.empty_like(scores)
        launch(_causal_softmax_kernel, group_size * tokens, q.device, scores, probabilities, start, tokens, width,
               1.0 / math.sqrt(head_dim))
        attended = linear_bf16(probabilities, values)
        scatter_q_group(attended, output.view(tokens, q_heads, head_dim), kv_head, group_size)
    return output.view(1, tokens, q_heads * head_dim)
