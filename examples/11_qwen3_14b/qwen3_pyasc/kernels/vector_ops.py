# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyAsc DMA, vector arithmetic, and greedy sampling for Qwen3.

PyTorch only allocates result tensors here; all model arithmetic and
data-dependent indexing happens inside PyAsc kernels.
"""

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _embedding_kernel(ids: asc.GlobalAddress, table: asc.GlobalAddress, out: asc.GlobalAddress,
                      tokens: asc.ConstExpr[int], hidden: asc.ConstExpr[int]):
    ids_gm, table_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids_gm.set_global_buffer(ids)
    table_gm.set_global_buffer(table)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, ids_gm)
    row = asc.LocalTensor(table.dtype, asc.TPosition.VECCALC, 0, hidden)
    for token in asc.range(asc.get_block_idx(), tokens, asc.get_block_num()):
        token_id = ids_gm.get_value(token)
        asc.data_copy(row, table_gm[token_id * hidden:], count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_MTE3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        asc.data_copy(out_gm[token * hidden:], row, count=hidden)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _rope_kernel(x: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress, out: asc.GlobalAddress,
                 start: int, tokens: asc.ConstExpr[int], heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int]):
    x_gm, cos_gm, sin_gm, out_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    x_gm.set_global_buffer(x)
    cos_gm.set_global_buffer(cos)
    sin_gm.set_global_buffer(sin)
    out_gm.set_global_buffer(out)
    half = head_dim // 2
    vector_bytes = head_dim * x.dtype.sizeof()
    fp32_bytes = head_dim * asc.float32.sizeof()
    scratch_bytes = half * asc.float32.sizeof()
    vector = asc.LocalTensor(x.dtype, asc.TPosition.VECIN, 0, head_dim)
    vector_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, vector_bytes, head_dim)
    cos_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, vector_bytes + fp32_bytes, head_dim)
    sin_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, vector_bytes + 2 * fp32_bytes, head_dim)
    result_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, vector_bytes + 3 * fp32_bytes, head_dim)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, vector_bytes + 4 * fp32_bytes, half)
    result = asc.LocalTensor(out.dtype, asc.TPosition.VECOUT, vector_bytes + 4 * fp32_bytes + scratch_bytes, head_dim)
    for row in asc.range(asc.get_block_idx(), tokens * heads, asc.get_block_num()):
        token = row // heads
        asc.data_copy(vector, x_gm[row * head_dim:], count=head_dim)
        asc.data_copy(cos_fp32, cos_gm[(start + token) * head_dim:], count=head_dim)
        asc.data_copy(sin_fp32, sin_gm[(start + token) * head_dim:], count=head_dim)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(vector_fp32, vector, asc.RoundMode.CAST_NONE, count=head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result_fp32, vector_fp32, cos_fp32, count=half)
        asc.mul(scratch, vector_fp32[half:], sin_fp32, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(result_fp32, result_fp32, scratch, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result_fp32[half:], vector_fp32[half:], cos_fp32[half:], count=half)
        asc.mul(scratch, vector_fp32, sin_fp32[half:], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(result_fp32[half:], result_fp32[half:], scratch, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result, result_fp32, asc.RoundMode.CAST_RINT, count=head_dim)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[row * head_dim:], result, count=head_dim)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _add_residual_kernel(x: asc.GlobalAddress, delta: asc.GlobalAddress, out: asc.GlobalAddress,
                         elements: asc.ConstExpr[int]):
    x_gm, delta_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    delta_gm.set_global_buffer(delta)
    out_gm.set_global_buffer(out)
    tile_length = 256
    source_bytes = tile_length * asc.float32.sizeof()
    update_bytes = tile_length * delta.dtype.sizeof()
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, tile_length)
    update = asc.LocalTensor(delta.dtype, asc.TPosition.VECIN, source_bytes, tile_length)
    update_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, source_bytes + update_bytes, tile_length)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, source_bytes + update_bytes + source_bytes, tile_length)
    for offset in asc.range(asc.get_block_idx() * tile_length, elements, asc.get_block_num() * tile_length):
        count = (elements - offset).min(tile_length)
        asc.data_copy(source, x_gm[offset:], count=count)
        asc.data_copy(update, delta_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(update_fp32, update, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(result, source, update_fp32, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _cast_kernel(x: asc.GlobalAddress, out: asc.GlobalAddress, elements: asc.ConstExpr[int],
                 to_bf16: asc.ConstExpr[bool]):
    x_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    out_gm.set_global_buffer(out)
    tile_length = 256
    source = asc.LocalTensor(x.dtype, asc.TPosition.VECIN, 0, tile_length)
    result = asc.LocalTensor(out.dtype, asc.TPosition.VECOUT, tile_length * x.dtype.sizeof(), tile_length)
    for offset in asc.range(asc.get_block_idx() * tile_length, elements, asc.get_block_num() * tile_length):
        count = (elements - offset).min(tile_length)
        asc.data_copy(source, x_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        if to_bf16:
            asc.cast(result, source, asc.RoundMode.CAST_RINT, count=count)
        else:
            asc.cast(result, source, asc.RoundMode.CAST_NONE, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY)
def _argmax_kernel(logits: asc.GlobalAddress, out: asc.GlobalAddress, vocab: asc.ConstExpr[int]):
    logits_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    logits_gm.set_global_buffer(logits)
    out_gm.set_global_buffer(out)
    best_value = logits_gm.get_value(0)
    best_index = asc.get_block_idx() * 0
    for index in asc.range(1, vocab):
        value = logits_gm.get_value(index)
        if value > best_value:
            best_value = value
            best_index = index
    out_gm.set_value(0, best_index.cast(asc.int32))
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, out_gm)


def _require_tensor(value: torch.Tensor, dtype: torch.dtype, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _cores(elements: int) -> int:
    return min(32, max(1, elements))


def embedding_bf16(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Gather embedding rows from a BF16 table into ``[1, T, H]``."""
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("ids must be an int32 or int64 tensor")
    _require_tensor(table, torch.bfloat16, "table")
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or not ids.is_contiguous():
        raise ValueError("ids must be contiguous with shape [1, T]")
    if table.ndim != 2 or min(table.shape) < 1 or ids.device != table.device:
        raise ValueError("table must be [V, H] on the same device as ids")
    tokens, hidden = ids.shape[1], table.shape[1]
    out = torch.empty((1, tokens, hidden), dtype=torch.bfloat16, device=table.device)
    launch(_embedding_kernel, _cores(tokens), ids.device, ids, table, out, tokens, hidden)
    return out


def rope_bf16(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int) -> torch.Tensor:
    """Apply NeoX half-split RoPE to ``[1, T, heads, D]`` BF16 Q/K."""
    _require_tensor(x, torch.bfloat16, "x")
    _require_tensor(cos, torch.float32, "cos")
    _require_tensor(sin, torch.float32, "sin")
    if x.ndim != 4 or x.shape[0] != 1 or min(x.shape) < 1 or x.shape[-1] % 2:
        raise ValueError("x must have shape [1, T, heads, even D]")
    if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[1] != x.shape[-1]:
        raise ValueError("cos and sin must have shape [max_context, D]")
    if x.device != cos.device or x.device != sin.device:
        raise ValueError("RoPE inputs must be on the same device")
    if start < 0 or start + x.shape[1] > cos.shape[0]:
        raise ValueError("RoPE positions exceed the table")
    out = torch.empty_like(x)
    launch(_rope_kernel, _cores(x.numel()), x.device, x, cos, sin, out, start, x.shape[1], x.shape[2], x.shape[3])
    return out


def add_residual(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Return FP32 residual ``x + delta`` with a BF16 update."""
    _require_tensor(x, torch.float32, "x")
    _require_tensor(delta, torch.bfloat16, "delta")
    if x.shape != delta.shape or x.device != delta.device or x.numel() == 0:
        raise ValueError("x and delta must have the same nonempty shape and device")
    out = torch.empty_like(x)
    launch(_add_residual_kernel, _cores(x.numel()), x.device, x, delta, out, x.numel())
    return out


def cast_bf16(x: torch.Tensor) -> torch.Tensor:
    """Cast FP32 to BF16 in PyAsc."""
    _require_tensor(x, torch.float32, "x")
    if x.numel() == 0:
        raise ValueError("x must be nonempty")
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    launch(_cast_kernel, _cores(x.numel()), x.device, x, out, x.numel(), True)
    return out


def cast_fp32(x: torch.Tensor) -> torch.Tensor:
    """Cast BF16 to FP32 in PyAsc."""
    _require_tensor(x, torch.bfloat16, "x")
    if x.numel() == 0:
        raise ValueError("x must be nonempty")
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    launch(_cast_kernel, _cores(x.numel()), x.device, x, out, x.numel(), False)
    return out


def argmax_bf16(logits: torch.Tensor) -> torch.Tensor:
    """Return the first maximal vocabulary index as a one-element int32 tensor."""
    _require_tensor(logits, torch.bfloat16, "logits")
    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] < 1:
        raise ValueError("logits must have shape [1, V]")
    # BiSheng does not support scalar BF16 casts. Convert through the vector
    # Cast API before the scalar comparison loop.
    logits_fp32 = cast_fp32(logits)
    out = torch.empty((1, ), dtype=torch.int32, device=logits.device)
    launch(_argmax_kernel, 1, logits.device, logits_fp32, out, logits.shape[1])
    return out
