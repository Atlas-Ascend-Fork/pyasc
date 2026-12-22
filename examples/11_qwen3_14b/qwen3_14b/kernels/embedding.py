# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Indexed BF16 embedding on the current stream."""
import asc
import asc.runtime.config as config
import torch

from qwen3_14b.kernels.launch import launch

_MAX_BLOCKS = 32
_ROW_TILE = 4096


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _embedding_packed_kernel(input_ids: asc.GlobalAddress, weight: asc.GlobalAddress, token_indices: asc.GlobalAddress,
                             out: asc.GlobalAddress, rows: int, input_count: int, vocab: asc.ConstExpr[int],
                             hidden: asc.ConstExpr[int]):
    ids_gm, weight_gm = asc.GlobalTensor(), asc.GlobalTensor()
    indices_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    ids_gm.set_global_buffer(input_ids)
    weight_gm.set_global_buffer(weight)
    indices_gm.set_global_buffer(token_indices)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, ids_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, indices_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)

    local = asc.LocalTensor(weight.dtype, asc.TPosition.VECCALC, 0, _ROW_TILE)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        input_row = indices_gm.get_value(row)
        token_id = input_row * 0 - 1
        if input_row >= 0 and input_row < input_count:
            token_id = ids_gm.get_value(input_row)
        asc.set_flag(asc.HardEvent.S_MTE2)
        asc.wait_flag(asc.HardEvent.S_MTE2)
        for column in asc.range(0, hidden, _ROW_TILE):
            count = (hidden - column).min(_ROW_TILE)
            if token_id >= 0 and token_id < vocab:
                asc.data_copy(local, weight_gm[token_id * hidden + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                # Bad device-side metadata cannot be raised on the host without
                # a data read; use a deterministic zero row instead.
                asc.duplicate(local, 0.0, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(out_gm[row * hidden + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _require(value: torch.Tensor, dtype: torch.dtype, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if not value.is_contiguous() or value.device.type not in ("cpu", "npu"):
        raise ValueError(f"{name} must be contiguous on CPU or NPU")


def _require_rows(value: torch.Tensor, name: str) -> tuple[int, int]:
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{name} must be a BF16 or FP32 tensor")
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError(f"{name} must have nonempty shape [M,H]")
    if not value.is_contiguous() or value.device.type not in ("cpu", "npu"):
        raise ValueError(f"{name} must be contiguous on CPU or NPU")
    if value.shape[1] * value.element_size() % 32 or value.data_ptr() % 32:
        raise ValueError(f"{name} rows and base address must be 32-byte aligned")
    return value.shape


def _cores(rows: int) -> int:
    return min(_MAX_BLOCKS, max(1, rows))


def embedding_packed(input_ids: torch.Tensor, weight: torch.Tensor, token_indices: torch.Tensor) -> torch.Tensor:
    """Gather BF16 embeddings for flat ``input_ids[token_indices]``.

    For decode input of shape [B,8], request b's token is at flat index b * 8.
    An invalid device-side index or token ID produces a zero output row.
    """
    _require(input_ids, torch.int32, "input_ids")
    _require(token_indices, torch.int32, "token_indices")
    vocab, hidden = _require_rows(weight, "weight")
    if weight.dtype != torch.bfloat16 or input_ids.ndim != 1 or token_indices.ndim != 1:
        raise ValueError("require input_ids[T], BF16 weight[V,H], token_indices[N]")
    if input_ids.shape[0] < 1 and token_indices.shape[0] > 0:
        raise ValueError("nonempty token_indices require nonempty input_ids")
    if input_ids.device != weight.device or token_indices.device != weight.device:
        raise ValueError("all inputs must share a device")
    rows = token_indices.shape[0]
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=weight.device)
    if rows:
        launch(_embedding_packed_kernel, _cores(rows), weight.device, input_ids, weight, token_indices, out, rows,
               input_ids.shape[0], vocab, hidden)
    return out
