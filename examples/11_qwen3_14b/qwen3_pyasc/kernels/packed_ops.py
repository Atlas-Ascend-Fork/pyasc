# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Indexed packed-row transfers and device greedy sampling for Qwen3.

Torch is used only for output allocation and tensor metadata checks. Indices,
embedding IDs, logits, and output values are read or written by PyASC kernels.
"""

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch

_MAX_BLOCKS = 32
_ROW_TILE = 4096
_GREEDY_TILE = 256


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _embedding_packed_kernel(input_ids: asc.GlobalAddress, weight: asc.GlobalAddress, token_indices: asc.GlobalAddress,
                             out: asc.GlobalAddress, rows: asc.ConstExpr[int], input_count: asc.ConstExpr[int],
                             vocab: asc.ConstExpr[int], hidden: asc.ConstExpr[int]):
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


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _gather_rows_kernel(src: asc.GlobalAddress, indices: asc.GlobalAddress, out: asc.GlobalAddress,
                        rows: asc.ConstExpr[int], source_rows: asc.ConstExpr[int], hidden: asc.ConstExpr[int]):
    src_gm, indices_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    indices_gm.set_global_buffer(indices)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, indices_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)

    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, _ROW_TILE)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        source_row = indices_gm.get_value(row)
        asc.set_flag(asc.HardEvent.S_MTE2)
        asc.wait_flag(asc.HardEvent.S_MTE2)
        for column in asc.range(0, hidden, _ROW_TILE):
            count = (hidden - column).min(_ROW_TILE)
            if source_row >= 0 and source_row < source_rows:
                asc.data_copy(local, src_gm[source_row * hidden + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                asc.duplicate(local, 0.0, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(out_gm[row * hidden + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _scatter_rows_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, src_indices: asc.GlobalAddress,
                         dst_indices: asc.GlobalAddress, rows: asc.ConstExpr[int], source_rows: asc.ConstExpr[int],
                         destination_rows: asc.ConstExpr[int], hidden: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_indices_gm, dst_indices_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    src_indices_gm.set_global_buffer(src_indices)
    dst_indices_gm.set_global_buffer(dst_indices)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, src_indices_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_indices_gm)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)

    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, _ROW_TILE)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        source_row = src_indices_gm.get_value(row)
        destination_row = dst_indices_gm.get_value(row)
        asc.set_flag(asc.HardEvent.S_MTE2)
        asc.wait_flag(asc.HardEvent.S_MTE2)
        if source_row >= 0 and source_row < source_rows:
            if destination_row >= 0 and destination_row < destination_rows:
                for column in asc.range(0, hidden, _ROW_TILE):
                    count = (hidden - column).min(_ROW_TILE)
                    asc.data_copy(local, src_gm[source_row * hidden + column:], count=count)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(dst_gm[destination_row * hidden + column:], local, count=count)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _greedy_logits_kernel(logits: asc.GlobalAddress, out: asc.GlobalAddress, maxima: asc.GlobalAddress,
                          batch: asc.ConstExpr[int], padded_vocab: asc.ConstExpr[int], real_vocab: asc.ConstExpr[int],
                          chunk: asc.ConstExpr[int], groups: asc.ConstExpr[int]):
    logits_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor()
    logits_gm.set_global_buffer(logits)
    out_gm.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, logits_gm)
    scores = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, _GREEDY_TILE)
    ids = asc.LocalTensor(asc.int32, asc.TPosition.VECOUT, _GREEDY_TILE * asc.float32.sizeof(), 8)

    maxima_gm = asc.GlobalTensor()
    maxima_gm.set_global_buffer(maxima)
    local_max = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, _GREEDY_TILE * 4 + 32, 8)
    for task in asc.range(asc.get_block_idx(), batch * groups, asc.get_block_num()):
        row = task // groups
        first = task % groups * chunk
        end = (first + chunk).min(real_vocab)
        best_value = logits_gm.get_value(row * padded_vocab)
        best_index = row * 0
        for column in asc.range(first, end, _GREEDY_TILE):
            count = (end - column).min(_GREEDY_TILE)
            # The padded row contains the extra values needed for a full
            # 32-byte DMA even when real_vocab is not 8-aligned.
            load_count = ((count + 7) // 8) * 8
            asc.data_copy(scores, logits_gm[row * padded_vocab + column:], count=load_count)
            asc.set_flag(asc.HardEvent.MTE2_S)
            asc.wait_flag(asc.HardEvent.MTE2_S)
            for lane in asc.range(count):
                value = scores.get_value(lane)
                if value > best_value:
                    best_value = value
                    best_index = column + lane
            asc.set_flag(asc.HardEvent.S_MTE2)
            asc.wait_flag(asc.HardEvent.S_MTE2)

        # One block owns one complete 32-byte output row, so no scalar GM
        # stores share a cache line with another row's writer.
        asc.duplicate(ids, 0, count=8)
        asc.set_flag(asc.HardEvent.V_S)
        asc.wait_flag(asc.HardEvent.V_S)
        ids.set_value(0, best_index.cast(asc.int32))
        asc.set_flag(asc.HardEvent.S_MTE3)
        asc.wait_flag(asc.HardEvent.S_MTE3)
        asc.data_copy(out_gm[task * 8:], ids, count=8)
        if groups > 1:
            asc.duplicate(local_max, best_value, count=8)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(maxima_gm[task * 8:], local_max, count=8)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _merge_greedy_kernel(maxima: asc.GlobalAddress, indices: asc.GlobalAddress, out: asc.GlobalAddress,
                         batch: asc.ConstExpr[int], groups: asc.ConstExpr[int]):
    values, ids, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    values.set_global_buffer(maxima)
    ids.set_global_buffer(indices)
    output.set_global_buffer(out)
    scores = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, groups * 8)
    tokens = asc.LocalTensor(asc.int32, asc.TPosition.VECIN, groups * 32, groups * 8)
    result = asc.LocalTensor(asc.int32, asc.TPosition.VECOUT, groups * 64, 8)
    for row in asc.range(asc.get_block_idx(), batch, asc.get_block_num()):
        asc.data_copy(scores, values[row * groups * 8:], count=groups * 8)
        asc.data_copy(tokens, ids[row * groups * 8:], count=groups * 8)
        asc.set_flag(asc.HardEvent.MTE2_S)
        asc.wait_flag(asc.HardEvent.MTE2_S)
        best = scores.get_value(0)
        token = tokens.get_value(0)
        for group in asc.range(1, groups):
            value = scores.get_value(group * 8)
            if value > best:
                best = value
                token = tokens.get_value(group * 8)
        asc.duplicate(result, 0, count=8)
        asc.set_flag(asc.HardEvent.V_S)
        asc.wait_flag(asc.HardEvent.V_S)
        result.set_value(0, token)
        asc.set_flag(asc.HardEvent.S_MTE3)
        asc.wait_flag(asc.HardEvent.S_MTE3)
        asc.data_copy(output[row * 8:], result, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY)
def _greedy_tiles_kernel(logits: asc.GlobalAddress, maxima: asc.GlobalAddress, indices: asc.GlobalAddress, vocab: int,
                         tiles: int, width: asc.ConstExpr[int]):
    x, m, ids = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(logits)
    m.set_global_buffer(maxima)
    ids.set_global_buffer(indices)
    job = asc.get_block_idx()
    row, first = job // tiles, job % tiles * width
    count = (vocab - first).min(width)
    raw = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, width)
    clean = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * width, width)
    mask = asc.LocalTensor(asc.uint8, asc.TPosition.VECCALC, 8 * width, width // 8)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 9 * width, width)
    maximum = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 13 * width, 8)
    selected = asc.LocalTensor(asc.int32, asc.TPosition.VECCALC, 13 * width + 32, 8)
    asc.data_copy(raw, x[row * vocab + first:], count=count)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.compare(mask, raw, raw, cmp_mode=asc.CMPMODE.EQ, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(clean, mask, raw, -float('inf'), sel_mode=asc.SelMode.VSEL_TENSOR_SCALAR_MODE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_max(maximum, clean, tmp, count=count)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    value = maximum.get_value(0)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, x)
    best = x.get_value(row * vocab)
    token = row * 0
    if value > best:
        best = value
        asc.compare_scalar(mask, clean, value, cmp_mode=asc.CMPMODE.EQ, count=count)
        asc.set_flag(asc.HardEvent.V_S)
        asc.wait_flag(asc.HardEvent.V_S)
        words = mask.reinterpret_cast(asc.uint64)
        # Visit words in reverse, retaining the first match in the lowest word.
        for i in asc.range(count // 64):
            index = count // 64 - i - 1
            bit = asc.scalar_get_sff_value(words.get_value(index), 1).cast(asc.int32)
            if bit >= 0:
                token = first + index * 64 + bit
    asc.duplicate(maximum, best, count=8)
    asc.duplicate(selected, 0, count=8)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    selected.set_value(0, token.cast(asc.int32))
    asc.set_flag(asc.HardEvent.S_MTE3)
    asc.wait_flag(asc.HardEvent.S_MTE3)
    asc.data_copy(m[job * 8:], maximum, count=8)
    asc.data_copy(ids[job * 8:], selected, count=8)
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


def gather_rows(src: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``src[indices]`` into newly allocated ``[N,H]`` rows.

    Invalid device-side indices produce zero rows.
    """
    source_rows, hidden = _require_rows(src, "src")
    _require(indices, torch.int32, "indices")
    if indices.ndim != 1 or src.device != indices.device:
        raise ValueError("indices must be int32[N] on the source device")
    rows = indices.shape[0]
    out = torch.empty((rows, hidden), dtype=src.dtype, device=src.device)
    if rows:
        launch(_gather_rows_kernel, _cores(rows), src.device, src, indices, out, rows, source_rows, hidden)
    return out


def scatter_rows(src: torch.Tensor, dst: torch.Tensor, src_indices: torch.Tensor,
                 dst_indices: torch.Tensor) -> torch.Tensor:
    """Copy indexed source rows into indexed destination rows in PyASC.

    Destination indices must be unique; valid source and destination indices
    are copied, while out-of-range pairs leave ``dst`` untouched. ``src`` and
    ``dst`` must have distinct storage.
    """
    source_rows, hidden = _require_rows(src, "src")
    destination_rows, dst_hidden = _require_rows(dst, "dst")
    _require(src_indices, torch.int32, "src_indices")
    _require(dst_indices, torch.int32, "dst_indices")
    if src.dtype != dst.dtype or hidden != dst_hidden or src.device != dst.device:
        raise ValueError("src and dst must have matching dtype, H, and device")
    if src_indices.ndim != 1 or dst_indices.ndim != 1 or src_indices.shape != dst_indices.shape:
        raise ValueError("src_indices and dst_indices must have the same shape [N]")
    if src_indices.device != src.device or dst_indices.device != src.device:
        raise ValueError("indices and data must share a device")
    if src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr():
        raise ValueError("src and dst must use distinct storage")
    rows = src_indices.shape[0]
    if rows:
        launch(_scatter_rows_kernel, _cores(rows), src.device, src, dst, src_indices, dst_indices, rows, source_rows,
               destination_rows, hidden)
    return dst


def greedy_logits(logits: torch.Tensor, real_vocab: int, output: torch.Tensor | None = None) -> torch.Tensor:
    """Greedy sample FP32 ``[B,Vpad]`` into int32 ``[B,8]``.

    Only the first ``real_vocab`` columns participate. Ties choose the first
    index; lane 0 contains the ID and lanes 1..7 are zero.
    """
    _require(logits, torch.float32, "logits")
    if logits.ndim != 2 or logits.shape[0] < 1 or logits.shape[1] < 8:
        raise ValueError("logits must have nonempty shape [B,Vpad] with Vpad >= 8")
    batch, padded_vocab = logits.shape
    if padded_vocab % 8 or logits.data_ptr() % 32:
        raise ValueError("logit rows and base address must be 32-byte aligned")
    if not isinstance(real_vocab, int) or not 1 <= real_vocab <= padded_vocab:
        raise ValueError("real_vocab must be in [1,Vpad]")
    if output is None:
        output = torch.empty((batch, 8), dtype=torch.int32, device=logits.device)
    _require(output, torch.int32, "output")
    if output.shape != (batch, 8) or output.device != logits.device or output.data_ptr() % 32:
        raise ValueError("output must be 32-byte aligned int32[B,8] on the logit device")
    if logits.device.type == 'npu' and real_vocab == padded_vocab == 151936:
        width = 8192
        tiles = (real_vocab + width - 1) // width
        maxima = logits.new_empty((batch, tiles, 8))
        indices = torch.empty_like(maxima, dtype=torch.int32)
        launch(_greedy_tiles_kernel, batch * tiles, logits.device, logits, maxima, indices, real_vocab, tiles, width)
        launch(_merge_greedy_kernel, _cores(batch), logits.device, maxima, indices, output, batch, tiles)
        return output
    # Each shard starts from token zero, preserving first-token ties and NaNs.
    # Align shard boundaries so every DMA starts on a complete FP32 block.
    chunk = max(4096, (real_vocab + 32 * _GREEDY_TILE - 1) // (32 * _GREEDY_TILE) * _GREEDY_TILE)
    groups = (real_vocab + chunk - 1) // chunk
    if groups == 1:
        launch(_greedy_logits_kernel, _cores(batch), logits.device, logits, output, logits, batch, padded_vocab,
               real_vocab, chunk, groups)
    else:
        maxima = torch.empty((batch, groups, 8), dtype=logits.dtype, device=logits.device)
        indices = torch.empty_like(maxima, dtype=torch.int32)
        launch(_greedy_logits_kernel, _cores(batch * groups), logits.device, logits, indices, maxima, batch,
               padded_vocab, real_vocab, chunk, groups)
        launch(_merge_greedy_kernel, _cores(batch), logits.device, maxima, indices, output, batch, groups)
    return output
