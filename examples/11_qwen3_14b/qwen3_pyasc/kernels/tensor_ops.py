# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyASC tensor preparation for the Qwen3 example.

Torch supplies allocation and metadata only. All initialization, copies,
reordering and transposition of device data run in PyASC kernels.
"""

from math import prod
from typing import Sequence

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch

_TILE_ELEMENTS = 4096
_CACHELINE_BYTES = 512
_MAX_BLOCKS = 32
_DTYPES = (torch.bfloat16, torch.float32)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _zero_kernel(dst: asc.GlobalAddress, elements: int, tile: asc.ConstExpr[int]):
    dst_gm = asc.GlobalTensor()
    dst_gm.set_global_buffer(dst)
    local = asc.LocalTensor(dst.dtype, asc.TPosition.VECCALC, 0, tile)
    for offset in asc.range(asc.get_block_idx() * tile, elements, asc.get_block_num() * tile):
        count = (elements - offset).min(tile)
        asc.duplicate(local, 0.0, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(dst_gm[offset:], local, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _copy_flat_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, elements: int, tile: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, tile)
    for offset in asc.range(asc.get_block_idx() * tile, elements, asc.get_block_num() * tile):
        count = (elements - offset).min(tile)
        asc.data_copy(local, src_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_MTE3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        asc.data_copy(dst_gm[offset:], local, count=count)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _copy_scalar_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, elements: int):
    """Handle a short/misaligned copy without rounded-up DMA accesses."""
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, src_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)
    for index in asc.range(elements):
        dst_gm.set_value(index, src_gm.get_value(index))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _copy_rows_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, cols: int, src_stride: int,
                      dst_stride: int, src_offset: int, dst_offset: int, tile: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, tile)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        source = src_offset + row * src_stride
        target = dst_offset + row * dst_stride
        for column in asc.range(0, cols, tile):
            count = (cols - column).min(tile)
            asc.data_copy(local, src_gm[source + column:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_MTE3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            asc.data_copy(dst_gm[target + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _copy_rows_scalar_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, cols: int, src_stride: int,
                             dst_stride: int, src_offset: int, dst_offset: int):
    """One-core fallback for row addresses that are not DMA aligned."""
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, src_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)
    for row in asc.range(rows):
        source = src_offset + row * src_stride
        target = dst_offset + row * dst_stride
        for column in asc.range(cols):
            dst_gm.set_value(target + column, src_gm.get_value(source + column))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _transpose_scalar_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, cols: int, lines: int,
                             elements_per_line: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    # Scalar GetValue/SetValue use Data Cache. Invalidate stale input and
    # output lines, then flush output before the next launch observes it.
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, src_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)
    for line in asc.range(asc.get_block_idx(), lines, asc.get_block_num()):
        start = line * elements_per_line
        count = (rows * cols - start).min(elements_per_line)
        for part in asc.range(count):
            target = start + part
            source = (target % rows) * cols + target // rows
            dst_gm.set_value(target, src_gm.get_value(source))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, dst_gm)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _group_rows_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, tokens: int, q_heads: int, head_dim: int,
                       kv_head: int, group: int, pack: asc.ConstExpr[bool], output_rows: int, tile: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, tile)
    for row in asc.range(asc.get_block_idx(), output_rows, asc.get_block_num()):
        group_index = row // tokens
        token = row % tokens
        q_row = token * q_heads + kv_head * group + group_index
        if pack:
            source_row, target_row = q_row, row
        else:
            source_row, target_row = row, q_row
        for column in asc.range(0, head_dim, tile):
            count = (head_dim - column).min(tile)
            if row < group * tokens:
                asc.data_copy(local, src_gm[source_row * head_dim + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                asc.duplicate(local, 0.0, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(dst_gm[target_row * head_dim + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _require_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype not in _DTYPES:
        raise TypeError(f"{name} must be a BF16 or FP32 tensor")
    if value.device.type not in ("cpu", "npu") or not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous on CPU or NPU")


def _cores(units: int) -> int:
    return min(_MAX_BLOCKS, max(1, units))


def _same_storage(src: torch.Tensor, dst: torch.Tensor) -> bool:
    return src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr()


def zeros(shape: Sequence[int], dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    """Allocate and initialize a tensor; its total byte count must be 32-aligned."""
    shape = tuple(shape)
    if not all(isinstance(dim, int) and dim >= 0 for dim in shape):
        raise ValueError("shape must contain nonnegative integer dimensions")
    if dtype not in _DTYPES:
        raise TypeError("zeros supports BF16 and FP32 only")
    device = torch.device(device)
    if device.type not in ("cpu", "npu"):
        raise ValueError("device must be CPU or NPU")
    elements = prod(shape)
    elem_bytes = 2 if dtype == torch.bfloat16 else 4
    if elements * elem_bytes % 32:
        raise ValueError("the tensor's total byte count must be a multiple of 32")
    out = torch.empty(shape, dtype=dtype, device=device)
    if elements:
        launch(_zero_kernel, _cores((elements + _TILE_ELEMENTS - 1) // _TILE_ELEMENTS), device, out, elements,
               _TILE_ELEMENTS)
    return out


def copy_tensor(src: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
    """Copy contiguous BF16/FP32 elements, preserving the caller's dst shape."""
    _require_tensor(src, "src")
    if dst is None:
        dst = torch.empty(src.shape, dtype=src.dtype, device=src.device)
    _require_tensor(dst, "dst")
    if dst.dtype != src.dtype or dst.device != src.device or dst.numel() != src.numel():
        raise ValueError("src and dst must have the same dtype, device and element count")
    if _same_storage(src, dst):
        if src.data_ptr() == dst.data_ptr():
            return dst
        raise ValueError("overlapping src and dst storage is unsupported")
    elements = src.numel()
    if elements:
        if elements * src.element_size() % 32 == 0 and src.data_ptr() % 32 == 0 and dst.data_ptr() % 32 == 0:
            launch(_copy_flat_kernel, _cores((elements + _TILE_ELEMENTS - 1) // _TILE_ELEMENTS), src.device, src, dst,
                   elements, _TILE_ELEMENTS)
        else:
            launch(_copy_scalar_kernel, 1, src.device, src, dst, elements)
    return dst


def copy_rows(src: torch.Tensor, dst: torch.Tensor, rows: int, cols: int, src_stride: int, dst_stride: int,
              src_offset: int = 0, dst_offset: int = 0) -> torch.Tensor:
    """Copy rows using element strides/offsets; each row is 32-byte sized."""
    _require_tensor(src, "src")
    _require_tensor(dst, "dst")
    if src.dtype != dst.dtype or src.device != dst.device:
        raise ValueError("src and dst must have the same dtype and device")
    args = (rows, cols, src_stride, dst_stride, src_offset, dst_offset)
    if not all(isinstance(value, int) and value >= 0 for value in args):
        raise ValueError("row geometry, strides and offsets must be nonnegative integers")
    if cols <= 0 or cols * src.element_size() % 32:
        raise ValueError("cols must be positive and occupy a multiple of 32 bytes")
    if rows > 1 and dst_stride < cols:
        raise ValueError("destination rows must not overlap")
    if rows == 0:
        return dst
    if src_offset + (rows - 1) * src_stride + cols > src.numel():
        raise ValueError("source rows exceed src storage")
    if dst_offset + (rows - 1) * dst_stride + cols > dst.numel():
        raise ValueError("destination rows exceed dst storage")
    if _same_storage(src, dst):
        raise ValueError("copy_rows requires distinct source and destination storage")
    elem_bytes = src.element_size()
    dma_aligned = (src.data_ptr() + src_offset * elem_bytes) % 32 == 0
    dma_aligned &= (dst.data_ptr() + dst_offset * elem_bytes) % 32 == 0
    dma_aligned &= src_stride * elem_bytes % 32 == 0
    dma_aligned &= dst_stride * elem_bytes % 32 == 0
    if dma_aligned:
        launch(_copy_rows_kernel, _cores(rows), src.device, src, dst, rows, cols, src_stride, dst_stride, src_offset,
               dst_offset, _TILE_ELEMENTS)
    else:
        launch(_copy_rows_scalar_kernel, 1, src.device, src, dst, rows, cols, src_stride, dst_stride, src_offset,
               dst_offset)
    return dst


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _pad_rows_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, padded_rows: int, cols: int,
                     tile: asc.ConstExpr[int]):
    src_gm, dst_gm = asc.GlobalTensor(), asc.GlobalTensor()
    src_gm.set_global_buffer(src)
    dst_gm.set_global_buffer(dst)
    local = asc.LocalTensor(src.dtype, asc.TPosition.VECCALC, 0, tile)
    for row in asc.range(asc.get_block_idx(), padded_rows, asc.get_block_num()):
        for column in asc.range(0, cols, tile):
            count = (cols - column).min(tile)
            if row < rows:
                asc.data_copy(local, src_gm[row * cols + column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            else:
                asc.duplicate(local, 0.0, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(dst_gm[row * cols + column:], local, count=count)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def pad_rows(x: torch.Tensor, padded_m: int) -> torch.Tensor:
    """Return [padded_m,K], with the extra rows initialized to zero in PyASC."""
    _require_tensor(x, "x")
    if x.ndim != 2 or x.shape[1] <= 0 or not isinstance(padded_m, int) or padded_m < x.shape[0]:
        raise ValueError("require x[M,K] and padded_m >= M")
    if x.shape[1] * x.element_size() % 32:
        raise ValueError("each row must occupy a multiple of 32 bytes")
    out = torch.empty((padded_m, x.shape[1]), dtype=x.dtype, device=x.device)
    if padded_m == 0:
        return out
    if x.data_ptr() % 32 == 0 and out.data_ptr() % 32 == 0:
        launch(_pad_rows_kernel, _cores(padded_m), x.device, x, out, x.shape[0], padded_m, x.shape[1], _TILE_ELEMENTS)
    else:
        # Preserve the scalar-copy fallback for contiguous but unaligned views.
        out = zeros((padded_m, x.shape[1]), x.dtype, x.device)
        copy_rows(x, out, x.shape[0], x.shape[1], x.shape[1], x.shape[1])
    return out


def concat_flat(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate flattened contiguous parts using PyASC copies."""
    parts = tuple(parts)
    if not parts:
        raise ValueError("parts must be nonempty")
    first = parts[0]
    _require_tensor(first, "parts[0]")
    for index, part in enumerate(parts[1:], 1):
        _require_tensor(part, f"parts[{index}]")
        if part.dtype != first.dtype or part.device != first.device:
            raise ValueError("all parts must have the same dtype and device")
    total = sum(part.numel() for part in parts)
    out = torch.empty((total, ), dtype=first.dtype, device=first.device)
    offset = 0
    for part in parts:
        count = part.numel()
        if count:
            copy_tensor(part, out.narrow(0, offset, count))
        offset += count
    return out


def transpose_2d(src: torch.Tensor) -> torch.Tensor:
    """Transpose contiguous [M,N] into [N,M], with 512-byte output ownership."""
    _require_tensor(src, "src")
    if src.ndim != 2 or src.shape[0] <= 0 or src.shape[1] <= 0:
        raise ValueError("src must have shape [M,N] with positive dimensions")
    rows, cols = src.shape
    if rows % 16 or cols % 16:
        raise ValueError("both transpose dimensions must be multiples of 16")
    dst = torch.empty((cols, rows), dtype=src.dtype, device=src.device)
    elements_per_line = _CACHELINE_BYTES // src.element_size()
    lines = (src.numel() + elements_per_line - 1) // elements_per_line
    # If the allocator did not provide a 512-byte base, one core owns all
    # lines so no physical cacheline can be shared between cores.
    blocks = _cores(lines) if dst.data_ptr() % _CACHELINE_BYTES == 0 else 1
    launch(_transpose_scalar_kernel, blocks, src.device, src, dst, rows, cols, lines, elements_per_line)
    return dst


def _check_group_shape(value: torch.Tensor, group: int, kv_head: int) -> tuple[int, int, int]:
    _require_tensor(value, "q/out")
    if value.ndim != 3 or min(value.shape) <= 0:
        raise ValueError("q/out must have shape [T,QH,D] with positive dimensions")
    tokens, q_heads, head_dim = value.shape
    if not isinstance(group, int) or group <= 0 or q_heads % group:
        raise ValueError("group must divide QH")
    if not isinstance(kv_head, int) or not 0 <= kv_head < q_heads // group:
        raise ValueError("kv_head is outside the KV group range")
    if head_dim * value.element_size() % 32:
        raise ValueError("each head row must occupy a multiple of 32 bytes")
    return tokens, q_heads, head_dim


def pack_q_group(q: torch.Tensor, kv_head: int, group: int, *, pad_to: int = 1, out=None) -> torch.Tensor:
    """Gather q[T,QH,D] into [group*T,D] in (group_index, token) order."""
    tokens, q_heads, head_dim = _check_group_shape(q, group, kv_head)
    if type(pad_to) is not int or pad_to < 1:
        raise ValueError('pad_to must be a positive integer')
    rows = (group * tokens + pad_to - 1) // pad_to * pad_to
    if out is None:
        out = torch.empty((rows, head_dim), dtype=q.dtype, device=q.device)
    if out.shape != (rows, head_dim) or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError("group output has invalid shape, dtype, device or stride")
    launch(_group_rows_kernel, _cores(rows), q.device, q, out, tokens, q_heads, head_dim, kv_head, group, True, rows,
           _TILE_ELEMENTS)
    return out


def scatter_q_group(grouped: torch.Tensor, out: torch.Tensor, kv_head: int, group: int) -> torch.Tensor:
    """Write one KV group's [group*T,D] rows into out[T,QH,D]."""
    tokens, q_heads, head_dim = _check_group_shape(out, group, kv_head)
    _require_tensor(grouped, "grouped")
    if grouped.shape != (group * tokens, head_dim):
        raise ValueError("grouped must have shape [group*T,D]")
    if grouped.dtype != out.dtype or grouped.device != out.device:
        raise ValueError("grouped and out must have the same dtype and device")
    if _same_storage(grouped, out):
        raise ValueError("grouped and out must use distinct storage")
    launch(_group_rows_kernel, _cores(group * tokens), out.device, grouped, out, tokens, q_heads, head_dim, kv_head,
           group, False, group * tokens, _TILE_ELEMENTS)
    return out
