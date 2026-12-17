# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Maintain four-token QSA compression groups in each request's logical token order."""

from bisect import bisect_left

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from .rotary import index_heads


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _join_index(prefix: asc.GlobalAddress, keys: asc.GlobalAddress, prior: asc.GlobalAddress, pos: asc.GlobalAddress,
                joined: asc.GlobalAddress, coords: asc.GlobalAddress, pending: int, length: int, start: int,
                old_batch: int, old_row: int, new_batch: int, new_row: int, old_axis: int, old_col: int, axis: int,
                col: int, first: int, positions: asc.ConstExpr[bool], cached_positions: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    batch, i = row // length, row % length
    old, new, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    old.set_global_buffer(prefix + batch * old_batch)
    new.set_global_buffer(keys + batch * new_batch)
    dst.set_global_buffer(joined + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (288 B): key (128 bf16 = 256 B) + 3-axis int64 MRoPE coords at i64[32:] (32 B).
    pipe.init_buffer(buf, 288)
    key = buf.get(asc.bfloat16)
    if i < pending:
        asc.data_copy(key, old[i * old_row:], count=128)
    else:
        asc.data_copy(key, new[(i - pending) * new_row:], count=128)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(dst, key, count=128)
    if positions:
        source, cached, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        source.set_global_buffer(pos)
        if cached_positions:
            cached.set_global_buffer(prior)
        out.set_global_buffer(coords + i * 3)
        values = buf.get(asc.int64)[32:]
        for dim in asc.static_range(3):
            if i < pending:
                if cached_positions:
                    values.set_value(dim, cached.get_value(dim * old_axis + i * old_col))
                else:
                    values.set_value(dim, (start - pending + i).cast(asc.int64))
            else:
                values.set_value(dim, source.get_value(dim * axis + (i - pending) * col).cast(asc.int64))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(out, values, asc.DataCopyExtParams(1, 24, 0, 0, 0))


def join_index_rows(prefix, keys, positions=None, prior=None, start=0):
    """Join a partial compression group and strided new rows, preserving the three RoPE axes."""
    batch, pending, _ = prefix.shape
    length = pending + keys.size(1)
    result = keys.new_empty((batch, length, 128))
    coords = None if positions is None else positions.new_empty((length, 3), dtype=torch.int64)
    if positions is not None and (batch != 1 or positions.size(0) not in (1, 3)
                                  or positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected one packed request with one or three integer position axes")
    inputs = (prefix, keys, keys if prior is None else prior, keys if positions is None else positions, result,
              result if coords is None else coords)
    strides = (*prefix.stride()[:2], *keys.stride()[:2], *(prior.stride() if prior is not None else (0, 0)),
               *(positions.expand(3, -1).stride() if positions is not None else (0, 0)))
    for first in range(0, batch * length, 65535):
        launch(_join_index, min(65535, batch * length - first), inputs, (positions is not None, prior is not None),
               dimensions=(pending, length, start, *strides, first))
    return result, None if coords is None else coords.T


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _store(x: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress, raw: asc.GlobalAddress,
           phases: asc.GlobalAddress, before: int, length: int, first_group: int, groups: int, capacity: int,
           x_batch: int, x_row: int, angle_batch: int, angle_row: int, first: int):
    job = first + asc.get_block_idx()
    batch, group = job // groups, first_group + job % groups
    inp, c, s, key_store, phase_store = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    inp.set_global_buffer(x + batch * x_batch)
    c.set_global_buffer(cos + batch * angle_batch)
    s.set_global_buffer(sin + batch * angle_batch)
    key_store.set_global_buffer(raw + (batch * capacity + group) * 512)
    phase_store.set_global_buffer(phases + (batch * capacity + group) * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (1280 B): 4-token raw key group (4x128 = 512 bf16 = 1024 B) + cos/sin phases (128 bf16 = 256 B).
    pipe.init_buffer(buf, 1280)
    data = buf.get(asc.bfloat16)
    phases_local = data[512:]
    offset = group * 4 - before
    for slot in asc.static_range(4):
        pos = offset + slot
        if pos >= 0:
            if pos < length:
                asc.data_copy(data[slot * 128:], inp[pos * x_row:], count=128)
            else:
                asc.duplicate(data[slot * 128:].reinterpret_cast(asc.int32), 0, count=64)
    if offset >= 0:
        asc.data_copy(phases_local, c[offset * angle_row:], count=64)
        asc.data_copy(phases_local[64:], s[offset * angle_row:], count=64)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    skip = (0 - offset).max(0)
    asc.data_copy(key_store[skip * 128:], data[skip * 128:], count=(4 - skip) * 128)
    if offset >= 0:
        asc.data_copy(phase_store, phases_local, count=128)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _clear_bank(bank: asc.GlobalAddress, elements: int):
    dest = asc.GlobalTensor()
    dest.set_global_buffer(bank)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B): 2048-fp32 zero tile reused across strided bank clear.
    pipe.init_buffer(buf, 8192)
    zeros = buf.get(asc.float32)
    asc.duplicate(zeros, 0.0, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    for tile in asc.range(asc.get_block_idx(), elements.ceildiv(2048), asc.get_block_num()):
        start = tile * 2048
        asc.data_copy(dest[start:], zeros, count=(elements - start).min(2048))


def append_groups(indexer, keys, cos, sin, cache, total):
    batch, length, _ = keys.shape
    capacity = (cache.pyasc_kv_capacity + 3) // 4
    padding = getattr(cache, "pyasc_index_padding", None)
    layout = getattr(cache, "pyasc_mask_layout", None)
    buffers = cache.pyasc_index_buffers.get(indexer.layer_idx)
    if buffers is None:
        if total != length:
            return None
        raw = keys.new_empty((batch, capacity, 4, 128))
        phases = keys.new_empty((batch, capacity, 128))
        bank = keys.new_empty((batch, capacity, 128), dtype=torch.float32)
        if padding is not None or layout is not None:
            launch(_clear_bank, min(56, (bank.numel() + 2047) // 2048), (bank, ), (), dimensions=(bank.numel(), ))
        buffers = raw, phases, bank
        cache.pyasc_index_buffers[indexer.layer_idx] = buffers
    raw, phases, bank = buffers
    cos, sin = cos.expand(batch, length, 64), sin.expand(batch, length, 64)
    if cos.stride() != sin.stride() or cos.stride(-1) != 1:
        cos, sin = cos.contiguous(), sin.contiguous()
    if keys.stride(-1) != 1:
        keys = keys.contiguous()
    if layout is not None:
        before = total - length
        for row, positions in enumerate(layout.positions):
            first, end = bisect_left(positions, before), bisect_left(positions, total)
            if end == first:
                continue
            r = slice(row, row + 1)
            if positions[end - 1] - positions[first] + 1 == end - first:
                valid = slice(positions[first] - before, positions[end - 1] - before + 1)
                parts = keys[r, valid], cos[r, valid], sin[r, valid]
            else:
                packed = keys.new_empty((1, end - first, 256))
                launch(_compact_keys, end - first, (keys[r], cos[r], sin[r], layout.indices[row][first:end], packed),
                       (), dimensions=(before, keys.stride(1), cos.stride(1)))
                parts = packed.split((128, 64, 64), dim=-1)
            _write_groups(indexer, *parts, raw[r], phases[r], bank[r], end)
    elif padding is None:
        _write_groups(indexer, keys, cos, sin, raw, phases, bank, total)
    else:
        before = total - length
        for row, pad in enumerate(padding):
            skip = max(0, pad - before)
            if skip < length:
                r = slice(row, row + 1)
                _write_groups(indexer, keys[r, skip:], cos[r, skip:], sin[r, skip:], raw[r], phases[r], bank[r],
                              total - pad)
    return bank[:, :(total + 3) // 4]


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _compact_keys(keys: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress, positions: asc.GlobalAddress,
                  dest: asc.GlobalAddress, before: int, key_stride: int, angle_stride: int):
    job = asc.get_block_idx()
    idx = asc.GlobalTensor()
    idx.set_global_buffer(positions)
    token = idx.get_value(job) - before
    k, c, s, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    k.set_global_buffer(keys + token * key_stride)
    c.set_global_buffer(cos + token * angle_stride)
    s.set_global_buffer(sin + token * angle_stride)
    out.set_global_buffer(dest + job * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (512 B): 128-bf16 key + 64-bf16 cos + 64-bf16 sin = 256 bf16.
    pipe.init_buffer(buf, 512)
    raw = buf.get(asc.bfloat16)
    asc.data_copy(raw, k, count=128)
    asc.data_copy(raw[128:], c, count=64)
    asc.data_copy(raw[192:], s, count=64)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, raw, count=256)


def _write_groups(indexer, keys, cos, sin, raw, phases, bank, total):
    batch, length = keys.shape[:2]
    capacity = raw.size(1)
    first, end = (total - length) // 4, (total + 3) // 4
    groups = end - first
    jobs = batch * groups
    for start in range(0, jobs, 65535):
        launch(
            _store, min(jobs - start, 65535), (keys, cos, sin, raw, phases), (),
            dimensions=(total - length, length, first, groups, capacity, keys.stride(0), keys.stride(1), cos.stride(0),
                        cos.stride(1), start))
    angles = phases[:, first:end]
    index_heads(raw[:, first:end], angles[..., :64], angles[..., 64:], indexer.k_layernorm.pyasc_scale,
                indexer.k_layernorm.eps, pool=True, output=bank[:, first:end, None])
