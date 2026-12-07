# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Runner-owned Qwen scratch for prepared decode and prefill."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import prod

import torch

_active = ContextVar('qwen_decode_buffer_arena', default=None)
_layer = ContextVar('qwen_decode_buffer_layer', default=0)


class DecodeBufferArena:
    """Reuse stage scratch; carry has two slots to preserve input ownership."""

    def __init__(self, max_bytes=64 * 1024 * 1024, capacities=None, reuse_shapes=False):
        self.buffers = {}
        self.bytes = 0
        self.max_bytes = max_bytes
        self.capacities = capacities or {}
        self.reuse_shapes = reuse_shapes
        self.largest = {}

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def empty(self, name, shape, dtype, device):
        shape = tuple(shape)
        elements = prod(shape)
        capacity = self.capacities.get(name)
        if capacity is not None and elements > capacity:
            raise MemoryError(f'Prepared scratch {name} exceeds its reserved capacity')
        storage_shape = shape if capacity is None else (capacity, )
        device = torch.device(device)
        role = (name, dtype, device)
        if self.reuse_shapes and capacity is None:
            existing = self.largest.get(role)
            if existing is not None and existing.numel() >= elements:
                return existing.view(-1)[:elements].view(shape)
        key = (name, storage_shape, dtype, device)
        result = self.buffers.get(key)
        if result is None:
            size = torch.empty((), dtype=dtype).element_size() * prod(storage_shape)
            if self.bytes + size > self.max_bytes:
                raise MemoryError('Prepared decode scratch exceeds its bounded arena')
            result = torch.empty(storage_shape, dtype=dtype, device=device)
            self.buffers[key] = result
            self.bytes += size
            if self.reuse_shapes and capacity is None:
                self.largest[role] = result
        return result if capacity is None else result[:elements].view(shape)

    def clear(self):
        self.buffers.clear()
        self.largest.clear()
        self.bytes = 0


def create_prefill_arena(runner, token_count, windows, *, decode_rows=0):
    """Reserve scratch shared by consecutive windows of one Qwen prompt plan."""
    if getattr(runner, 'numerics', 'native') != 'hf' or token_count <= 128:
        return DecodeBufferArena(max_bytes=128 * 1024**2)

    from qwen3_pyasc.kernels.attention.hf_paged_attention import attention_core_groups, query_partition_count
    from qwen3_pyasc.model.scheduling import hf_attention_segments

    last_position = max(max(window.positions) for window in windows)
    width = (last_position // 512 + 1) * 512
    counts = {count for window in windows for _, _, count, _ in window.sequences}
    counts.update(count for window in windows
                  for _, _, count, _ in hf_attention_segments(window.sequences[decode_rows:]))
    key_rows = score_rows = 0
    for count in counts:
        parts = query_partition_count(count)
        cores, shared = attention_core_groups(decode_rows if count == 1 and decode_rows else 1, parts)
        key_rows = max(key_rows, cores // shared * 128)
        padded_rows = (5 * (count // parts) + 15) // 16 * 16
        score_rows = max(score_rows, 8 * parts * padded_rows)

    capacities = {
        ('hf_attention', 'keys'): width * key_rows,
        ('hf_attention', 'values'): width * key_rows,
        ('hf_attention', 'scores'): width * score_rows,
        ('hf_attention', 'probs'): width * score_rows,
    }
    group_rows = max(len(window.positions) for window in windows)
    if getattr(runner.weights.layers[0], 'gate_up', None) is not None:
        capacities[('linear_nz', 'gate_up')] = group_rows * 2 * runner.config.intermediate_size
    limit = 384 * 1024**2 + max(0, group_rows - 1024) * 256 * 1024
    return DecodeBufferArena(max_bytes=limit, capacities=capacities, reuse_shapes=True)


@contextmanager
def decode_layer(index):
    token = _layer.set(index)
    try:
        yield
    finally:
        _layer.reset(token)


def decode_empty(name, shape, *, dtype, device, carry=False):
    arena = _active.get()
    if arena is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if carry:
        name = (name, _layer.get() % 2)
    return arena.empty(name, shape, dtype, device)
