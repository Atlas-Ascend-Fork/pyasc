# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Replay the fixed-shape feed-forward half of a cached Qwen4 decoder layer."""

from functools import lru_cache
from threading import Lock

import asc
import torch
from asc.runtime import config

from .launch import launch
from ..linear.routed_projection import retain_cube_buffers


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _stage(base: asc.GlobalAddress, update: asc.GlobalAddress, gate: asc.GlobalAddress, static_base: asc.GlobalAddress,
           static_update: asc.GlobalAddress, static_gate: asc.GlobalAddress, slots: asc.GlobalAddress,
           static_slots: asc.GlobalAddress, slot_stride: int, slot_bytes: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    row, stripe = job // 4, job % 4
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(base + job * 2048)
    dst.set_global_buffer(static_base + job * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8288 if slot_bytes else 8224)
    data = buf.get(asc.bfloat16)
    asc.data_copy(data, src, count=2048)
    if stripe == 0:
        u, g, su, sg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        u.set_global_buffer(update + row * 2048)
        g.set_global_buffer(gate + row * 4)
        su.set_global_buffer(static_update + row * 2048)
        sg.set_global_buffer(static_gate + row * 4)
        asc.data_copy(data[2048:], u, count=2048)
        asc.data_copy_pad(data[4096:], g, asc.DataCopyExtParams(1, 8, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(su, data[2048:], count=2048)
        asc.data_copy_pad(sg, data[4096:], asc.DataCopyExtParams(1, 8, 0, 0, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(dst, data, count=2048)
    if slot_bytes:
        if job == 0:
            inp, out = asc.GlobalTensor(), asc.GlobalTensor()
            inp.set_global_buffer(slots)
            out.set_global_buffer(static_slots)
            indices = buf.get(asc.int64 if slot_bytes == 8 else asc.int32)[8224 // slot_bytes:]
            rows = asc.get_block_num() // 4
            for i in asc.range(rows):
                indices.set_value(i, inp.get_value(i * slot_stride))
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(out, indices, asc.DataCopyExtParams(1, rows * slot_bytes, 0, 0, 0))


@lru_cache(maxsize=4)
def _capture_stream(device):
    return torch.npu.Stream(device=device)


_capture_lock = Lock()


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _stage_state(hidden: asc.GlobalAddress, conv: asc.GlobalAddress, state: asc.GlobalAddress,
                 dest_hidden: asc.GlobalAddress, dest_conv: asc.GlobalAddress, dest_state: asc.GlobalAddress,
                 counter: asc.GlobalAddress, entering: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    c, s, dc, ds = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    c.set_global_buffer(conv + job * 256)
    s.set_global_buffer(state + job * 4096)
    dc.set_global_buffer(dest_conv + job * 256)
    ds.set_global_buffer(dest_state + job * 4096)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 17056)
    raw = buf.get(asc.float32)
    values = buf.get(asc.bfloat16)[8192:]
    asc.data_copy(raw, s, count=4096)
    asc.data_copy(values, c, count=256)
    if entering:
        h, dh = asc.GlobalTensor(), asc.GlobalTensor()
        h.set_global_buffer(hidden + job * 64)
        dh.set_global_buffer(dest_hidden + job * 64)
        asc.data_copy(values[256:], h, count=64)
    else:
        if job == 0:
            length = asc.GlobalTensor()
            length.set_global_buffer(counter)
            count = buf.get(asc.int64)[2128:]
            asc.data_copy_pad(count, length, asc.DataCopyExtParams(1, 8, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int64))
            asc.set_flag(asc.HardEvent.MTE2_S, 0)
            asc.wait_flag(asc.HardEvent.MTE2_S, 0)
            count.set_value(0, count.get_value(0) + 1)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(length, count, asc.DataCopyExtParams(1, 8, 0, 0, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(ds, raw, count=4096)
    asc.data_copy(dc, values, count=256)
    if entering:
        asc.data_copy(dh, values[256:], count=64)


def replay_linear(layer, forward, hidden, conv, state, counter):
    caller = torch.npu.current_stream(hidden.device)
    key = (caller.stream_id, hidden.size(0))
    entries = getattr(layer, "pyasc_linear_graphs", None)
    if entries is None:
        entries = layer.pyasc_linear_graphs = {}
    entry = entries.get(key)
    inputs = (hidden, conv, state)
    count = counter.view(1)
    blocks = hidden.size(0) * 128
    if entry is None:
        with _capture_lock:
            stream = _capture_stream(hidden.device)
            static = tuple(torch.empty_like(t) for t in inputs)
            launch(_stage_state, blocks, (*inputs, *static, count), (True, ))
            stream.wait_stream(caller)
            with torch.npu.stream(stream):
                forward(layer, *static)
            graph = torch.npu.NPUGraph()
            with retain_cube_buffers() as buffers, torch.npu.graph(graph, stream=stream,
                                                                   capture_error_mode="thread_local"):
                result = forward(layer, *static)
            entry = entries[key] = (graph, static, result, buffers)
    graph, static, result, _ = entry
    # Staging preserves independent state even if two generation requests interleave on this stream.
    launch(_stage_state, blocks, (*inputs, *static, count), (True, ))
    graph.replay()
    launch(_stage_state, blocks, (*static, *inputs, count), (False, ))
    return result


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _copy_pages(cache: asc.GlobalAddress, slots: asc.GlobalAddress, backup: asc.GlobalAddress, rows: int, width: int,
                first: int, page_pitch: asc.ConstExpr[int], row_pitch: asc.ConstExpr[int], wide: asc.ConstExpr[bool],
                restore: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    tiles = width.ceildiv(2048)
    sample, row, col = job // (rows * tiles), job // tiles % rows, job % tiles * 2048
    indices, page, saved = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    indices.set_global_buffer(slots)
    slot = indices.get_value(sample).cast(asc.int32)
    addr = cache
    for _ in asc.static_range(16):
        addr = addr + slot * (page_pitch // 16)
    page.set_global_buffer(addr + slot * (page_pitch % 16) + row * row_pitch + col)
    saved.set_global_buffer(backup + (sample * rows + row) * width + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8192 if wide else 4096)
    dtype = asc.float32 if wide else asc.bfloat16
    data = buf.get(dtype)
    transfer = asc.DataCopyExtParams(1, (width - col).min(2048) * (4 if wide else 2), 0, 0, 0)
    if restore:
        asc.data_copy_pad(data, saved, transfer, asc.DataCopyPadExtParams(dtype=dtype))
    else:
        asc.data_copy_pad(data, page, transfer, asc.DataCopyPadExtParams(dtype=dtype))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    if restore:
        asc.data_copy_pad(page, data, transfer)
    else:
        asc.data_copy_pad(saved, data, transfer)


def copy_state_pages(cache, slots, backup=None):
    rows = cache.size(1)
    width = cache[0, 0].numel()
    if (cache.dtype not in (torch.float32, torch.bfloat16) or not cache[0, 0].is_contiguous() or slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64) or not slots.is_contiguous()
            or slots.device != cache.device):
        raise ValueError("Expected contiguous slots and BF16 or FP32 Qwen4 cache rows")
    restore = backup is not None
    if not restore:
        backup = cache.new_empty((len(slots), rows, width))
    elif (backup.shape != (len(slots), rows, width) or not backup.is_contiguous() or backup.dtype != cache.dtype
          or backup.device != cache.device):
        raise ValueError("Unexpected Qwen4 graph state backup")
    jobs = len(slots) * rows * ((width + 2047) // 2048)
    for first in range(0, jobs, 65535):
        launch(_copy_pages, min(jobs - first, 65535), (cache, slots, backup),
               (cache.stride(0), cache.stride(1), cache.dtype == torch.float32, restore),
               dimensions=(rows, width, first))
    return backup


def replay_tail(layer, forward, base, update, gates, *, slots=None, state_pages=()):
    # Each entry is private to a generation stream. The following decoder layer
    # consumes the captured output before this layer reuses its static buffers.
    caller = torch.npu.current_stream(base.device)
    key = (caller.stream_id, base.size(0), None if slots is None else slots.dtype,
           tuple(p.data_ptr() for p in state_pages))
    entries = getattr(layer, "pyasc_decode_graphs", None)
    if entries is None:
        entries = layer.pyasc_decode_graphs = {}
    entry = entries.get(key)
    inputs = (base, update, gates)
    if entry is None:
        static = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in inputs)
        if slots is not None:
            static += (slots.new_empty(len(slots)), )
    else:
        static = entry[1]
    src, dst = (gates, static[2]) if slots is None else (slots, static[3])
    launch(_stage,
           base.size(0) * 4, (*inputs, *static[:3], src, dst), (0 if slots is None else slots.element_size(), ),
           dimensions=(src.stride(0), ))
    if entry is None:
        with _capture_lock:
            stream = _capture_stream(base.device)
            # The first warmup writes recurrent pages. Preserve the live requests'
            # state across capture so the following replay advances them exactly once.
            saved = [copy_state_pages(page, static[3]) for page in state_pages]
            stream.wait_stream(caller)
            try:
                with torch.npu.stream(stream):
                    forward(layer, *static)
                graph = torch.npu.NPUGraph()
                with retain_cube_buffers() as buffers, torch.npu.graph(graph, stream=stream,
                                                                       capture_error_mode="thread_local"):
                    result = forward(layer, *static)
            finally:
                caller.wait_stream(stream)
                for page, original in zip(state_pages, saved, strict=True):
                    copy_state_pages(page, static[3], original)
            entry = entries[key] = (graph, static, result, buffers)
    entry[0].replay()
    return entry[2]
