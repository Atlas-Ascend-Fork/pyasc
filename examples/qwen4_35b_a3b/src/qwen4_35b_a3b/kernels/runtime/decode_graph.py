# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
           static_update: asc.GlobalAddress, static_gate: asc.GlobalAddress, s0: asc.GlobalAddress,
           s1: asc.GlobalAddress, s2: asc.GlobalAddress, static_slots: asc.GlobalAddress, actual_rows: int,
           stride0: int, stride1: int, stride2: int, update_width: asc.ConstExpr[int], slot_bytes: asc.ConstExpr[int],
           num_slots: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    row, stripe = job // 4, job % 4
    dst = asc.GlobalTensor()
    dst.set_global_buffer(static_base + job * 2048)
    # UB layout: 2048-bf16 stream slice + optional update_width + 16-aligned 4-gate bf16 + 1024 B/slot metadata.
    meta_bytes = (2048 + update_width + (16 if update_width else 0)) * 2
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, meta_bytes + (1024 * num_slots if num_slots else 0))
    data = buf.get(asc.bfloat16)
    if row < actual_rows:
        src = asc.GlobalTensor()
        src.set_global_buffer(base + job * 2048)
        asc.data_copy(data, src, count=2048)
        if update_width:
            if stripe == 0:
                u, g, su, sg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
                u.set_global_buffer(update + row * update_width)
                g.set_global_buffer(gate + row * 4)
                su.set_global_buffer(static_update + row * update_width)
                sg.set_global_buffer(static_gate + row * 4)
                asc.data_copy(data[2048:], u, count=update_width)
                asc.data_copy_pad(data[2048 + update_width:], g, asc.DataCopyExtParams(1, 8, 0, 0, 0),
                                  asc.DataCopyPadExtParams(dtype=asc.bfloat16))
                asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
                asc.data_copy(su, data[2048:], count=update_width)
                asc.data_copy_pad(sg, data[2048 + update_width:], asc.DataCopyExtParams(1, 8, 0, 0, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dst, data, count=2048)
    else:
        asc.duplicate(data.reinterpret_cast(asc.int32), 0, count=meta_bytes // 4)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dst, data, count=2048)
        if update_width:
            if stripe == 0:
                su, sg = asc.GlobalTensor(), asc.GlobalTensor()
                su.set_global_buffer(static_update + row * update_width)
                sg.set_global_buffer(static_gate + row * 4)
                asc.data_copy(su, data[2048:], count=update_width)
                asc.data_copy_pad(sg, data[2048 + update_width:], asc.DataCopyExtParams(1, 8, 0, 0, 0))
    if num_slots:
        if job == 0:
            rows = asc.get_block_num() // 4
            slot_type = asc.int64 if slot_bytes == 8 else asc.int32
            slot_step = 1024 // slot_bytes
            base_off = meta_bytes // slot_bytes
            inp0, inp1, inp2, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
            inp0.set_global_buffer(s0)
            if num_slots >= 2:
                inp1.set_global_buffer(s1)
            if num_slots >= 3:
                inp2.set_global_buffer(s2)
            idx0 = buf.get(slot_type)[base_off:]
            for i in asc.range(rows):
                if i < actual_rows:
                    idx0.set_value(i, inp0.get_value(i * stride0))
                else:
                    idx0.set_value(i, (i * 0 - 1).cast(slot_type))
            if num_slots >= 2:
                idx1 = buf.get(slot_type)[base_off + slot_step:]
                for i in asc.range(rows):
                    if i < actual_rows:
                        idx1.set_value(i, inp1.get_value(i * stride1))
                    else:
                        idx1.set_value(i, (i * 0 - 1).cast(slot_type))
            if num_slots >= 3:
                idx2 = buf.get(slot_type)[base_off + 2 * slot_step:]
                for i in asc.range(rows):
                    if i < actual_rows:
                        idx2.set_value(i, inp2.get_value(i * stride2))
                    else:
                        idx2.set_value(i, (i * 0 - 1).cast(slot_type))
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            out.set_global_buffer(static_slots)
            asc.data_copy_pad(out, idx0, asc.DataCopyExtParams(1, rows * slot_bytes, 0, 0, 0))
            if num_slots >= 2:
                out.set_global_buffer(static_slots + rows)
                asc.data_copy_pad(out,
                                  buf.get(slot_type)[base_off + slot_step:],
                                  asc.DataCopyExtParams(1, rows * slot_bytes, 0, 0, 0))
            if num_slots >= 3:
                out.set_global_buffer(static_slots + 2 * rows)
                asc.data_copy_pad(out,
                                  buf.get(slot_type)[base_off + 2 * slot_step:],
                                  asc.DataCopyExtParams(1, rows * slot_bytes, 0, 0, 0))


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
    # UB layout (17056 B): fp32 raw state stripe (4096 = 16384 B) + bf16[8192:] conv(256) + hidden(64) + i64 counter.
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
    # UB layout (8192 B for fp32, 4096 B for bf16): 2048-elem page backup/restore tile.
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


_GRAPH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def _graph_bucket(rows):
    for bucket in _GRAPH_BUCKETS:
        if rows <= bucket:
            return bucket
    return rows


def replay_tail(layer, forward, base, update=None, gates=None, *, slots=None, state_pages=(), bucketed=False):
    # Each entry is private to a generation stream. The following decoder layer
    # consumes the captured output before this layer reuses its static buffers.
    # When bucketed=True, pad intermediate batch sizes up to a small bucket set to
    # avoid multi-second cold graph captures on staggered concurrent requests.
    actual = base.size(0)
    bucket = _graph_bucket(actual) if bucketed else actual
    has_update = update is not None
    update_width = update.size(-1) if has_update else 0
    multi_slots = isinstance(slots, tuple)
    slot_list = slots if multi_slots else (() if slots is None else (slots, ))
    num_slots = len(slot_list)
    slot_dtype = None if not num_slots else slot_list[0].dtype
    caller = torch.npu.current_stream(base.device)
    key = (forward, caller.stream_id, bucket, update_width, slot_dtype, num_slots,
           tuple(p.data_ptr() for p in state_pages))
    entries = getattr(layer, "pyasc_decode_graphs", None)
    if entries is None:
        entries = layer.pyasc_decode_graphs = {}
    entry = entries.get(key)
    inputs = (base, update, gates) if has_update else (base, )
    if entry is None:
        static = tuple(t.new_empty((bucket, *t.shape[1:])) for t in inputs)
        if multi_slots:
            static += (slot_list[0].new_empty((num_slots, bucket)), )
        elif num_slots == 1:
            static += (slot_list[0].new_empty(bucket), )
    else:
        static = entry[1]
    static_slots = None if not num_slots else static[-1]
    stage_in = (base, update, gates) if has_update else (base, base, base)
    stage_st = static[:3] if has_update else (static[0], static[0], static[0])
    s0 = stage_in[2] if num_slots == 0 else slot_list[0]
    s1 = s0 if num_slots < 2 else slot_list[1]
    s2 = s0 if num_slots < 3 else slot_list[2]
    dst = stage_st[2] if not num_slots else static_slots
    launch(_stage, bucket * 4, (*stage_in, *stage_st, s0, s1, s2, dst),
           (update_width, 0 if not num_slots else slot_list[0].element_size(), num_slots),
           dimensions=(actual, s0.stride(0), s1.stride(0), s2.stride(0)))
    if entry is None:
        with _capture_lock:
            stream = _capture_stream(base.device)
            # The first warmup writes recurrent pages. Preserve the live requests'
            # state across capture so the following replay advances them exactly once.
            if multi_slots:
                pages_per = max(1, len(state_pages) // num_slots)
                saved = [(page, static_slots[i // pages_per, :actual],
                          copy_state_pages(page, static_slots[i // pages_per, :actual]))
                         for i, page in enumerate(state_pages)]
            else:
                live_slots = None if not num_slots else static_slots[:actual]
                saved = [(page, live_slots, copy_state_pages(page, live_slots)) for page in state_pages]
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
                for page, live_s, original in saved:
                    copy_state_pages(page, live_s, original)
            entry = entries[key] = (graph, static, result, buffers)
    entry[0].replay()
    result = entry[2]
    if actual == bucket:
        return result
    if isinstance(result, tuple):
        return tuple(t[:actual] for t in result)
    return result[:actual]
