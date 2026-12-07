# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bound QSA group-selection scratch space independently of the cached context."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_MASKED = -float("inf")


@lru_cache(maxsize=4)
def _offsets(device):
    lane = torch.arange(512, dtype=torch.int32)
    return torch.cat((lane, lane * 8, lane * 8 + 4)).view(torch.uint32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _top_groups(scores: asc.GlobalAddress, metadata: asc.GlobalAddress, indices: asc.GlobalAddress,
                output: asc.GlobalAddress, queries: int, keys: int, query_start: int, rank_pitch: int, first: int,
                padded: asc.ConstExpr[bool], mapped: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    inp, aux, ix, dest = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(scores + row * keys)
    aux.set_global_buffer(metadata)
    ix.set_global_buffer(indices)
    dest.set_global_buffer(output + row * 514)
    b = row // queries
    p = query_start + row % queries
    pad = row * 0
    if padded:
        pad = aux.get_value(b).cast(asc.int32)
    stop = (p + 1 - pad).max(0)
    if mapped:
        stop = (aux.get_value(b * rank_pitch + p).cast(asc.int32) // 2 - 15).max(0)
    groups = stop // 4
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 53248)
    data = buf.get(asc.float32)
    pairs, scratch = data[1024:], data[3072:]
    labels = buf.get(asc.uint32)[9216:]
    lane, values, ids = labels[1024:], labels[1536:], labels[2048:]
    info = labels[2560:].reinterpret_cast(asc.int32)
    asc.data_copy(lane, ix, count=1536)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if groups > 512:
        asc.data_copy(data, inp, count=512)
        asc.data_copy(labels, lane, count=512)
        for begin in asc.range(512, groups, 512):
            n = (groups - begin).min(512)
            asc.duplicate(data[512:], _MASKED, count=512)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            asc.data_copy_pad(data[512:], inp[begin:], asc.DataCopyExtParams(1, n * 4, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.float32, is_pad=False))
            asc.adds(labels[512:].reinterpret_cast(asc.int32), lane.reinterpret_cast(asc.int32), begin, count=512)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            if n % 8:
                asc.set_flag(asc.HardEvent.MTE2_S, 0)
                asc.wait_flag(asc.HardEvent.MTE2_S, 0)
                for i in asc.range(n, n.ceildiv(8) * 8):
                    data.set_value(512 + i, _MASKED)
                asc.set_flag(asc.HardEvent.S_V, 0)
                asc.wait_flag(asc.HardEvent.S_V, 0)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sort(pairs, data, labels, scratch, repeat_time=32, is_full_sort=True)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.gather(data, pairs, values, 0, count=512)
            asc.gather(labels.reinterpret_cast(asc.int32), pairs.reinterpret_cast(asc.int32), ids, 0, count=512)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(dest, labels.reinterpret_cast(asc.int32), asc.DataCopyExtParams(1, 2048, 0, 0, 0))
    info.set_value(0, stop)
    info.set_value(1, pad)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dest[512:], info, asc.DataCopyExtParams(1, 8, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _group_windows(selected: asc.GlobalAddress, result: asc.GlobalAddress, total: int, windows: int, first: int):
    job = first + asc.get_block_idx()
    row, begin = job // windows, job % windows * 2048
    n = (total - begin).min(2048)
    ix, out = asc.GlobalTensor(), asc.GlobalTensor()
    ix.set_global_buffer(selected + row * 514)
    out.set_global_buffer(result + row * total + begin)
    stop, pad = ix.get_value(512), ix.get_value(513)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 6272)
    bits = buf.get(asc.int16)
    groups = buf.get(asc.int32)[1040:]
    asc.duplicate(bits, -129, count=2048)
    if stop // 4 > 512:
        asc.data_copy_pad(groups, ix, asc.DataCopyExtParams(1, 2048, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int32))
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    start = (pad - begin).max(0)
    if stop // 4 > 512:
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        for i in asc.range(512):
            pos = groups.get_value(i) * 4 + pad - begin
            if pos > -4 and pos < n:
                for j in asc.static_range(4):
                    if pos + j >= 0 and pos + j < n:
                        bits.set_value(pos + j, 0)
        start = (pad + stop // 4 * 4 - begin).max(0)
    end = (pad + stop - begin).min(n)
    if end > start:
        for j in asc.range(start, end):
            bits.set_value(j, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(out, bits, asc.DataCopyExtParams(1, n * 2, 0, 0, 0))


def long_selection(scores, total, query_start, left_padding, layout):
    batch, queries, keys = scores.shape
    groups = scores.new_empty((batch, queries, 514), dtype=torch.int32)
    offsets = _offsets(scores.device)
    meta = layout.lookup if layout is not None else (left_padding if left_padding is not None else offsets)
    for first in range(0, batch * queries, 65535):
        launch(_top_groups, min(65535, batch * queries - first), (scores, meta, offsets, groups),
               (left_padding is not None, layout is not None),
               dimensions=(queries, keys, query_start, 0 if layout is None else meta.stride(0), first))
    output = scores.new_empty((batch, queries, total), dtype=torch.bfloat16)
    windows = (total + 2047) // 2048
    jobs = batch * queries * windows
    for first in range(0, jobs, 65535):
        launch(_group_windows, min(65535, jobs - first), (groups, output.view(torch.int16)), (),
               dimensions=(total, windows, first))
    return output
