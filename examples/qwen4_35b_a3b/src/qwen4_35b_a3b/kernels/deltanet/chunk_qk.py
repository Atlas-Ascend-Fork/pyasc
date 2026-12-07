# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pack DeltaNet's sixteen BF16 query/key heads into 32 FP32 value-head rows."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from .recurrent import _norm128


@asc.jit
def _write_heads(raw, data, scratch, reduction, temp, first_head, second_head, rows, normalize: asc.ConstExpr[bool],
                 scale):
    asc.cast(data, raw, asc.RoundMode.CAST_NONE, count=rows * 128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if normalize:
        for row in asc.range(rows):
            _norm128(data[row * 128:], scratch, reduction, temp)
    if scale != 1.0:
        asc.muls(data, data, scale, count=rows * 128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(first_head, data, count=rows * 128)
    asc.data_copy(second_head, data, count=rows * 128)
    asc.set_flag(asc.HardEvent.MTE3_V, 0)
    asc.wait_flag(asc.HardEvent.MTE3_V, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_qk(query: asc.GlobalAddress, key: asc.GlobalAddress, out_q: asc.GlobalAddress, out_k: asc.GlobalAddress,
             length: int, padded: int, first: int, spec: asc.ConstExpr[tuple]):
    q_stride, k_stride, normalize = spec
    tile = first + asc.get_block_idx()
    tiles_per_head = padded.ceildiv(32)
    group = tile // tiles_per_head
    start = tile % tiles_per_head * 32
    rows = (length - start).max(0).min(32)
    token = group // 16 * length + start
    column = group % 16 * 128
    q, k = asc.GlobalTensor(), asc.GlobalTensor()
    q.set_global_buffer(query + token * q_stride + column)
    k.set_global_buffer(key + token * k_stride + column)
    q0, q1, k0, k1 = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    offset = (group * 2 * padded + start) * 128
    q0.set_global_buffer(out_q + offset)
    q1.set_global_buffer(out_q + offset + padded * 128)
    k0.set_global_buffer(out_k + offset)
    k1.set_global_buffer(out_k + offset + padded * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # One FP32 tile, three 128-element reduction buffers and two BF16 input tiles.
    pipe.init_buffer(buf, (4096 + 384) * 4 + 8192 * 2)
    data = buf.get(asc.float32)
    scratch, reduction, temp = data[4096:], data[4224:], data[4352:]
    raw = buf.get(asc.bfloat16)[8960:]
    if rows:
        asc.data_copy(raw, q, asc.DataCopyParams(rows.cast(asc.uint16), 8, (q_stride - 128) // 16, 0))
        asc.data_copy(raw[4096:], k, asc.DataCopyParams(rows.cast(asc.uint16), 8, (k_stride - 128) // 16, 0))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        _write_heads(raw, data, scratch, reduction, temp, q0, q1, rows, normalize, 0.08838834764831845)
        _write_heads(raw[4096:], data, scratch, reduction, temp, k0, k1, rows, normalize, 1.0)
    pad = (padded - start).min(32) - rows
    if pad:
        asc.duplicate(data, 0.0, count=pad * 128)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(q0[rows * 128:], data, count=pad * 128)
        asc.data_copy(q1[rows * 128:], data, count=pad * 128)
        asc.data_copy(k0[rows * 128:], data, count=pad * 128)
        asc.data_copy(k1[rows * 128:], data, count=pad * 128)


def _source(x):
    batch, length = x.shape[:2]
    stride = x.stride(1)
    if (x.stride()[2:] == (128, 1) and (batch == 1 or x.stride(0) == length * stride)
            and 2048 <= stride <= 65535 * 16 + 128 and stride % 16 == 0
            and (batch * length - 1) * stride + 2047 < 1 << 31):
        return x
    return x.contiguous().view(batch * length, 2048).view(batch, length, 16, 128)


@asc.jit
def _pack_tile(raw, out, scratch, temp, reductions, rows, normalize: asc.ConstExpr[bool], scale):
    """The per-tile arithmetic of `_write_heads` with the per-row scalar round trips batched: all
    reductions and square roots run first (pure vector ops), then one `V_S` sync serves all
    `get_value` reads. Same operations, same order per row - only the sync points move."""
    asc.cast(out, raw, asc.RoundMode.CAST_NONE, count=rows * 128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if normalize:
        for row in asc.range(rows):
            v = out[row * 128:]
            asc.mul(scratch, v, v, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.reduce_sum(reductions[row * 8:], scratch, temp, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(reductions[row * 8:], reductions[row * 8:], 1.0e-6, count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(reductions[row * 8:], reductions[row * 8:], count=1)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for row in asc.range(rows):
            asc.muls(out[row * 128:], out[row * 128:], 1.0 / reductions.get_value(row * 8), count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    if scale != 1.0:
        asc.muls(out, out, scale, count=rows * 128)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_qk_multi(query: asc.GlobalAddress, key: asc.GlobalAddress, out_q: asc.GlobalAddress, out_k: asc.GlobalAddress,
                   length: int, padded: int, first: int, tiles: int, per: int, per_buf: asc.ConstExpr[int],
                   spec: asc.ConstExpr[tuple]):
    """`_pack_qk` with `per` tiles per block and TQue double buffered copies."""
    q_stride, k_stride, normalize = spec
    base = (first + asc.get_block_idx()) * per
    count = per
    if base + per > tiles:
        count = tiles - base
    qin, kin, qout, kout = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    qin.set_global_buffer(query)
    kin.set_global_buffer(key)
    qout.set_global_buffer(out_q)
    kout.set_global_buffer(out_k)
    pipe = asc.TPipe()
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=2, len=16384)
    pipe.init_buffer(que=outbox, num=2, len=49152)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 18944)
    data = buf.get(asc.float32)
    scratch, temp, reductions = data[4096:], data[4352:], data[4480:]
    for index in asc.range(count):
        tile = base + index
        tiles_per_head = padded.ceildiv(32)
        group = tile // tiles_per_head
        start = tile % tiles_per_head * 32
        rows = (length - start).max(0).min(32)
        token = group // 16 * length + start
        column = group % 16 * 128
        offset = (group * 2 * padded + start) * 128
        pad = (padded - start).min(32) - rows
        if rows:
            rawin = inbox.alloc_tensor(asc.bfloat16)
            asc.data_copy(rawin, qin[token * q_stride + column],
                          asc.DataCopyParams(rows.cast(asc.uint16), 8, (q_stride - 128) // 16, 0))
            asc.data_copy(rawin[4096:], kin[token * k_stride + column],
                          asc.DataCopyParams(rows.cast(asc.uint16), 8, (k_stride - 128) // 16, 0))
            inbox.enque(rawin)
            raw = inbox.deque(asc.bfloat16)
            res = outbox.alloc_tensor(asc.float32)
            _pack_tile(raw, res, scratch, temp, reductions, rows, normalize, 0.08838834764831845)
            _pack_tile(raw[4096:], res[4096:], scratch, temp, reductions, rows, normalize, 1.0)
            if pad:
                asc.duplicate(res[8192:], 0.0, count=pad * 128)
            outbox.enque(res)
            inbox.free_tensor(raw)
            result = outbox.deque(asc.float32)
            asc.data_copy(qout[offset:], result, count=rows * 128)
            asc.data_copy(qout[offset + padded * 128:], result, count=rows * 128)
            asc.data_copy(kout[offset:], result[4096:], count=rows * 128)
            asc.data_copy(kout[offset + padded * 128:], result[4096:], count=rows * 128)
            if pad:
                asc.data_copy(qout[offset + rows * 128:], result[8192:], count=pad * 128)
                asc.data_copy(qout[offset + padded * 128 + rows * 128:], result[8192:], count=pad * 128)
                asc.data_copy(kout[offset + rows * 128:], result[8192:], count=pad * 128)
                asc.data_copy(kout[offset + padded * 128 + rows * 128:], result[8192:], count=pad * 128)
            outbox.free_tensor(result)
        elif pad:
            res = outbox.alloc_tensor(asc.float32)
            asc.duplicate(res, 0.0, count=pad * 128)
            outbox.enque(res)
            result = outbox.deque(asc.float32)
            asc.data_copy(qout[offset:], result, count=pad * 128)
            asc.data_copy(qout[offset + padded * 128:], result, count=pad * 128)
            asc.data_copy(kout[offset:], result, count=pad * 128)
            asc.data_copy(kout[offset + padded * 128:], result, count=pad * 128)
            outbox.free_tensor(result)


def pack_qk(query, key, normalize, *, pad_to_chunk=False):
    q, k = _source(query), _source(key)
    batch, length = q.shape[:2]
    padded = (length + 63) // 64 * 64 if pad_to_chunk else length
    out_q = q.new_empty((batch, 32, padded, 128), dtype=torch.float32)
    out_k = torch.empty_like(out_q)
    blocks = batch * 16 * ((padded + 31) // 32)
    # Singleton dimensions may have arbitrary strides, even in contiguous tensors.
    strides = (2048, 2048) if batch * length == 1 else (q.stride(1), k.stride(1))
    if blocks >= 448:
        per = max(1, -(-blocks // 256))
        for first in range(0, -(-blocks // per), 65535):
            launch(_pack_qk_multi, min(65535, -(-blocks // per) - first), (q, k, out_q, out_k),
                   (per, (*strides, normalize)), dimensions=(length, padded, first, blocks, per))
        return out_q, out_k
    for first in range(0, blocks, 65535):
        launch(_pack_qk, min(blocks - first, 65535), (q, k, out_q, out_k), ((*strides, normalize), ),
               dimensions=(length, padded, first))
    return out_q, out_k
