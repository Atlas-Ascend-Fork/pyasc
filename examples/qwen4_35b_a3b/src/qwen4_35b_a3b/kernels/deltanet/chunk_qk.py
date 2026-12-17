# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
        # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128); K uses scale 1.0.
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


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_qk_persistent(query: asc.GlobalAddress, key: asc.GlobalAddress, out_q: asc.GlobalAddress,
                        out_k: asc.GlobalAddress, length: int, padded: int, tiles: int, spec: asc.ConstExpr[tuple]):
    """Persistent 56-core double-buffered Q/K packer with vectorized per-row L2 norm."""
    q_stride, k_stride, normalize = spec
    qin, kin, qout, kout = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    qin.set_global_buffer(query)
    kin.set_global_buffer(key)
    qout.set_global_buffer(out_q)
    kout.set_global_buffer(out_k)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (126976 B = 124 KiB; 32-token tiles x 128 head_dim = 4096 elems):
    #   [0..90112 B)     fp32 (22528 elems): res(2 ping-pong banks x Q+K = 16384), scratch(4096),
    #                                        temp(1024), red(512 = 2x32x8), brc(512)
    #   [90112..122880 B) bf16[45056..]: raw (2 ping-pong banks x Q+K = 16384 bf16).
    pipe.init_buffer(buf, 126976)
    res = buf.get(asc.float32)
    scratch = res[16384:]
    temp = scratch[4096:]
    red = temp[1024:]
    brc = red[512:]
    raw = buf.get(asc.bfloat16)[45056:]

    tiles_per_head = padded.ceildiv(32)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (tiles - bid).ceildiv(bnum) if tiles > bid else bid * 0
    for it in asc.range(n_it):
        tile = bid + it * bnum
        bank = it % 2
        in_o = bank * 8192
        out_o = bank * 8192
        group = tile // tiles_per_head
        start = (tile % tiles_per_head) * 32
        rows = (length - start).max(0).min(32)
        pad = (padded - start).min(32) - rows
        token = (group // 16) * length + start
        column = (group % 16) * 128
        offset = (group * 2 * padded + start) * 128

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        if rows > 0:
            asc.data_copy(raw[in_o:], qin[token * q_stride + column],
                          asc.DataCopyParams(rows.cast(asc.uint16), 8, (q_stride - 128) // 16, 0))
            asc.data_copy(raw[in_o + 4096:], kin[token * k_stride + column],
                          asc.DataCopyParams(rows.cast(asc.uint16), 8, (k_stride - 128) // 16, 0))
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        q_dst = res[out_o:]
        k_dst = res[out_o + 4096:]
        if rows > 0:
            asc.cast(q_dst, raw[in_o:], asc.RoundMode.CAST_NONE, count=rows * 128)
            asc.cast(k_dst, raw[in_o + 4096:], asc.RoundMode.CAST_NONE, count=rows * 128)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        if rows > 0:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if normalize:
                asc.duplicate(red, 1.0, count=512)
                asc.mul(scratch, q_dst, q_dst, count=rows * 128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for row in asc.range(rows):
                    asc.reduce_sum(red[row * 8:], scratch[row * 128:], temp[row * 32:], count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(scratch, k_dst, k_dst, count=rows * 128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for row in asc.range(rows):
                    asc.reduce_sum(red[256 + row * 8:], scratch[row * 128:], temp[row * 32:], count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.adds(red, red, 1.0e-6, count=512)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.sqrt(red, red, count=512)
                asc.set_flag(asc.HardEvent.V_S, 0)
                asc.wait_flag(asc.HardEvent.V_S, 0)
                for row in asc.static_range(32):
                    temp.set_value(row, 1.0 / red.get_value(row * 8))
                    temp.set_value(32 + row, 1.0 / red.get_value(256 + row * 8))
                asc.set_flag(asc.HardEvent.S_V, 0)
                asc.wait_flag(asc.HardEvent.S_V, 0)
                asc.brcb(brc, temp, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(q_dst, q_dst, brc, mask=64, repeat_times=rows,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(q_dst[64:], q_dst[64:], brc, mask=64, repeat_times=rows,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(k_dst, k_dst, brc[256:], mask=64, repeat_times=rows,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(k_dst[64:], k_dst[64:], brc[256:], mask=64, repeat_times=rows,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
            asc.muls(q_dst, q_dst, 0.08838834764831845, count=rows * 128)
        if pad > 0:
            asc.duplicate(q_dst[rows * 128:], 0.0, count=pad * 128)
            asc.duplicate(k_dst[rows * 128:], 0.0, count=pad * 128)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        total_cnt = (rows + pad) * 128
        asc.data_copy(qout[offset:], q_dst, count=total_cnt)
        asc.data_copy(qout[offset + padded * 128:], q_dst, count=total_cnt)
        asc.data_copy(kout[offset:], k_dst, count=total_cnt)
        asc.data_copy(kout[offset + padded * 128:], k_dst, count=total_cnt)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def pack_qk(query, key, normalize, *, pad_to_chunk=False):
    q, k = _source(query), _source(key)
    batch, length = q.shape[:2]
    padded = (length + 63) // 64 * 64 if pad_to_chunk else length
    out_q = q.new_empty((batch, 32, padded, 128), dtype=torch.float32)
    out_k = torch.empty_like(out_q)
    blocks = batch * 16 * ((padded + 31) // 32)
    # Singleton dimensions may have arbitrary strides, even in contiguous tensors.
    strides = (2048, 2048) if batch * length == 1 else (q.stride(1), k.stride(1))
    if blocks >= 64 and out_q.numel() < (1 << 31):
        launch(_pack_qk_persistent, min(56, blocks), (q, k, out_q, out_k), ((*strides, normalize), ),
               dimensions=(length, padded, blocks))
        return out_q, out_k
    for first in range(0, blocks, 65535):
        launch(_pack_qk, min(blocks - first, 65535), (q, k, out_q, out_k), ((*strides, normalize), ),
               dimensions=(length, padded, first))
    return out_q, out_k
