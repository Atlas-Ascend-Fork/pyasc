# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Transfer DeltaNet gates and scan outputs between token-major and head-major layouts."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@lru_cache(maxsize=4)
def transpose_indices(device, rows=64, columns=32):
    lanes = torch.arange(rows * columns, dtype=torch.int32)
    return ((lanes % rows * columns + lanes // rows) * 4).view(torch.uint32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_gates(beta: asc.GlobalAddress, decay: asc.GlobalAddress, indices: asc.GlobalAddress,
                out_beta: asc.GlobalAddress, out_decay: asc.GlobalAddress, length: int, padded: int, first: int):
    tile = first + asc.get_block_idx()
    batch, pos = tile // (padded // 64), tile % (padded // 64) * 64
    count = (length - pos).min(64) * 32
    b, g, idx, bo, go = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    b.set_global_buffer(beta + (batch * length + pos) * 32)
    g.set_global_buffer(decay + (batch * length + pos) * 32)
    idx.set_global_buffer(indices)
    bo.set_global_buffer(out_beta + batch * padded * 32 + pos)
    go.set_global_buffer(out_decay + batch * padded * 32 + pos)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (45056 B; 64-tok chunk x 32 heads = 2048 elems): fp32 data/rates/packed_b/packed_g (4x2048),
    # u32 order at [8192..] (2048 u32 transpose LUT), bf16 raw at [20480..] (2048 bf16 beta).
    pipe.init_buffer(buf, 45056)
    data = buf.get(asc.float32)
    rates, packed_b, packed_g = data[2048:], data[4096:], data[6144:]
    order = buf.get(asc.uint32)[8192:]
    raw = buf.get(asc.bfloat16)[20480:]
    if count < 2048:
        asc.duplicate(data[count:], 0.0, count=2048 - count)
        asc.duplicate(rates[count:], 0.0, count=2048 - count)
    asc.data_copy(raw, b, count=count)
    asc.data_copy(rates, g, count=count)
    asc.data_copy(order, idx, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(data, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(packed_b, data, order, 0, count=2048)
    asc.gather(packed_g, rates, order, 0, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(bo, packed_b, asc.DataCopyExtParams(32, 256, 0, (padded - 64) * 4, 0))
    asc.data_copy_pad(go, packed_g, asc.DataCopyExtParams(32, 256, 0, (padded - 64) * 4, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _unpack_scan(src: asc.GlobalAddress, dest: asc.GlobalAddress, length: int, padded: int, first: int):
    tile = first + asc.get_block_idx()
    tiles = length.ceildiv(32)
    group = tile // tiles
    pos = tile % tiles * 32
    rows = (length - pos).min(32)
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + (group * padded + pos) * 128)
    out.set_global_buffer(dest + ((group // 32 * length + pos) * 32 + group % 32) * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (24576 B; 32-tok x 128 dim = 4096 elems): fp32 val (16384 B) + bf16 raw[8192:] (8192 B); gap 248 blocks.
    pipe.init_buffer(buf, 24576)
    val = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[8192:]
    asc.data_copy(val, inp, count=rows * 128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=rows * 128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, asc.DataCopyParams(rows.cast(asc.uint16), 8, 0, 248))


def pack_gates(beta, decay):
    batch, length = beta.shape[:2]
    chunks = (length + 63) // 64
    output = decay.new_empty((batch, 32, chunks, 64))
    packed_beta = torch.empty_like(output)
    beta, decay = beta.contiguous(), decay.contiguous()
    blocks = batch * chunks
    for first in range(0, blocks, 65535):
        launch(_pack_gates, min(blocks - first,
                                65535), (beta, decay, transpose_indices(beta.device), packed_beta, output), (),
               dimensions=(length, chunks * 64, first))
    return packed_beta[..., None], output


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _unpack_scan_persistent(src: asc.GlobalAddress, dest: asc.GlobalAddress, length: int, padded: int, blocks: int):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (49152 B = 48 KiB; 32-token tiles x 128 dim = 4096 elems):
    #   [0..32768 B) fp32 val (2 ping-pong 4096-fp32 banks); bf16[16384..]: raw (2 ping-pong 4096-bf16 banks).
    # Output DMA gap 248 = (32 heads * 128 - 128) // 16 (32B blocks between consecutive token heads).
    pipe.init_buffer(buf, 49152)
    val = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[16384:]
    tiles = length.ceildiv(32)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (blocks - bid).ceildiv(bnum) if blocks > bid else bid * 0
    for it in asc.range(n_it):
        tile = bid + it * bnum
        bank = it % 2
        bo = bank * 4096
        group = tile // tiles
        pos = (tile % tiles) * 32
        rows = (length - pos).min(32)
        inp.set_global_buffer(src + (group * padded + pos) * 128)
        out.set_global_buffer(dest + (((group // 32) * length + pos) * 32 + (group % 32)) * 128)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        asc.data_copy(val[bo:], inp, count=rows * 128)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(raw[bo:], val[bo:], asc.RoundMode.CAST_RINT, count=rows * 128)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(out, raw[bo:], asc.DataCopyParams(rows.cast(asc.uint16), 8, 0, 248))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def unpack_scan(values, length, output=None):
    batch, heads, chunks = values.shape[:3]
    shape = (batch, length, heads, 128)
    if output is None:
        output = values.new_empty(shape, dtype=torch.bfloat16)
    elif output.shape != shape or output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("Invalid packed DeltaNet prefill output")
    blocks = batch * heads * ((length + 31) // 32)
    if blocks >= 112 and values.numel() < (1 << 31) and output.numel() < (1 << 31):
        launch(_unpack_scan_persistent, min(56, blocks), (values, output), (), dimensions=(length, chunks * 64, blocks))
        return output
    for first in range(0, blocks, 65535):
        launch(_unpack_scan, min(blocks - first, 65535), (values, output), (), dimensions=(length, chunks * 64, first))
    return output
