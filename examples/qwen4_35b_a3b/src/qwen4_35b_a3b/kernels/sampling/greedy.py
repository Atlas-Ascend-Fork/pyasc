# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Greedy token selection over the BF16 language-model vocabulary."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_INFINITY = float("inf")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _tile_max(scores: asc.GlobalAddress, candidates: asc.GlobalAddress, width: int, tiles: int, first: int):
    job = first + asc.get_block_idx()
    row, tile = job // tiles, job % tiles
    start = tile * 4096
    count = (width - start).min(4096)
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(scores + row * width + start)
    out.set_global_buffer(candidates + job * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (47104 B; 4096-vocab tile): fp32 data(4096)/other(4096)/tmp(1024)/pair(64),
    # bf16 raw[18560:] (4096 bf16 = 8192 B), u8 valid[45312:] (512 B = 4096-bit NaN mask).
    pipe.init_buffer(buf, 47104)
    data = buf.get(asc.float32)
    other, tmp, pair = data[4096:], data[8192:], data[9216:]
    raw = buf.get(asc.bfloat16)[18560:]
    valid = buf.get(asc.uint8)[45312:]
    asc.data_copy(raw, inp, count=count)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(data, raw, asc.RoundMode.CAST_NONE, count=count)
    asc.duplicate(other, _INFINITY, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.compare(valid, data, data, asc.CMPMODE.EQ, count=count)
    # Reserve +infinity as the rank for NaN. Finite BF16 scores are below 3.4e38.
    asc.mins(data, data, 3.4e38, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(data, valid, data, other, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=count)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_max(pair, data, tmp, count=count, cal_index=True)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(out, pair, asc.DataCopyExtParams(1, 8, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _winner(candidates: asc.GlobalAddress, ids: asc.GlobalAddress, history: asc.GlobalAddress,
            finished: asc.GlobalAddress, tiles: int, step: int, capacity: int, save: asc.ConstExpr[bool],
            eos: asc.ConstExpr[tuple], pad: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(candidates + row * tiles * 2)
    out.set_global_buffer(ids + row)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (6400 B; up to 512 tile candidates): fp32 pairs(1024)/maxima(256)/tmp(128)/best(64), i64 result[736:].
    pipe.init_buffer(buf, 6400)
    pairs = buf.get(asc.float32)
    maxima, tmp, best = pairs[1024:], pairs[1280:], pairs[1408:]
    result = buf.get(asc.int64)[736:]
    asc.data_copy_pad(pairs, inp, asc.DataCopyExtParams(1, tiles * 8, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.float32))
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    for tile in asc.range(tiles):
        maxima.set_value(tile, pairs.get_value(tile * 2))
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.reduce_max(best, maxima, tmp, count=tiles, cal_index=True)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    tile = best.reinterpret_cast(asc.int32).get_value(1)
    lane = pairs.reinterpret_cast(asc.int32).get_value(tile * 2 + 1)
    token = (tile * 4096 + lane).cast(asc.int64)
    if len(eos) > 0:
        flags = asc.GlobalTensor()
        flags.set_global_buffer(finished + row)
        done = row * 0
        if step > 0:
            done = flags.get_value(0).cast(asc.int32)
        if done:
            token = token * 0 + pad
        for i in asc.static_range(len(eos)):
            if token == eos[i]:
                done = row * 0 + 1
        result.set_value(4, done.cast(asc.int64))
    result.set_value(0, token)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(out, result, asc.DataCopyExtParams(1, 8, 0, 0, 0))
    if save:
        dest = asc.GlobalTensor()
        dest.set_global_buffer(history + row * capacity + step)
        asc.data_copy_pad(dest, result, asc.DataCopyExtParams(1, 8, 0, 0, 0))
    if len(eos) > 0:
        asc.data_copy_pad(flags, result[4:], asc.DataCopyExtParams(1, 8, 0, 0, 0))


def greedy_tokens(scores, history=None, step=0, finished=None, eos=(), pad=0):
    batch, width = scores.shape
    tiles = (width + 4095) // 4096
    if (scores.device.type != "npu" or scores.dtype != torch.bfloat16 or not scores.is_contiguous()
            or not 0 < tiles <= 256 or width % 64 or not 0 < batch <= 65535 or scores.numel() >= 1 << 31):
        result = scores.argmax(-1)
        if eos:
            if step:
                result = torch.where(finished.bool(), pad, result)
            ended = (result[:, None] == result.new_tensor(eos)).any(-1)
            finished.copy_(ended if not step else (finished.bool() | ended))
        if history is not None:
            history[:, step].copy_(result)
        return result
    candidates = scores.new_empty((batch, tiles, 2), dtype=torch.float32)
    result = scores.new_empty((batch, ), dtype=torch.int64)
    for first in range(0, batch * tiles, 65535):
        launch(_tile_max, min(batch * tiles - first, 65535), (scores, candidates), (), dimensions=(width, tiles, first))
    launch(_winner, batch,
           (candidates, result, result if history is None else history, result if finished is None else finished),
           (history is not None, eos, pad), dimensions=(tiles, step, 0 if history is None else history.size(1)))
    return result
