# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Greedy selection and replayable Top-K sampling on the current NPU stream."""
import ctypes
import math

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def tile_argmax(source: asc.GlobalAddress, partial: asc.GlobalAddress, n: int, tiles: int, width: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    tile = job % tiles
    valid = n - tile * width
    if valid > width:
        valid = job - job + width
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + job // tiles * n + tile * width)
    dst.set_global_buffer(partial + job * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 12 + 32)
    x = buf.get(asc.float32)
    scratch = x[width:]
    result = x[2 * width:]
    if src.dtype == asc.float32:
        asc.data_copy(x, src, count=valid)
    else:
        raw = buf.get(src.dtype)[4 * width + 16:]
        asc.data_copy(raw, src, count=valid)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if src.dtype != asc.float32:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=valid)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_max(result, x, shared_tmp_buffer=scratch, count=valid, cal_index=True)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, result, count=8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def finish_argmax(partial: asc.GlobalAddress, output: asc.GlobalAddress, tiles: asc.ConstExpr[int],
                  width: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(partial + row * tiles * 8)
    # Scalar GM stores use the data cache. Two cores must never modify the
    # same 64-byte line, even when their 32-bit token slots do not overlap.
    dst.set_global_buffer(output + row * (64 // output.dtype.sizeof()))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tiles * 32)
    x = buf.get(asc.float32)
    asc.data_copy(x, src, count=tiles * 8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    best = x.get_value(0)
    win = row - row
    for i in asc.range(1, tiles):
        val = x.get_value(i * 8)
        if val > best:
            win = i
            best = val
    dst.set_value(0, (win * width + x.reinterpret_cast(asc.int32).get_value(win * 8 + 1)).cast(dst.dtype))


def greedy(logits, *, output_dtype=torch.int32):
    batch, vocab = logits.shape
    if vocab == 0 or output_dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a nonempty vocabulary and an integer token dtype")
    # Align just the final DMA block. The Qwen vocabulary needs no padding.
    align = 32 // logits.element_size()
    if vocab % align:
        logits = torch.nn.functional.pad(logits, (0, -vocab % align), value=-torch.inf)
    vocab = logits.shape[1]
    width = 128 if vocab <= 1024 else (4096 if batch == 1 else 8192)
    tiles = (vocab + width - 1) // width
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    stride = 16 if output_dtype == torch.int32 else 8
    out = logits.new_empty((batch, stride), dtype=output_dtype)
    rows_per_launch = max(1, 65535 // tiles)
    for offset in range(0, batch, rows_per_launch):
        x = logits[offset:offset + rows_per_launch]
        partial = x.new_empty((len(x), tiles, 8), dtype=torch.float32)
        tile_argmax[len(x) * tiles, stream](x, partial, vocab, tiles, width)
        finish_argmax[len(x), stream](partial, out[offset:], tiles, width)
    return out[:, 0].contiguous()


class TopKSampler:
    """Select on NPU; draw from copied candidates using a fixed CPU RNG stream."""

    def __init__(self, *, seed=19, k=32, temperature=1.0, real_vocab=151936):
        if k not in (1, 32) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('require k=1 or 32 and finite positive temperature')
        self.k, self.temperature, self.real_vocab = k, temperature, real_vocab
        self.generator = torch.Generator().manual_seed(seed)
        self.records = []

    def select(self, logits):
        from .topk import topk_select_fwd
        batch = logits.shape[0]
        control = torch.tensor([batch, self.k], dtype=torch.int32, device=logits.device)
        values, indices = topk_select_fwd(logits, control, real_vocab=self.real_vocab)
        scores, candidates = values.detach().cpu(), indices.detach().cpu()
        uniforms = torch.rand(batch, dtype=torch.float64, generator=self.generator)
        selected = torch.zeros(batch, 8, dtype=torch.int32)
        for row in range(batch):
            if not torch.isfinite(scores[row, :self.k]).all():
                raise ValueError('non-finite top-k candidate')
            probabilities = torch.softmax(scores[row, :self.k].double() / self.temperature, dim=0)
            cdf = probabilities.cumsum(0)
            column = int(torch.searchsorted(cdf, uniforms[row], right=False).clamp_max(self.k - 1))
            token = int(candidates[row, column])
            if not 0 <= token < self.real_vocab:
                raise ValueError('invalid top-k candidate ID')
            selected[row, 0] = token
        self.records.append(
            dict(k=self.k, temperature=self.temperature, values=scores, candidates=candidates, uniforms=uniforms,
                 sampled_ids=selected.clone()))
        return selected.to(logits.device)
