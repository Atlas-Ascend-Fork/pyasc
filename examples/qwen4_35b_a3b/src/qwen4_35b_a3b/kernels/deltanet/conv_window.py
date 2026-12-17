# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Prepend a cached token history to a new prefill window in token-major order."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@lru_cache(maxsize=4)
def _tap_order(device):
    lane = torch.arange(1024, dtype=torch.int32)
    return ((lane % 256 * 4 + lane // 256) * 2).view(torch.uint32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _window(x: asc.GlobalAddress, past: asc.GlobalAddress, order: asc.GlobalAddress, output: asc.GlobalAddress,
            length: int, x_batch: int, x_stride: int, past_batch: int, first: int, halo: asc.ConstExpr[int],
            warm: asc.ConstExpr[bool], update: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    per_batch = 32 + length * 4
    batch, part = job // per_batch, job % per_batch
    src, state, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B): data (up to halo*256 or 2048 i16 = 4096 B) + optional transpose offsets (1024 u32 = 4096 B).
    # DMA block gap 496 = (8192 - 256) // 16.
    pipe.init_buffer(buf, 12288)
    data = buf.get(asc.int16)
    dst.set_global_buffer(output + batch * (length + halo) * 8192)
    if part < 32:
        column = part * 256
        if not warm:
            asc.duplicate(data, 0, count=halo * 256)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            asc.data_copy(dst[column:], data, asc.DataCopyParams(halo, 16, 0, 496))
        elif halo == 4:
            state.set_global_buffer(past + batch * past_batch + column * 4)
            ix = asc.GlobalTensor()
            ix.set_global_buffer(order)
            offsets = buf.get(asc.uint32)[1024:]
            asc.data_copy(data, state, count=1024)
            asc.data_copy(offsets, ix, count=1024)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.gather(data[1024:], data, offsets, 0, count=1024)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            asc.data_copy(dst[column:], data[1024:], asc.DataCopyParams(4, 16, 0, 496))
        else:
            state.set_global_buffer(past + batch * past_batch + column)
            asc.data_copy(data, state, asc.DataCopyParams(halo, 16, 496, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.data_copy(dst[column:], data, asc.DataCopyParams(halo, 16, 0, 496))
        if update:
            # Each core owns these columns of both the old and new page. Retain
            # the old suffix when a chunk supplies fewer tokens than the halo.
            target = asc.GlobalTensor()
            target.set_global_buffer(past + column)
            valid = length.min(halo)
            retain = halo - valid
            if retain > 0:
                asc.data_copy(target, data[valid * 256:], asc.DataCopyParams(retain.cast(asc.uint16), 16, 0, 496))
            new = data[halo * 256:]
            src.set_global_buffer(x + (length - valid) * x_stride + column)
            for i in asc.range(valid):
                asc.data_copy(new[i * 256:], src[i * x_stride:], count=256)
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.data_copy(target[retain * 8192:], new, asc.DataCopyParams(valid.cast(asc.uint16), 16, 0, 496))
    else:
        token, col = (part - 32) // 4, (part - 32) % 4 * 2048
        src.set_global_buffer(x + batch * x_batch + token * x_stride + col)
        asc.data_copy(data, src, count=2048)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dst[(token + halo) * 8192 + col:], data, count=2048)


def prepend_history(x, past):
    batch, length = x.shape[:2]
    halo = past.size(-1)
    output = x.new_empty((batch, length + halo, 8192))
    jobs = batch * (32 + length * 4)
    for first in range(0, jobs, 65535):
        launch(_window, min(jobs - first, 65535),
               (x.view(torch.int16), past.view(torch.int16), _tap_order(x.device), output.view(torch.int16)),
               (halo, True, False), dimensions=(length, x.stride(0), x.stride(1), past.stride(0), first))
    return output


def paged_window(x, history, warm, *, update=False):
    length, width = x.shape
    halo = len(history)
    if width != 8192 or x.stride(-1) != 1 or history.shape != (halo, width) or halo not in (3, 9):
        raise ValueError("Invalid Qwen4 paged convolution window")
    past = history.contiguous() if warm or update else x
    out = x.new_empty((length + halo, width))
    jobs = 32 + length * 4
    for first in range(0, jobs, 65535):
        launch(_window, min(jobs - first, 65535),
               (x.view(torch.int16), past.view(torch.int16), x.view(torch.int16), out.view(torch.int16)),
               (halo, warm, update), dimensions=(length, 0, x.stride(0), 0, first))
    if update and not history.is_contiguous():
        history.copy_(past)
    return out
