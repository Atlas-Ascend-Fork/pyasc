# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Depthwise BF16 convolution with the checkpoint's four separate Cube K blocks."""
import ctypes

import asc
import asc.runtime.config as config
import torch

from .projection import matmul_kernel, plan


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_filters(src: asc.GlobalAddress, dest: asc.GlobalAddress, channels: int):
    group = asc.get_block_idx()
    w, out = asc.GlobalTensor(), asc.GlobalTensor()
    w.set_global_buffer(src + group * 16)
    out.set_global_buffer(dest + group * 1024)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 2048)
    data = buf.get(asc.int16)
    asc.duplicate(data, 0, count=1024)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for tap in asc.range(4):
        for lane in asc.range(16):
            data.set_value(lane * 64 + tap * 16 + lane, w.get_value(tap * channels + lane))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(out, data, count=1024)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_windows(src: asc.GlobalAddress, dest: asc.GlobalAddress, channels: int, history: int, length: int, padded: int,
                 dilation: int, start: int):
    job = start + asc.get_block_idx()
    first = job % (padded // 16) * 16
    group = job // (padded // 16)
    x, out = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src + group // (channels // 16) * history * channels + group % (channels // 16) * 16)
    out.set_global_buffer(dest + job * 1024)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 2048)
    window = buf.get(asc.int16)
    asc.duplicate(window, 0, count=1024)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    for row in asc.range(16):
        if first + row < length:
            for tap in asc.range(4):
                t = history - length + first + row + (tap - 3) * dilation
                if t >= 0:
                    asc.data_copy(window[row * 64 + tap * 16:], x[t * channels:], count=16)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, window, count=1024)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def conv_activation(src: asc.GlobalAddress, dest: asc.GlobalAddress, groups: int, length: int, padded: int, start: int):
    job = start + asc.get_block_idx()
    group = job % (groups // 16) * 16
    row = job // (groups // 16)
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + ((row // length * groups + group) * padded + row % length) * 16)
    out.set_global_buffer(dest + job * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 2560)
    x = buf.get(asc.float32)
    tmp = x[256:]
    raw = buf.get(asc.bfloat16)[1024:]
    for g in asc.range(16):
        asc.data_copy(raw[g * 16:], inp[g * padded * 16:], count=16)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(tmp, x, -1.0, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(tmp, tmp, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(tmp, tmp, 1.0, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, tmp, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=256)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=256)


def cube_filters(weight):
    channels = weight.size(0)
    raw = weight[:, 0, :].T.contiguous().view(torch.int16)
    dest = weight.new_empty((channels // 16, 16, 64))
    stream = ctypes.c_void_p(torch.npu.current_stream(weight.device).npu_stream)
    pack_filters[channels // 16, stream](raw, dest.view(torch.int16), channels)
    return dest


def cube_history(x, filters, length, dilation):
    x = x.contiguous()
    batch, history, channels = x.shape
    groups = channels // 16
    padded = length + (-length % 16)
    windows = x.new_empty((batch * groups, padded, 64))
    tmp = x.new_empty((batch * groups, padded, 16))
    weights = filters.expand(batch, -1, -1, -1).reshape(batch * groups, 16, 64).contiguous()
    jobs = batch * groups * (padded // 16)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    for start in range(0, jobs, 65535):
        pack_windows[min(jobs - start, 65535), stream](x.view(torch.int16), windows.view(torch.int16), channels,
                                                       history, length, padded, dilation, start)
    tiling = plan(padded, 16, 64, output_dtype=x.dtype)
    workspace = x.new_empty(16 << 20, dtype=torch.uint8)
    per_launch = 65535 // tiling.used_core_num
    for start in range(0, batch * groups, per_launch):
        count = min(batch * groups - start, per_launch)
        matmul_kernel[count * tiling.used_core_num, stream](windows[start:], weights[start:], tmp[start:], tiling,
                                                            workspace)
    out = x.new_empty((batch, length, channels))
    jobs = out.numel() // 256
    for start in range(0, jobs, 65535):
        conv_activation[min(jobs - start, 65535), stream](tmp, out, groups, length, padded, start)
    return out
