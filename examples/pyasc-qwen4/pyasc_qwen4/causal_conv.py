# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four-tap causal depthwise convolution for the Qwen4 linear-attention layers."""
import ctypes

import asc
import asc.runtime.config as config
import torch
from .cache_ops import update_conv
from .conv_cube import cube_history


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def conv4(src: asc.GlobalAddress, weights: asc.GlobalAddress, dest: asc.GlobalAddress, history: int, length: int,
          channels: int, dilation: int, start: int):
    job = asc.get_block_idx() + start
    tile = job % (channels // 256)
    token = job // (channels // 256)
    batch = token // length
    pos = history - length + token % length
    x, w, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src + (batch * history * channels + tile * 256))
    w.set_global_buffer(weights + tile * 256)
    out.set_global_buffer(dest + token * channels + tile * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 6144)
    acc = buf.get(asc.float32)
    xf, wf = acc[256:], acc[512:]
    raw = buf.get(asc.bfloat16)[1536:]
    asc.duplicate(acc, 0.0, count=256)
    for tap in asc.range(4):
        t = pos + (tap - 3) * dilation
        if t >= 0:
            asc.data_copy(raw, x[t * channels:], count=256)
            asc.data_copy(raw[256:], w[tap * channels:], count=256)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            asc.cast(xf, raw, asc.RoundMode.CAST_NONE, count=256)
            asc.cast(wf, raw[256:], asc.RoundMode.CAST_NONE, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(xf, xf, wf, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(acc, acc, xf, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(xf, raw, asc.RoundMode.CAST_NONE, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(wf, xf, -1.0, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(wf, wf, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(wf, wf, 1.0, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(acc, xf, wf, count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, acc, asc.RoundMode.CAST_RINT, count=256)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=256)


def causal_conv(x, weight, cache, layer_idx, filters=None):
    length = x.size(1)
    step = (filters is not None and cache is not None and length == 1
            and cache.get_conv_state(layer_idx, state_idx=0) is not None and not cache.is_recording_past(layer_idx))
    if cache is not None:
        x = update_conv(cache, x.transpose(1, 2), layer_idx, 0, 4).transpose(1, 2)
    if filters is not None and not step:
        return cube_history(x, filters, length, 1)
    weights = weight[:, 0, :].T.contiguous()
    return convolve_history(x, weights, length)


def ple_short_conv(self, hidden_states, cache, **kwargs):
    length = hidden_states.size(1)
    if cache is not None:
        hidden_states = update_conv(cache, hidden_states.transpose(1, 2), self.layer_idx, 1,
                                    self.short_conv_state_len).transpose(1, 2)
    return cube_history(hidden_states, self.pyasc_conv_weight, length, self.conv1d.dilation[0])


def convolve_history(x, weights, length, dilation=1):
    """Run the four-tap convolution over the last length rows of [B,history,C]."""
    x = x.contiguous()
    batch, _, channels = x.shape
    out = x.new_empty((batch, length, channels))
    jobs = batch * length * (channels // 256)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    for start in range(0, jobs, 65535):
        conv4[min(jobs - start, 65535), stream](x, weights, out, x.size(1), length, channels, dilation, start)
    return out
