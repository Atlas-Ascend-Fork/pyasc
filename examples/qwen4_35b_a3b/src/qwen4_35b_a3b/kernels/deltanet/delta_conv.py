# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four-tap depthwise convolution and in-place BF16 cache update for DeltaNet decode."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _update(
    x: asc.GlobalAddress,
    state: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    indices: asc.GlobalAddress,
    output: asc.GlobalAddress,
    counter: asc.GlobalAddress,
    stride: asc.ConstExpr[int],
    width: asc.ConstExpr[int],
    channels: asc.ConstExpr[int],
    advance: asc.ConstExpr[bool],
):
    block = asc.get_block_idx()
    batch = block // (channels // width)
    column = block % (channels // width) * width
    src, st, wt, ix, out = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    src.set_global_buffer(x + batch * stride + column)
    st.set_global_buffer(state + (batch * channels + column) * 4)
    wt.set_global_buffer(weight + column * 4)
    ix.set_global_buffer(indices)
    out.set_global_buffer(output + batch * channels + column)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (128*width + optional 32 B counter): fp32 data(5*w)/advanced(4*w)/factors(4*w)/products(4*w),
    # u32 index[17*w:] (8*w transpose LUT), bf16[50*w:] raw(5*w)/kernel(4*w)/next_state(4*w)/activated(w).
    pipe.init_buffer(buf, 128 * width + (32 if advance else 0))
    data = buf.get(asc.float32)
    advanced = data[5 * width:]
    factors = data[9 * width:]
    products = data[13 * width:]
    index = buf.get(asc.uint32)[17 * width:]
    raw = buf.get(asc.bfloat16)[50 * width:]
    kernel = raw[5 * width:]
    next_state = kernel[4 * width:]
    activated = next_state[4 * width:]
    if advance:
        if block == 0:
            length = asc.GlobalTensor()
            length.set_global_buffer(counter)
            local = buf.get(asc.int64)[16 * width:]
            asc.data_copy_pad(local, length, asc.DataCopyExtParams(1, 8, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int64))
            asc.set_flag(asc.HardEvent.MTE2_S, 0)
            asc.wait_flag(asc.HardEvent.MTE2_S, 0)
            local.set_value(0, local.get_value(0) + 1)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(length, local, asc.DataCopyExtParams(1, 8, 0, 0, 0))
    asc.data_copy(raw, st, count=4 * width)
    asc.data_copy(raw[4 * width:], src, count=width)
    asc.data_copy(kernel, wt, count=4 * width)
    asc.data_copy(index.reinterpret_cast(asc.int32), ix, count=8 * width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(data, raw, asc.RoundMode.CAST_NONE, count=5 * width)
    asc.cast(factors, kernel, asc.RoundMode.CAST_NONE, count=4 * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Move the three newest cached samples and append the current projection.
    asc.gather(advanced, data, index, 0, count=4 * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(next_state, advanced, asc.RoundMode.CAST_RINT, count=4 * width)
    asc.mul(products, advanced, factors, count=4 * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(data, products, index[4 * width:], 0, count=4 * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The four depthwise taps accumulate in increasing time order on 950PR.
    asc.add(data, data, data[width:], count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(data, data, data[2 * width:], count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(data, data, data[3 * width:], count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The checkpoint rounds the convolution to BF16 before evaluating SiLU.
    asc.cast(activated, data, asc.RoundMode.CAST_RINT, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(data, activated, asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    denom = data[width:]
    asc.muls(denom, data, -1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(denom, denom, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(denom, denom, 1.0, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(data, data, denom, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(activated, data, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(st, next_state, count=4 * width)
    asc.data_copy(out, activated, count=width)


@lru_cache(maxsize=4)
def _gather_offsets(device, width):
    i = torch.arange(width * 4, dtype=torch.int32)
    shift = torch.where(i % 4 == 3, 4 * width + i // 4, i + 1)
    transpose = (i % width) * 4 + i // width
    return (torch.cat([shift, transpose]) * 4).to(device)


def cached_conv(x, state, weight, counter=None):
    batch, channels = x.shape
    width = 128
    output = x.new_empty((batch, channels))
    launch(_update, batch * channels // width,
           (x, state, weight, _gather_offsets(x.device, width), output, x if counter is None else counter.view(1)),
           (x.stride(0), width, channels, counter is not None))
    return output


@lru_cache(maxsize=4)
def _history_order(device):
    lane = torch.arange(1024, dtype=torch.int32)
    return ((lane % 4 * 256 + lane // 4) * 2).view(torch.uint32).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _seed_history(x: asc.GlobalAddress, state: asc.GlobalAddress, count: asc.GlobalAddress,
                  permutation: asc.GlobalAddress, length: int, batch_stride: int, token_stride: int, total: int):
    job = asc.get_block_idx()
    valid = length.min(4)
    src, dst, idx = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + job // 32 * batch_stride + job % 32 * 256 + (length - valid) * token_stride)
    dst.set_global_buffer(state + job * 1024)
    idx.set_global_buffer(permutation)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8224 B): raw (4x256 = 1024 i16), packed (1024 i16), u32 order[1024:] (1024 u32), +32 B counter slot.
    pipe.init_buffer(buf, 8224)
    raw = buf.get(asc.int16)
    packed = raw[1024:]
    order = buf.get(asc.uint32)[1024:]
    if valid < 4:
        asc.duplicate(raw, 0, count=(4 - valid) * 256)
    for t in asc.range(valid):
        asc.data_copy(raw[(4 - valid + t) * 256:], src[t * token_stride:], count=256)
    asc.data_copy(order, idx, count=1024)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(packed, raw, order, 0, count=1024)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, packed, count=1024)
    if job == 0:
        counter = asc.GlobalTensor()
        counter.set_global_buffer(count)
        value = buf.get(asc.int64)[1024:]
        value.set_value(0, total.cast(asc.int64))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(counter, value, asc.DataCopyExtParams(1, 8, 0, 0, 0))


def seed_history(x, total=None):
    state = x.new_empty((x.size(0), 8192, 4))
    count = x.new_empty((), dtype=torch.int64)
    launch(_seed_history,
           x.size(0) * 32, (x.view(torch.int16), state.view(torch.int16), count.view(1), _history_order(x.device)), (),
           dimensions=(x.size(2), x.stride(0), x.stride(2), x.size(2) if total is None else total))
    return state, count


def conv_forward(self, conv1d, hidden_states, cache, layer_idx, activation=None, state_idx=0, **kwargs):
    owned = getattr(cache, "pyasc_owned_states", False)
    fresh = owned and not cache.layers[layer_idx].has_previous_state[state_idx]
    if ((hidden_states.size(-1) > 1 or (fresh and hidden_states.size(-1) == 1))
            and hidden_states.dtype == torch.bfloat16 and activation == "silu"
            and hasattr(conv1d, "pyasc_diagonal_taps") and kwargs.get("dilation", 1) == 1
            and hidden_states.numel() < 1 << 31):
        from .sequence_cube import prefill_conv

        length = hidden_states.size(-1)
        layer = cache.layers[layer_idx] if owned else None
        if (layer is not None and state_idx == 0 and not layer.record_past and not layer.has_previous_state[0]
                and not layer.is_conv_states_initialized[0] and hidden_states.stride(1) == 1
                and hidden_states.size(0) * 32 <= 65535):
            layer.conv_states[0], layer.cumulative_length_linear = seed_history(hidden_states)
            layer.device, layer.dtype = hidden_states.device, hidden_states.dtype
            layer.conv_kernel_size[0] = 4
            layer.has_previous_state[0] = layer.is_conv_states_initialized[0] = True
        elif (layer is not None and state_idx == 0 and not layer.record_past and hasattr(cache, "pyasc_window_end")
              and hidden_states.stride(1) == 1 and layer.conv_states[0].is_contiguous()):
            from .conv_window import prepend_history
            hidden_states = prepend_history(hidden_states.transpose(1, 2), layer.conv_states[0]).transpose(1, 2)
            layer.conv_states[0], layer.cumulative_length_linear = seed_history(hidden_states, cache.pyasc_window_end)
        elif cache is not None:
            hidden_states = cache.update_conv_state(hidden_states, layer_idx, state_idx=state_idx,
                                                    conv_kernel_size=conv1d.kernel_size[0])
        taps = getattr(conv1d, "pyasc_conv_taps", conv1d.pyasc_diagonal_taps)
        return prefill_conv(hidden_states, taps, length)
    if (hidden_states.shape[1:] == (8192, 1) and hidden_states.dtype == torch.bfloat16 and hidden_states.stride(1) == 1
            and hidden_states.size(0) <= 32 and cache is not None and activation == "silu" and conv1d.bias is None
            and conv1d.weight.shape == (8192, 1, 4) and not cache.is_recording_past(layer_idx)):
        state = cache.get_conv_state(layer_idx, state_idx=state_idx)
        if (state is not None and state.shape == (len(hidden_states), 8192, 4) and state.is_contiguous()
                and state.dtype == conv1d.weight.dtype == torch.bfloat16 and conv1d.weight.is_contiguous()):
            counter = (getattr(cache.layers[layer_idx], "cumulative_length_linear", None)
                       if state_idx == 0 and hasattr(cache, "layers") else None)
            if counter is None or counter.device != state.device or counter.dtype != torch.int64 or counter.numel(
            ) != 1:
                cache.increase_count(layer_idx, state_idx)
                counter = None
            return cached_conv(hidden_states[:, :, 0], state, conv1d.weight, counter).unsqueeze(-1)
    return type(self).forward(self, conv1d, hidden_states, cache, layer_idx, activation=activation, state_idx=state_idx,
                              **kwargs)
