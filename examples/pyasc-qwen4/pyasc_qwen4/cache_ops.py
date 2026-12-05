# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Update dynamic decode state in its original storage on the current NPU stream."""
import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F
from transformers.cache_utils import LinearAttentionLayer
from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def copy_tiles(source: asc.GlobalAddress, dest: asc.GlobalAddress, fp32: asc.ConstExpr[bool], tile: asc.ConstExpr[int],
               start: int):
    pos = (asc.get_block_idx() + start) * tile
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + pos)
    dst.set_global_buffer(dest + pos)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 4)
    if fp32:
        data = buf.get(asc.float32)
    else:
        data = buf.get(asc.bfloat16)
    asc.data_copy(data, src, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(dst, data, count=tile)


def copy_state(dest, source):
    tile = next(n for n in (1024, 256, 16) if source.numel() % n == 0)
    launch_rows(copy_tiles, source.numel() // tile, source.contiguous(), dest, source.dtype == torch.float32, tile)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def advance_length(length: asc.GlobalAddress, count: int, start: int):
    value = asc.GlobalTensor()
    value.set_global_buffer(length)
    value.set_value(0, value.get_value(0) + count)


def dynamic_layer(cache, idx):
    layers = getattr(cache, "layers", ())
    if idx < len(layers) and isinstance(layers[idx], LinearAttentionLayer) and not layers[idx].record_past:
        return layers[idx]
    return None


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def history_tail(source: asc.GlobalAddress, dest: asc.GlobalAddress, batch: int, length: int, start: int):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source)
    dst.set_global_buffer(dest)
    for row in asc.range(batch):
        for i in asc.range(2):
            dst.set_value(row * 2 + i, src.get_value((row + 1) * length - 2 + i))


def update_history(cache, idx, history, incoming):
    layer = dynamic_layer(cache, idx)
    if layer is None:
        return cache.update_conv_state(incoming, idx, state_idx=2, conv_kernel_size=2)
    if not layer.is_conv_states_initialized[2]:
        layer.lazy_initialization(conv_states=incoming, state_idx=2, conv_kernel_size=2)
    launch_rows(history_tail, 1, history, layer.conv_states[2], history.size(0), history.size(1))
    layer.has_previous_state[2] = True


def update_conv(cache, x, idx, state_idx, size):
    layer = dynamic_layer(cache, idx)
    if layer is None or x.dtype != torch.bfloat16 or x.shape[0] * x.shape[1] * size % 16:
        return cache.update_conv_state(x, idx, state_idx=state_idx, conv_kernel_size=size)
    if not layer.is_conv_states_initialized[state_idx]:
        layer.lazy_initialization(conv_states=x, state_idx=state_idx, conv_kernel_size=size)
    if state_idx == 0:
        launch_rows(advance_length, 1, layer.cumulative_length_linear.view(1), x.size(-1))
    if layer.has_previous_state[state_idx]:
        full = torch.cat((layer.conv_states[state_idx], x), dim=-1)
    else:
        full = F.pad(x, (size - x.size(-1), 0)) if x.size(-1) < size else x
        layer.has_previous_state[state_idx] = True
    copy_state(layer.conv_states[state_idx], full[..., -size:])
    return full


def update_state(cache, x, idx):
    layer = dynamic_layer(cache, idx)
    if layer is None or not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.numel() % 16:
        return cache.update_recurrent_state(x, idx)
    if not layer.is_recurrent_states_initialized[0]:
        layer.lazy_initialization(recurrent_states=x, state_idx=0)
    dest = layer.recurrent_states[0]
    if dest.is_contiguous() and dest.dtype == x.dtype:
        copy_state(dest, x)
        return dest
    return cache.update_recurrent_state(x, idx)
