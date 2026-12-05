# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 prompt positions and cached generation position updates."""
from types import MethodType

import asc
import asc.runtime.config as config
import torch
from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prompt_positions(mask: asc.GlobalAddress, delta: asc.GlobalAddress, output: asc.GlobalAddress, stride: int,
                     length: int, masked: asc.ConstExpr[bool], shifted: asc.ConstExpr[bool], start: int):
    batch = asc.get_block_idx() + start
    src, offset, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(mask + batch * length)
    offset.set_global_buffer(delta)
    dst.set_global_buffer(output + batch * stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 32)
    state = buf.get(asc.int64)
    state.set_value(0, 0)
    for i in asc.range(length):
        pos = i.cast(asc.int64)
        if masked:
            flag = src.get_value(i)
            state.set_value(0, state.get_value(0) + flag)
            pos = state.get_value(0) - 1 if flag != 0 else state.get_value(0) * 0
        if shifted:
            pos = pos + offset.get_value(batch)
        dst.set_value(i, pos)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def extend_positions(source: asc.GlobalAddress, output: asc.GlobalAddress, length: int, count: int, stride: int,
                     start: int):
    row = asc.get_block_idx() + start
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(source + row * length)
    out.set_global_buffer(output + row * stride)
    last = inp.get_value(length - 1)
    for i in asc.range(length):
        out.set_value(i, inp.get_value(i))
    for i in asc.range(count):
        out.set_value(length + i, last + i + 1)


def initial_positions(self, inputs_tensor, model_kwargs):
    ids = model_kwargs.get("input_ids")
    if ids is not None and ids.shape[1]:
        inputs_tensor = ids
    mask = model_kwargs.get("attention_mask")
    cache = model_kwargs.get("cache")
    past = int(cache.get_seq_length()) if cache is not None else 0
    types = model_kwargs.get("mm_token_type_ids")
    delta = self.model.rope_deltas
    shifted = bool(past and delta is not None and (types is None or not types[:, past:].any().item()))
    batch, length = mask.shape if mask is not None else (1, inputs_tensor.size(1) + past)
    if shifted and delta.numel() > batch and mask is None:
        batch = delta.numel()
    # Scalar GM stores from different AIVs must not share a device cache line.
    stride = (length + 63) // 64 * 64
    text = inputs_tensor.new_empty((batch, stride), dtype=torch.int64)
    src = mask.long().contiguous() if mask is not None else text
    off = delta.reshape(-1).expand(batch).contiguous() if shifted else text
    launch_rows(prompt_positions, batch, src, off, text, stride, length, mask is not None, shifted)
    text = text[:, :length].unsqueeze(0)
    if shifted:
        return text
    if (inputs_tensor.ndim == 2 and inputs_tensor.dtype in (torch.int32, torch.int64) and types is not None
            and (model_kwargs.get("image_grid_thw") is not None or model_kwargs.get("video_grid_thw") is not None)):
        kwargs = {k: v for k, v in model_kwargs.items() if k != "input_ids"}
        vision, self.model.rope_deltas = self.model.get_rope_index(inputs_tensor, **kwargs)
    else:
        vision = text.expand(3, -1, -1)
        self.model.rope_deltas = inputs_tensor.new_zeros((inputs_tensor.size(0), 1), dtype=torch.long)
    return torch.cat((text, vision), dim=0)


def update_positions(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
    key = "decoder_position_ids" if is_encoder_decoder else "position_ids"
    pos = model_kwargs.get(key)
    # Let the generation library update cache, masks and token types in its usual order.
    if pos is None:
        return self.pyasc_update_kwargs(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)
    result = self.pyasc_update_kwargs(outputs, {k: v
                                                for k, v in model_kwargs.items()
                                                if k != key}, is_encoder_decoder, num_new_tokens)
    length = pos.size(-1)
    end = length + num_new_tokens
    stride = (end + 63) // 64 * 64
    expanded = pos.new_empty((*pos.shape[:-1], stride))
    launch_rows(extend_positions, pos.numel() // length, pos.contiguous(), expanded, length, num_new_tokens, stride)
    result[key] = expanded[..., :end]
    model_kwargs.update(result)
    return model_kwargs


def install_generation_positions(model):
    if not hasattr(model, "pyasc_update_kwargs"):
        model.pyasc_update_kwargs = model._update_model_kwargs_for_generation
    model._prepare_position_ids_for_generation = MethodType(initial_positions, model)
    model._update_model_kwargs_for_generation = MethodType(update_positions, model)
