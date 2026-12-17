# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gather a text token's embedding and rotary values for the four residual streams."""

import asc
import torch
from asc.runtime import config
from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _text_rows(
    tokens: asc.GlobalAddress,
    positions: asc.GlobalAddress,
    table: asc.GlobalAddress,
    rope: asc.GlobalAddress,
    mask: asc.GlobalAddress,
    residual: asc.GlobalAddress,
    cosine: asc.GlobalAddress,
    sine: asc.GlobalAddress,
    ple: asc.GlobalAddress,
    length: int,
    stride: int,
    first: int,
    total: int,
    vocab: asc.ConstExpr[int],
    limit: asc.ConstExpr[int],
    masked: asc.ConstExpr[bool],
    eos: asc.ConstExpr[int],
):
    row = first + asc.get_block_idx()
    ids, pos, emb, angles = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    out, cos, sin = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids.set_global_buffer(tokens)
    pos.set_global_buffer(positions)
    token = ids.get_value(row)
    index = pos.get_value((row // length) * stride + row % length)
    if (token < 0 or token >= vocab) or (index < 0 or index >= limit):
        asc.trap()
    else:
        emb.set_global_buffer(table + token.cast(asc.int32) * 2048)
        angles.set_global_buffer(rope + index.cast(asc.int32) * 128)
        out.set_global_buffer(residual + row * 8192)
        cos.set_global_buffer(cosine + row * 64)
        sin.set_global_buffer(sine + row * 64)
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (4352 B): 2048-bf16 token embedding (4096 B) + 128-bf16 RoPE cos/sin pair (256 B).
        pipe.init_buffer(buf, 4352)
        data = buf.get(asc.bfloat16)
        freq = data[2048:]
        asc.data_copy(data, emb, count=2048)
        asc.data_copy(freq, angles, count=128)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        for slot in asc.static_range(4):
            asc.data_copy(out[slot * 2048:], data, count=2048)
        asc.data_copy(cos, freq, count=64)
        asc.data_copy(sin, freq[64:], count=64)
        # One core writes each 128-byte group of PLE IDs, including the partial tail.
        if masked and row % 16 == 0:
            valid, ple_ids = asc.GlobalTensor(), asc.GlobalTensor()
            valid.set_global_buffer(mask)
            ple_ids.set_global_buffer(ple + row)
            output_ids = buf.get(asc.int64)
            n = (total - row).min(16)
            asc.set_flag(asc.HardEvent.MTE3_S, 0)
            asc.wait_flag(asc.HardEvent.MTE3_S, 0)
            for i in asc.range(n):
                val = ids.get_value(row + i)
                if valid.get_value(row + i) == 0:
                    val = val * 0 + eos
                output_ids.set_value(i, val)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(ple_ids, output_ids, asc.DataCopyExtParams(1, n * 8, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _last_hidden(src: asc.GlobalAddress, dst: asc.GlobalAddress, stride: int):
    row = asc.get_block_idx()
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + row * stride)
    out.set_global_buffer(dst + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (4096 B): single 2048-bf16 hidden row for last-token gather.
    pipe.init_buffer(buf, 4096)
    data = buf.get(asc.bfloat16)
    asc.data_copy(data, inp, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, data, count=2048)


def last_hidden(hidden):
    last = hidden[:, -1:]
    if last.is_contiguous():
        return last
    result = hidden.new_empty((hidden.size(0), 1, 2048))
    launch(_last_hidden, len(result), (last, result), (), dimensions=(last.stride(0), ))
    return result


def install_rope_table(text):
    weight = text.embed_tokens.weight
    if (text.config.rope_parameters.get("rope_type") != "default" or weight.dtype != torch.bfloat16
            or not weight.is_contiguous() or weight.size(1) != 2048 or weight.numel() > 1 << 31):
        return
    # Static checkpoint frequencies are shared by every request and stream.
    # Build them once, bounding temporary FP32 storage to a single window.
    length = text.config.max_position_embeddings
    table = weight.new_empty((length, 128))
    for begin in range(0, length, 8192):
        end = min(begin + 8192, length)
        positions = torch.arange(begin, end, device=weight.device).view(1, 1, -1)
        cos, sin = text.rotary_emb(weight, positions)
        if (cos.shape != (1, end - begin, 64) or sin.shape != cos.shape or cos.dtype != table.dtype
                or sin.dtype != table.dtype):
            return
        torch.cat((cos, sin), dim=-1, out=table[None, begin:end])
    text.register_buffer("pyasc_text_rope", table, persistent=False)


def gather_text(weight, tokens, positions, mask, table, eos):
    tokens = tokens.contiguous()
    rows = tokens.numel()
    hidden = weight.new_empty((*tokens.shape, 8192))
    cos = weight.new_empty((*tokens.shape, 64))
    sin = torch.empty_like(cos)
    ple_ids = tokens if mask is None else torch.empty_like(tokens)
    valid = tokens if mask is None else mask.contiguous()
    if mask is not None and mask.dtype == torch.bool:
        valid = valid.view(torch.uint8)
    constants = (len(weight), len(table), mask is not None, eos)
    for first in range(0, rows, 65535):
        launch(
            _text_rows,
            min(rows - first, 65535),
            (tokens, positions, weight, table, valid, hidden, cos, sin, ple_ids),
            constants,
            dimensions=(positions.size(1), positions.stride(0), first, rows),
        )
    return hidden, (cos, sin), ple_ids


def text_forward(text, tokens, positions, masks, cache):
    conv_mask = masks["linear_attention"]
    eos = text.config.eos_token_id
    hidden, angles, ple_ids = gather_text(
        text.embed_tokens.weight,
        tokens,
        positions,
        conv_mask,
        text.pyasc_text_rope,
        eos[0] if isinstance(eos, list) else eos,
    )
    return apply_decoder_layers(text, hidden, angles, ple_ids, masks, cache)


def apply_decoder_layers(text, hidden, angles, ple_ids, masks, cache):
    for layer in text.layers:
        hidden = layer(
            hidden,
            position_embeddings=angles,
            attention_mask=masks["indexed_attention"],
            conv_mask=masks["linear_attention"],
            cache=cache,
            ple_input_ids=ple_ids,
        )
    return text.hyper_connection_mixer(hidden)
