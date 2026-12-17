# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 image and video projections and variable-length vision attention."""

from itertools import accumulate, groupby
from types import MethodType

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from ..linear.split_projection import linear as split_linear
from .vision_gelu import gelu_table, vision_gelu
from .vision_norm import norm_forward, normalize
from .vision_position import add_positions, axial_table
from ..linear.vision_projection import cast_patches, product
from ..linear.vision_scores import visual_scores
from .vision_context import pack_value_tiles, visual_context
from .vision_rope import pack_visual_heads
from .vision_softmax import vision_softmax


def _linear(self, x):
    flat = x.reshape(1, -1, self.in_features)
    result = product(flat, self.weight.unsqueeze(0), self.pyasc_bias)
    return result.view(*x.shape[:-1], self.out_features)


def _patch_embed(self, pixels):
    # The processor already flattens each non-overlapping [C, 2, 16, 16] patch.
    weight = self.proj.weight.flatten(1)
    values = cast_patches(pixels.reshape(1, -1, weight.size(1)), weight.dtype)
    return product(values, weight.unsqueeze(0), self.pyasc_bias)[0]


def _attend(packed, cos, sin, segments, length, scaling, output=None):
    # vLLM-Ascend MMEncoderAttention pads 72-wide Qwen heads to 128 and
    # keeps the scaling from the original head size. Each frame attends separately.
    tiled = length >= 1024
    rotated = pack_visual_heads(packed, cos, sin, segments, length, include_value=not tiled)
    q, k = rotated[:2]
    _, heads, padded, _ = q.shape
    q, k = (t.view(-1, padded, 128) for t in (q, k))
    v = pack_value_tiles(packed, segments, length) if tiled else rotated[2].view(-1, padded, 128)
    if output is None:
        output = packed.new_empty((segments * length, heads * 72))
    # Four heads by 1024 queries use the same score storage as 16 heads by 256 queries.
    group, chunk = (4, 1024) if tiled else (len(q), 256)
    chunk = min(chunk, ((1 << 31) - 1) // (group * ((padded + 255) // 256 * 256)))
    for first in range(0, len(q), group):
        active = slice(first, first + group)
        queries, keys, values = q[active], k[active], v[active]
        for start in range(0, length, chunk):
            query = queries[:, start:min(start + chunk, length)]
            scores = visual_scores(query, keys, channels=72)
            stride = scores.size(-1)
            scores = scores.view(-1, len(query) if tiled else heads, query.size(1), stride)
            prob = vision_softmax(scores, scaling, valid_keys=length, inplace=True)
            visual_context(prob.view(len(query), query.size(1), stride), values, output, length, start,
                           first_head=first)
            del scores, prob
    return output


def _vision_attention(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
    lengths = kwargs.get("pyasc_vision_lengths")
    if lengths is None:
        lengths = cu_seqlens.diff().tolist()
    if (not lengths or self.training or position_embeddings is None
            or any(t.dtype != torch.float32 or t.shape != (len(hidden_states), 72) for t in position_embeddings)
            or len(hidden_states) * 3456 >= 1 << 31):
        return type(self).forward(self, hidden_states, cu_seqlens, position_embeddings, max_seqlen, **kwargs)
    packed = self.qkv(hidden_states)
    cos, sin = (t.contiguous() for t in position_embeddings)
    context = packed.new_empty((len(packed), 1152))
    start = 0
    for length, group in groupby(lengths):
        count = sum(1 for _ in group)
        stop = start + length * count
        _attend(packed[start:stop], cos[start:stop], sin[start:stop], count, length, self.scaling, context[start:stop])
        start = stop
    return self.proj(context)


def _vision_forward(self, hidden_states, grid_thw, **kwargs):
    grids = kwargs.pop("pyasc_grids", None)
    if grids is None:
        grids = grid_thw.tolist()
    lengths = [height * width for frames, height, width in grids for _ in range(frames)]
    override = any(
        kwargs.get(key) is not None
        for key in ("interp_indices", "interp_weights", "position_ids", "cu_seqlens", "max_seqlen"))
    capture = (kwargs.get("output_hidden_states", self.config.output_hidden_states)
               or kwargs.get("output_attentions", self.config.output_attentions)
               or not kwargs.get("return_dict", self.config.return_dict)
               or any(layer._forward_hooks or layer._forward_pre_hooks for layer in (*self.blocks, self.merger)))
    if (override or capture or self.training or not hasattr(self, "pyasc_axial_table") or not grids
            or any(min(t, h, w) < 1 or h % 2 or w % 2 for t, h, w in grids)):
        return type(self).forward(self, hidden_states, grid_thw, pyasc_vision_lengths=lengths, **kwargs)

    max_axis = max(max(h, w) for _, h, w in grids)
    if max_axis > len(self.pyasc_axial_table):
        self.pyasc_axial_table = axial_table(self.rotary_emb, max_axis)
    residual, angles = add_positions(self.patch_embed(hidden_states), self.pos_embed.weight, self.pyasc_axial_table,
                                     grids)
    starts = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=residual.device)
    delta = None
    for block in self.blocks:
        residual, normed = normalize(block.norm1, residual, delta)
        attended = block.attn(normed, starts, position_embeddings=angles, max_seqlen=max(lengths),
                              pyasc_vision_lengths=lengths, **kwargs)
        residual, normed = normalize(block.norm2, residual, attended)
        delta = block.mlp(normed)
    last, normed = normalize(self.merger.norm, residual, delta)
    merged = self.merger.linear_fc1(normed.reshape(-1, self.merger.hidden_size))
    merged = self.merger.linear_fc2(self.merger.act_fn(merged))
    return BaseModelOutputWithPooling(last_hidden_state=last, pooler_output=merged)


def image_features(self, pixel_values, image_grid_thw=None, **kwargs):
    if (self.training or image_grid_thw is None or set(kwargs) - {"return_dict"}
            or not kwargs.get("return_dict", self.config.return_dict)):
        return type(self).get_image_features(self, pixel_values, image_grid_thw, **kwargs)
    grids = image_grid_thw.tolist()
    encoded = self.visual(pixel_values, grid_thw=image_grid_thw, pyasc_grids=grids, **kwargs)
    area = self.visual.spatial_merge_size**2
    encoded.pooler_output = encoded.pooler_output.split([t * h * w // area for t, h, w in grids])
    return encoded


def _vision_block(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
    delta = self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens, position_embeddings=position_embeddings,
                      **kwargs)
    residual, normed = normalize(self.norm2, hidden_states, delta)
    return residual + self.mlp(normed)


@torch.no_grad()
def install_vision(vision):
    if (vision.config.hidden_size, vision.config.num_heads, vision.config.temporal_patch_size,
            vision.config.patch_size) != (1152, 16, 2, 16):
        return
    patch = vision.patch_embed
    if patch.proj.weight.device.type != "npu" or patch.proj.weight.dtype != torch.bfloat16:
        return
    patch.register_buffer("pyasc_bias", patch.proj.bias.detach().float(), persistent=False)
    patch.forward = MethodType(_patch_embed, patch)
    for layer in vision.modules():
        if isinstance(layer, torch.nn.Linear) and layer.in_features == 1152 and layer.bias is not None:
            layer.register_buffer("pyasc_bias", layer.bias.detach().float(), persistent=False)
            layer.forward = MethodType(_linear, layer)
        if isinstance(layer, torch.nn.Linear) and layer.in_features in (4304, 4608) and layer.bias is not None:
            layer.register_buffer("pyasc_bias", layer.bias.detach().float(), persistent=False)
            layer.forward = MethodType(split_linear, layer)
        if isinstance(layer, torch.nn.LayerNorm) and layer.normalized_shape == (1152, ):
            layer.register_buffer("pyasc_gamma", layer.weight.detach().float(), persistent=False)
            layer.register_buffer("pyasc_beta", layer.bias.detach().float(), persistent=False)
            layer.forward = MethodType(norm_forward, layer)
    for block in vision.blocks:
        block.attn.forward = MethodType(_vision_attention, block.attn)
        if hasattr(block.norm2, "pyasc_gamma"):
            block.forward = MethodType(_vision_block, block)
    if vision.config.hidden_act == "gelu_pytorch_tanh":
        table = gelu_table(patch.proj.weight, "tanh")
        for block in vision.blocks:
            activation = block.mlp.act_fn
            activation.register_buffer("pyasc_table", table, persistent=False)
            activation.forward = MethodType(vision_gelu, activation)
    activation = vision.merger.act_fn
    if isinstance(activation, torch.nn.GELU):
        activation.register_buffer("pyasc_table", gelu_table(patch.proj.weight, activation.approximate),
                                   persistent=False)
        activation.forward = MethodType(vision_gelu, activation)
    if (vision.num_grid_per_side == 48 and vision.interpolation_mode == "bilinear"
            and vision.interpolation_align_corners and vision.spatial_merge_size == 2
            and not vision.merger.use_postshuffle_norm and hasattr(vision.merger.norm, "pyasc_gamma")):
        # At the checkpoint processor's 16 Mi-pixel cap there are at most
        # 65,536 patches. Both spatial sides are multiples of the merge size.
        max_axis = 65536 // vision.spatial_merge_size
        vision.register_buffer("pyasc_axial_table", axial_table(vision.rotary_emb, max_axis), persistent=False)
    vision.forward = MethodType(_vision_forward, vision)
