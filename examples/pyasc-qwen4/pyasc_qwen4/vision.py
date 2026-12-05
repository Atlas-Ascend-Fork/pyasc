# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Inference for the Qwen4-35B-A3B patch embedder, 27 ViT blocks and spatial merger."""
import ctypes
import math
from types import MethodType

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from .vision_grid import frame_layout, grid_features

from .projection import _pack_k_parts, matmul_kernel, plan, sum_k_partials
from .qsa_softmax import probabilities
from .vision_kernels import launch_rows, scale_scores, vision_gelu, vision_norm, vision_projection, vision_residual
from .vision_position import interpolate_position, phase_table, rotary_factors, rotate_qk


def cube_product(a, bt, dtype):
    """Batched A @ B.T. Return the padded output so vector epilogues have aligned rows."""
    batch, m, k = a.shape
    n = bt.size(1)
    pm, pn, pk = (v + (-v % 16) for v in (m, n, k))
    if (pm, pk) != (m, k):
        a = F.pad(a, (0, pk - k, 0, pm - m))
    if (pn, pk) != (n, k):
        bt = F.pad(bt, (0, pk - k, 0, pn - n))
    out = a.new_empty((batch, pm, pn), dtype=dtype)
    tiling = plan(pm, pn, pk, output_dtype=dtype)
    stream = ctypes.c_void_p(torch.npu.current_stream(a.device).npu_stream)
    workspace = a.new_empty(16 << 20, dtype=torch.uint8)
    matmul_kernel[batch * tiling.used_core_num, stream](a.contiguous(), bt.contiguous(), out, tiling, workspace)
    return out


def biased_projection(x, weight, bias):
    rows, k = x.shape
    n = weight.size(0)
    # 950PR MatMulV3 partitions K on these narrow visual output grids.
    width = k
    if (n, k) == (1152, 4304) and rows <= 512:
        width = 861 if rows <= 256 else 2152
    elif (n, k) == (2048, 4608) and rows <= 256:
        width = 1536
    parts = (k + width - 1) // width
    m = rows + (-rows % 16)
    if parts > 1:
        a = _pack_k_parts(x, width, parts)
        w = _pack_k_parts(weight, width, parts)
        # Only the first K partition starts its FP32 accumulator at the bias.
        bias = F.pad(bias.float(), (0, n))
    else:
        a = F.pad(x, (0, 0, 0, m - rows)) if m != rows else x
        w = weight
        bias = bias.float()
    out = x.new_empty((parts, m, n), dtype=torch.float32 if parts > 1 else x.dtype)
    tiling = plan(m, n, a.size(-1), output_dtype=out.dtype, with_bias=True)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    workspace = x.new_empty(16 << 20, dtype=torch.uint8)
    vision_projection[parts * tiling.used_core_num, stream](a.contiguous(), w.contiguous(), out, bias, tiling,
                                                            workspace)
    if parts == 1:
        return out[0, :rows]
    result = x.new_empty((rows, n))
    tile = math.gcd(256, n)
    sum_k_partials[result.numel() // tile, stream](out, result, m * n, parts, tile)
    return result


def patch_forward(self, hidden_states):
    weight = self.proj.weight.flatten(1)
    return biased_projection(hidden_states.reshape(-1, weight.size(1)).to(weight.dtype), weight, self.proj.bias)


def linear_forward(self, x):
    return biased_projection(x, self.weight, self.bias)


def norm_forward(self, x):
    out = torch.empty_like(x)
    launch_rows(vision_norm, len(x), x.contiguous(), self.weight, self.bias, out, self.eps, x.size(-1))
    return out


def gelu(x, approximate):
    out = torch.empty_like(x)
    tile = math.gcd(x.numel(), 512)
    launch_rows(vision_gelu, x.numel() // tile, x, out, approximate, tile)
    return out


def mlp_forward(self, x):
    return self.linear_fc2(gelu(self.linear_fc1(x), approximate=True))


def merger_forward(self, x):
    # The processor already places the four patches of each 2x2 cell consecutively.
    x = self.norm(x).reshape(-1, self.hidden_size)
    return self.linear_fc2(gelu(self.linear_fc1(x), approximate=False))


def frame_attention(q, k, v, scale):
    # The query tiles share the same complete frame of keys. Limit the score workspace
    # for large rectangular images without introducing cross-frame attention.
    q, k, vt = q.transpose(0, 1), k.transpose(0, 1), v.permute(1, 2, 0)
    length = k.size(1)
    tiles = []
    for query in q.split(256, dim=1):
        scores = cube_product(query, k, torch.bfloat16)
        tile = math.gcd(scores.numel(), 512)
        launch_rows(scale_scores, scores.numel() // tile, scores, scale, tile)
        prob = probabilities(scores[:, :query.size(1), :length])
        values = cube_product(prob, vt, torch.bfloat16)
        tiles.append(values[:, :query.size(1), :v.size(-1)])
    return torch.cat(tiles, dim=1).transpose(0, 1)


def attention_forward(self, hidden_states, cu_seqlens, position_embeddings=None, frame_lengths=None, **kwargs):
    qkv = self.qkv(hidden_states).reshape(-1, 3, self.num_heads, self.head_dim)
    if position_embeddings[0].size(-1) == self.head_dim:
        position_embeddings = tuple(F.pad(t[:, :36].float(), (0, 12)) for t in position_embeddings)
    q, k = rotate_qk(qkv, position_embeddings)
    lengths = frame_lengths if frame_lengths is not None else cu_seqlens.diff().tolist()
    frames = zip(q.split(lengths), k.split(lengths), qkv[:, 2].split(lengths))
    output = torch.cat([frame_attention(qi, ki, vi, self.scaling) for qi, ki, vi in frames])
    return self.proj(output.reshape(len(hidden_states), -1))


def residual(x, update):
    out = torch.empty_like(x)
    launch_rows(vision_residual, len(x), x, update, out, x.size(-1))
    return out


def block_forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
    update = self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings, **kwargs)
    x = residual(hidden_states, update)
    return residual(x, self.mlp(self.norm2(x)))


@merge_with_config_defaults
@capture_outputs
def tower_forward(self, hidden_states, grid_thw, **kwargs):
    indices = kwargs.pop("interp_indices", None)
    weights = kwargs.pop("interp_weights", None)
    positions = kwargs.pop("position_ids", None)
    cu, extent, max_len = frame_layout(grid_thw, len(hidden_states))
    supplied_cu = kwargs.pop("cu_seqlens", None)
    if supplied_cu is not None:
        cu = supplied_cu
    bounds = cu.tolist()
    lengths = [right - left for left, right in zip(bounds, bounds[1:])]
    if supplied_cu is not None:
        max_len = max(lengths, default=0)
    max_len = kwargs.pop("max_seqlen", max_len)
    if positions is not None:
        extent = None
    if indices is None or weights is None or positions is None:
        ix, coeff, xy = grid_features(grid_thw, len(hidden_states), self.num_grid_per_side, self.spatial_merge_size)
        if indices is None or weights is None:
            indices, weights = ix, coeff
        if positions is None:
            positions = xy
    x = self.patch_embed(hidden_states)
    pos = torch.empty_like(x)
    launch_rows(interpolate_position, len(x), self.pos_embed.weight,
                indices.int().contiguous(),
                weights.float().contiguous(), pos, x.size(-1))
    x = residual(x, pos)
    factors = rotary_factors(self.rotary_emb, positions, extent)
    for block in self.blocks:
        x = block(x, cu_seqlens=cu, position_embeddings=factors, frame_lengths=lengths, max_seqlen=max_len, **kwargs)
    return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.merger(x))


def install_vision(tower):
    cfg = tower.config
    geometry = (cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.intermediate_size, cfg.out_hidden_size, cfg.in_channels,
                cfg.temporal_patch_size, cfg.patch_size, cfg.spatial_merge_size, cfg.hidden_act)
    if geometry != (27, 1152, 16, 4304, 2048, 3, 2, 16, 2, "gelu_pytorch_tanh") or tower.merger.use_postshuffle_norm:
        raise ValueError(f"Unsupported Qwen4 vision configuration {geometry}")
    rotary = tower.rotary_emb
    # The shipped image/video processors cap the spatial pixel area at 16/24 Mi pixels.
    # With at least one complete merge group on the short axis this bounds the long axis.
    processor_max_area = 24 * 1024 * 1024
    extent = max(tower.num_grid_per_side, processor_max_area // (cfg.patch_size**2 * cfg.spatial_merge_size))
    rotary.register_buffer("pyasc_phases", phase_table(rotary, extent), persistent=False)
    tower.forward = MethodType(tower_forward, tower)
    tower.patch_embed.forward = MethodType(patch_forward, tower.patch_embed)
    tower.merger.forward = MethodType(merger_forward, tower.merger)
    for block in tower.blocks:
        block.forward = MethodType(block_forward, block)
        block.attn.forward = MethodType(attention_forward, block.attn)
        block.mlp.forward = MethodType(mlp_forward, block.mlp)
    for module in tower.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = MethodType(linear_forward, module)
        elif isinstance(module, torch.nn.LayerNorm):
            module.forward = MethodType(norm_forward, module)
