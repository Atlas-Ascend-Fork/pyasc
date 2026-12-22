# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream HF tensors into the layouts consumed by the BF16 layer."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from qwen3_14b.config import Qwen3Config
from qwen3_14b.kernels.gemm.panel_projection import pack_weight, pack_weight_nz_cpu


@dataclass
class Layer:
    input_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    qkv: torch.Tensor
    output: torch.Tensor
    post_norm: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor


@dataclass
class Weights:
    config: Qwen3Config
    embedding: torch.Tensor
    layers: list[Layer]
    norm: torch.Tensor
    head: torch.Tensor


def load(directory, device):
    root = Path(directory).resolve()
    config = Qwen3Config.from_checkpoint(root)
    if config.tie_word_embeddings:
        raise ValueError("Expected independent embedding and LM head weights")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf-8") as f:
            shards = json.load(f)["weight_map"]
    else:
        shards = {}
        for path in sorted(root.glob("*.safetensors")):
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key in shards:
                        raise ValueError(f"Duplicate checkpoint tensor: {key}")
                    shards[key] = path.name
    if not shards:
        raise FileNotFoundError(f"No safetensors weights in {root}")

    def read(name, shape):
        key = name + ".weight"
        path = (root / shards[key]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Shard path outside checkpoint: {key}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            value = f.get_tensor(key)
        if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 {shape} for {key}, got {value.dtype} {tuple(value.shape)}")
        return value

    def norm(name, width):
        return read(name, (width, )).to(device=device, dtype=torch.float32)

    def panels(prefix, entries, width):
        # All joins are on full output panels. Allocate only one joined host tensor.
        result = torch.empty((sum(size for _, size in entries), width), dtype=torch.bfloat16, device="cpu")
        start = 0
        for name, size in entries:
            result[start:start + size].copy_(pack_weight(read(prefix + name, (size, width)), 512))
            start += size
        return result.to(device)

    h, mid = config.hidden_size, config.intermediate_size
    kv = config.num_key_value_heads * config.head_dim
    layers = []
    for i in range(config.num_hidden_layers):
        prefix = f"model.layers.{i}."
        attn, mlp = prefix + "self_attn.", prefix + "mlp."
        layers.append(
            Layer(norm(prefix + "input_layernorm", h), norm(attn + "q_norm", 128), norm(attn + "k_norm", 128),
                  panels(attn, (("q_proj", h), ("k_proj", kv), ("v_proj", kv)), h),
                  pack_weight_nz_cpu(read(attn + "o_proj", (h, h))).to(device),
                  norm(prefix + "post_attention_layernorm", h), panels(mlp, (("gate_proj", mid), ("up_proj", mid)), h),
                  pack_weight(read(mlp + "down_proj", (h, mid)), 512).to(device)))
    shape = (config.vocab_size, h)
    return Weights(config,
                   read("model.embed_tokens", shape).to(device), layers, norm("model.norm", h),
                   pack_weight(read("lm_head", shape), 128).to(device))
