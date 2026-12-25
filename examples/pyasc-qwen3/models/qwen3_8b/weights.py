# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream HF safetensors into the packed QKV and gate/up layouts used by the kernels."""

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from kernels.gemm.prefill_matmul import pack_nz
from .config import Qwen3Config


@dataclass
class LayerWeights:
    input_norm: torch.Tensor
    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    output: torch.Tensor
    post_norm: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor


@dataclass
class Weights:
    config: Qwen3Config
    embedding: torch.Tensor
    layers: list[LayerWeights]
    norm: torch.Tensor
    lm_head: torch.Tensor
    nz: bool = False


def load(directory, device="npu", *, nz=True):
    directory = Path(directory)
    cfg = Qwen3Config.load(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {s: stack.enter_context(safe_open(directory / s, framework="pt")) for s in set(index.values())}

        def read(name):
            full = name + ".weight"
            return shards[index[full]].get_tensor(full)

        def weight(name):
            return read(name).to(device=device, dtype=torch.bfloat16)

        def projection(*names):
            data = read(names[0]) if len(names) == 1 else torch.cat([read(name) for name in names])
            data = data.to(dtype=torch.bfloat16)
            # Reorder on the host so the card only holds one copy of the weights.
            return (pack_nz(data) if nz else data).to(device=device)

        layers = []
        # Qwen3-8B has 36 transformer layers.
        for i in range(36):
            root = f"model.layers.{i}."
            attn = root + "self_attn."
            mlp = root + "mlp."
            layers.append(
                LayerWeights(
                    weight(root + "input_layernorm"),
                    projection(attn + "q_proj", attn + "k_proj", attn + "v_proj"),
                    weight(attn + "q_norm"),
                    weight(attn + "k_norm"),
                    projection(attn + "o_proj"),
                    weight(root + "post_attention_layernorm"),
                    projection(mlp + "gate_proj", mlp + "up_proj"),
                    projection(mlp + "down_proj"),
                ))
        return Weights(cfg, weight("model.embed_tokens"), layers, weight("model.norm"), projection("lm_head"), nz)
