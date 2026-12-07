# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3-14B checkpoint loading and projection layouts."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from qwen3_pyasc.model.config import Qwen3Config


@dataclass
class LayerWeights:
    input_norm: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o: torch.Tensor
    post_norm: torch.Tensor
    gate: torch.Tensor | None
    up: torch.Tensor | None
    down: torch.Tensor
    q_bias: torch.Tensor | None = None
    k_bias: torch.Tensor | None = None
    v_bias: torch.Tensor | None = None
    gate_up: torch.Tensor | None = None
    mlp_panel: int = 0
    qkv_panel_weight: torch.Tensor | None = None


@dataclass
class ModelWeights:
    embedding: torch.Tensor
    layers: list[LayerWeights]
    final_norm: torch.Tensor
    lm_head: torch.Tensor
    projection_layout: str = 'oi'


class SafetensorsStore:
    """Read one tensor at a time, avoiding a second full CPU model copy."""

    def __init__(self, directory: Path, tensors=None):
        self.directory = directory.resolve()
        self.tensors = iter(tensors) if tensors is not None else None
        self.pending = {}
        index_path = self.directory / "model.safetensors.index.json"
        if index_path.is_file():
            with index_path.open("r", encoding="utf-8") as stream:
                mapping = json.load(stream)["weight_map"]
            self.mapping = {name: self._safe_path(filename) for name, filename in mapping.items()}
        else:
            self.mapping = {}
            for path in sorted(self.directory.glob("*.safetensors")):
                from safetensors import safe_open
                with safe_open(str(path), framework="pt", device="cpu") as stream:
                    for name in stream.keys():
                        if name in self.mapping:
                            raise ValueError(f"duplicate checkpoint tensor: {name}")
                        self.mapping[name] = path
        if not self.mapping:
            raise FileNotFoundError(f"no safetensors checkpoint found in {self.directory}")

    def _safe_path(self, filename: str) -> Path:
        path = (self.directory / filename).resolve()
        if not path.is_relative_to(self.directory) or not path.is_file():
            raise FileNotFoundError(f"invalid checkpoint shard: {filename}")
        return path

    def has(self, name: str) -> bool:
        return name in self.mapping

    def get(self, name: str) -> torch.Tensor:
        if name not in self.mapping:
            raise KeyError(f"missing checkpoint tensor: {name}")
        if self.tensors is not None:
            # vLLM supplies CPU tensors in shard order. Release each tensor as the model packs it.
            if name in self.pending:
                return self.pending.pop(name)
            for key, value in self.tensors:
                if key == name:
                    return value
                if key in self.mapping:
                    self.pending[key] = value
            raise KeyError(f"missing tensor in weight iterator: {name}")
        from safetensors import safe_open
        with safe_open(str(self.mapping[name]), framework="pt", device="cpu") as stream:
            return stream.get_tensor(name)


def _to_device(tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device,
               name: str) -> torch.Tensor:
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    return tensor.to(device=device, dtype=dtype).contiguous()


def load_weights(directory: Path, config: Qwen3Config, device: torch.device, *, projection_layout: str = 'oi',
                 join_gate_up=None, tensors=None, _projection_transform=None, _tensor_observer=None) -> ModelWeights:
    if projection_layout not in ('oi', 'io', 'nz'):
        raise ValueError('projection_layout must be oi, io or nz')
    store = SafetensorsStore(directory) if tensors is None else SafetensorsStore(directory, tensors)
    hidden, intermediate = config.hidden_size, config.intermediate_size
    q_width = config.num_attention_heads * config.head_dim
    kv_width = config.num_key_value_heads * config.head_dim
    eligible = (projection_layout == 'nz' and torch.device(device).type == 'npu'
                and (hidden, intermediate) == (5120, 17408) and _tensor_observer is None
                and _projection_transform is None)
    if join_gate_up is None:
        join_gate_up = eligible and os.environ.get('PYASC_NUMERICS') == 'hf'
    if join_gate_up and not eligible:
        raise ValueError('Joined gate/up requires full-width NPU BF16 NZ weights')

    panel = 512 if join_gate_up else 0

    def load_gate_up(prefix):
        from qwen3_pyasc.kernels.gemm.panel_mlp import pack_weight
        packed = torch.empty((2 * intermediate, hidden), dtype=torch.bfloat16, device='cpu')
        for i, role in enumerate(('gate', 'up')):
            name = prefix + role + '_proj.weight'
            weight = store.get(name)
            if weight.shape != (intermediate, hidden):
                raise ValueError(f'Unexpected projection shape for {name}')
            packed[i * intermediate:(i + 1) * intermediate].copy_(pack_weight(weight, panel))
        return packed.to(device)

    def get(name: str, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        value = store.get(name)
        if tuple(value.shape) != shape:
            raise ValueError(f'{name} has shape {tuple(value.shape)}, expected {shape}')
        projections = ('q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight', 'gate_proj.weight',
                       'up_proj.weight', 'down_proj.weight')
        if projection_layout == 'io' and name.endswith(projections):
            value, shape = value.T.contiguous(), (shape[1], shape[0])
        if panel and name.endswith('down_proj.weight'):
            from qwen3_pyasc.kernels.gemm.panel_mlp import pack_weight
            value = pack_weight(value.to(torch.bfloat16), panel)
        elif projection_layout == 'nz' and (name.endswith(projections) or name == 'lm_head.weight'):
            from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import pack_weight_nz_cpu
            value = pack_weight_nz_cpu(value.to(torch.bfloat16))
        if _projection_transform is not None and name.endswith(projections):
            value = _projection_transform(name, value)
            if value.dtype not in (torch.bfloat16, torch.int8):
                raise TypeError('projection conversion must produce BF16 or INT8')
            dtype = value.dtype
        if _tensor_observer is not None:
            _tensor_observer(name, value.to(dtype=dtype).contiguous())
        return _to_device(value, shape, dtype, device, name)

    def optional(name: str, shape: tuple[int, ...]) -> torch.Tensor | None:
        return get(name, shape, torch.float32) if store.has(name) else None

    embedding = get("model.embed_tokens.weight", (config.vocab_size, hidden))
    layers = []
    for layer_index in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_index}."
        attn = prefix + "self_attn."
        mlp = prefix + "mlp."
        layers.append(
            LayerWeights(
                input_norm=get(prefix + "input_layernorm.weight", (hidden, ), torch.float32),
                q=get(attn + "q_proj.weight", (q_width, hidden)),
                k=get(attn + "k_proj.weight", (kv_width, hidden)),
                v=get(attn + "v_proj.weight", (kv_width, hidden)),
                q_norm=get(attn + "q_norm.weight", (config.head_dim, ), torch.float32),
                k_norm=get(attn + "k_norm.weight", (config.head_dim, ), torch.float32),
                o=get(attn + "o_proj.weight", (hidden, q_width)),
                post_norm=get(prefix + "post_attention_layernorm.weight", (hidden, ), torch.float32),
                gate=None if join_gate_up else get(mlp + "gate_proj.weight", (intermediate, hidden)),
                up=None if join_gate_up else get(mlp + "up_proj.weight", (intermediate, hidden)),
                gate_up=load_gate_up(mlp) if join_gate_up else None,
                mlp_panel=panel,
                down=get(mlp + "down_proj.weight", (hidden, intermediate)),
                q_bias=optional(attn + "q_proj.bias", (q_width, )),
                k_bias=optional(attn + "k_proj.bias", (kv_width, )),
                v_bias=optional(attn + "v_proj.bias", (kv_width, )),
            ))
    final_norm = get("model.norm.weight", (hidden, ), torch.float32)
    if store.has("lm_head.weight"):
        lm_head = get("lm_head.weight", (config.vocab_size, hidden))
    elif config.tie_word_embeddings:
        lm_head = embedding
    else:
        raise KeyError("missing lm_head.weight and tie_word_embeddings is false")
    return ModelWeights(embedding, layers, final_norm, lm_head, projection_layout)


def random_weights(config: Qwen3Config, device: torch.device, seed: int = 42) -> ModelWeights:
    """Small deterministic weights for the simulator and Torch cross-check."""
    generator = torch.Generator().manual_seed(seed)
    hidden, intermediate = config.hidden_size, config.intermediate_size
    kv_width = config.num_key_value_heads * config.head_dim

    def weight(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)

    def norm(size: int) -> torch.Tensor:
        return (1 + torch.randn(size, generator=generator) * 0.01).to(device=device)

    layers = [
        LayerWeights(norm(hidden), weight(hidden, hidden), weight(kv_width, hidden), weight(kv_width, hidden),
                     norm(config.head_dim), norm(config.head_dim), weight(hidden, hidden), norm(hidden),
                     weight(intermediate, hidden), weight(intermediate, hidden), weight(hidden, intermediate))
        for _ in range(config.num_hidden_layers)
    ]
    return ModelWeights(weight(config.vocab_size, hidden), layers, norm(hidden), weight(config.vocab_size, hidden))
