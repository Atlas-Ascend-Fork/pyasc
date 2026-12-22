# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card Qwen3-14B BF16 checkpoint geometry."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

HF_MAX_CONTEXT = 4224
PAGE = 128
# Logical (page, token, head, feature) strides of the two supported physical layouts.
KV_PAGE_STRIDES = ((131072, 1024, 128, 1), (131072, 128, 16384, 1))
PREFILL_ROWS = 1024


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 40
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False

    def validate(self) -> None:
        dimensions = (self.hidden_size, self.intermediate_size, self.num_hidden_layers, self.num_attention_heads,
                      self.num_key_value_heads, self.head_dim, self.vocab_size, self.max_position_embeddings)
        if any(value <= 0 for value in dimensions):
            raise ValueError("all model dimensions must be positive")
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for half-split RoPE")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("rms_norm_eps and rope_theta must be positive")

    @classmethod
    def from_checkpoint(cls, directory: Path) -> Qwen3Config:
        with (directory / "config.json").open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        if raw.get("model_type") != "qwen3":
            raise ValueError("checkpoint config.json must have model_type=qwen3")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError("only Qwen3 SwiGLU with hidden_act=silu is supported")
        if raw.get("rope_scaling"):
            raise ValueError("rope_scaling is not implemented")
        if raw.get("attention_bias") or raw.get("use_sliding_window"):
            raise ValueError("Expected bias-free full causal attention")
        required = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "vocab_size")
        missing = [name for name in required if name not in raw]
        if missing:
            raise ValueError(f"missing config keys: {', '.join(missing)}")
        values = {field.name: raw[field.name] for field in fields(cls) if field.name in raw}
        values["head_dim"] = raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"])
        config = cls(**values)
        config.validate()
        expected = (40, 5120, 17408, 40, 8, 128, 151936)
        actual = (config.num_hidden_layers, config.hidden_size, config.intermediate_size, config.num_attention_heads,
                  config.num_key_value_heads, config.head_dim, config.vocab_size)
        if actual != expected:
            raise ValueError(f"expected Qwen3-14B checkpoint shape {expected}, got {actual}")
        return config
