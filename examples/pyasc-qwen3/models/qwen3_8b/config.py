# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Configuration of the single-card Qwen3-8B text forward."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Qwen3Config:
    max_position_embeddings: int
    rope_theta: float

    @classmethod
    def load(cls, directory):
        cfg = json.loads((Path(directory) / "config.json").read_text())
        required = dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, intermediate_size=12288,
                        num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                        rms_norm_eps=1e-6, attention_bias=False, hidden_act="silu", tie_word_embeddings=False)
        for name, expected in required.items():
            if cfg.get(name) != expected:
                raise ValueError(f"Expected {name}={expected!r} in Qwen3-8B checkpoint")
        if cfg.get("use_sliding_window") or cfg.get("rope_scaling"):
            raise ValueError("This forward requires full attention and the standard rotary embedding")
        return cls(cfg["max_position_embeddings"], cfg["rope_theta"])

    def rotary_table(self, length, device):
        if not 0 < length <= self.max_position_embeddings:
            raise ValueError("Rotary table length exceeds model context or is empty")
        # head_dim = 128 (64 frequency pairs); store 64 cosines followed by 64 sines in BF16.
        inv_freq = self.rope_theta**(-torch.arange(0, 128, 2, dtype=torch.float32) / 128)
        angles = torch.arange(length, dtype=torch.float32)[:, None] * inv_freq
        return torch.cat((angles.cos(), angles.sin()), dim=1).to(device=device, dtype=torch.bfloat16)
