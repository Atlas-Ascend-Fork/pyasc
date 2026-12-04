# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Top-k generation selector with an explicitly replayable host random stream."""
import math
import torch


class TopKSampler:
    """Select on NPU; draw from copied candidates using a fixed CPU RNG stream."""

    def __init__(self, *, seed=19, k=32, temperature=1.0, real_vocab=151936):
        if k not in (1, 32) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('require k=1 or 32 and finite positive temperature')
        self.k, self.temperature, self.real_vocab = k, temperature, real_vocab
        self.generator = torch.Generator().manual_seed(seed)
        self.records = []

    def select(self, logits):
        from qwen3_pyasc.kernels.topk_ops import topk_select_fwd
        batch = logits.shape[0]
        control = torch.tensor([batch, self.k], dtype=torch.int32, device=logits.device)
        values, indices = topk_select_fwd(logits, control, real_vocab=self.real_vocab)
        scores, candidates = values.detach().cpu(), indices.detach().cpu()
        uniforms = torch.rand(batch, dtype=torch.float64, generator=self.generator)
        selected = torch.zeros(batch, 8, dtype=torch.int32)
        for row in range(batch):
            if not torch.isfinite(scores[row, :self.k]).all():
                raise ValueError('non-finite top-k candidate')
            probabilities = torch.softmax(scores[row, :self.k].double() / self.temperature, dim=0)
            cdf = probabilities.cumsum(0)
            column = int(torch.searchsorted(cdf, uniforms[row], right=False).clamp_max(self.k - 1))
            token = int(candidates[row, column])
            if not 0 <= token < self.real_vocab:
                raise ValueError('invalid top-k candidate ID')
            selected[row, 0] = token
        self.records.append(
            dict(k=self.k, temperature=self.temperature, values=scores, candidates=candidates, uniforms=uniforms,
                 sampled_ids=selected.clone()))
        return selected.to(logits.device)
