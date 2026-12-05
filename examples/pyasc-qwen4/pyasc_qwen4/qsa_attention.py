# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Grouped QK, row softmax and PV for the 256-wide QSA heads."""

import torch
from .bf16_math import binary
from .vision_kernels import launch_rows, scale_scores

from .projection import projection
from .qsa_softmax import probabilities


def attention(q, k, v, mask, scaling):
    batch, heads, nq, width = q.shape
    nk = k.size(-2)
    if (heads, k.size(1), width) != (16, 2, 256):
        raise ValueError("Expected Qwen4 16:2 grouped query attention with head width 256")
    # Eight query heads share one matrix of keys and one matrix of values.
    # Qwen3's Cube projection preserves the BF16 rounding of both eager BMMs.
    queries = q.reshape(batch * 2, 8 * nq, width)
    keys = k.reshape(batch * 2, nk, width)
    scores = torch.stack([projection(query, key) for query, key in zip(queries, keys)])
    # Sixteen heads make the flattened BF16 score tensor DMA-aligned.
    tile = next(size for size in (256, 128, 64, 32, 16) if scores.numel() % size == 0)
    launch_rows(scale_scores, scores.numel() // tile, scores, scaling, tile)
    logits = scores.view(batch, heads, nq, nk)
    if mask is not None:
        logits = binary(logits, mask) if mask.dtype == logits.dtype else logits + mask
    prob = probabilities(logits)
    values = v.reshape(batch * 2, nk, width)
    coeffs = prob.reshape(batch * 2, 8 * nq, nk)
    outputs = [projection(p, value.T) for p, value in zip(coeffs, values)]
    out = torch.stack(outputs).view(batch, heads, nq, width)
    return out.transpose(1, 2).contiguous(), prob
