# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 grouped and sparse attention for logical K/V rows."""


def sparse_window_context(q, k, v, mask, scaling, key_end):
    # The indexer ranks the full bank. Future columns have zero probability
    # for every unpadded query in this window and can be omitted from both products.
    if k.size(2) >= 8192 and key_end < k.size(2):
        k, v, mask = k[:, :, :key_end], v[:, :, :key_end], mask[..., :key_end]
    context, _ = cube_attention(q, k, v, mask, scaling, q.size(0) * q.size(1), contiguous_output=False)
    return context


def cube_attention(q, k, v, mask, scaling, groups, *, contiguous_output=True):
    from .qsa_product import attention_product
    from .qsa_softmax import masked_softmax
    from ..vision.vision_softmax import vision_softmax

    batch, heads, length, width = q.shape
    keys = k.size(2)
    # A request sliced from a packed prefill has a gap between query heads.
    # Let the Cube read each head at its original pitch instead of copying the slice.
    score_groups = groups
    if q.stride(1) != length * q.stride(2) and (batch == 1 or q.stride(0) == heads * q.stride(1)):
        score_groups = batch * heads
    scores = attention_product(q.reshape(score_groups, -1, width), k.reshape(-1, keys, width), scores=True)
    pitch = scores.size(-1)
    scores = scores.view(batch, heads, length, pitch)
    if (length >= 16 and length % 16 == 0 and keys <= 1024
            and (mask is None or (mask.shape == (batch, 1, length, keys) and mask.dtype == q.dtype))):
        weights = vision_softmax(scores, scaling, mask, valid_keys=keys)
    else:
        weights = masked_softmax(scores, mask, scaling, valid_keys=keys)
    out = attention_product(weights.view(groups, -1, pitch), v.reshape(-1, keys, width), scores=False)
    out = out.view(batch, heads, length, width).transpose(1, 2)
    return (out.contiguous() if contiguous_output else out), weights[..., :keys]
