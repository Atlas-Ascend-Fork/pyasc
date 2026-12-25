# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Direct prefill over scheduler-owned Qwen3 128-token NZ pages."""

import torch

from .cube_prefill import KV_TILE, _bf16_heads
from .cube_prefill_opt import _launch


def paged_cube_prefill(q, key, value, blocks, prefix, output=None, *, packed_query=False, kv_tile=KV_TILE):
    """Attend to the prefix and current chunk without gathering or repacking KV.

    The scheduler supplies an in-range page ID for each logical page up to
    ceil((prefix + count) / 128). Never read that table on the host. Q can be
    token-major [batch * count, 32, 128] or head-major [batch * 32, count, 128].
    A sliced table may have padding between request rows.
    """
    args = _prepare_paged(q, key, value, blocks, prefix, output, packed_query)
    return _launch(*args, kv_tile)


def _prepare_paged(q, key, value, blocks, prefix, output, packed_query):
    """Shared v1/v3 validation and padding. Keep the true end for the final NZ page."""
    if (blocks.ndim not in (1, 2) or blocks.stride(-1) != 1 or blocks.dtype not in (torch.int32, torch.int64)
            or blocks.device != q.device or prefix < 0):
        raise ValueError("Expected an integer page table on the query device and a nonnegative prefix")
    batch = blocks.size(0) if blocks.ndim == 2 else 1
    # NZ KV cache page shape: [num_pages, 8 KV heads, 8 C0-stripes, 128 tokens, 16 BF16] (8 * 16 = 128 head_dim).
    # Qwen3-8B uses 4:1 GQA: 32 Q heads, 8 KV heads, head_dim=128, and 128-token pages.
    if (not batch or q.ndim != 3 or key.shape[1:] != (8, 8, 128, 16) or not key.size(0) or key.shape != value.shape
            or not q.is_contiguous()
            or any(t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (key, value))):
        raise ValueError("Expected contiguous Q and 128-token BF16 NZ pages on one device")
    if packed_query:
        n = q.size(1)
        if q.shape != (batch * 32, n, 128):
            raise ValueError("Expected head-major queries with 32 heads per request")
    else:
        n = q.size(0) // batch
        if q.shape != (batch * n, 32, 128):
            raise ValueError("Expected an equal number of token-major queries per request")
    if not n or blocks.size(-1) < (prefix + n + 127) // 128:
        raise ValueError("Expected positive query length and enough KV page IDs")
    q = _bf16_heads(q)
    # Online softmax processes 64-column stripes. Pad Q only when necessary,
    # retaining the true KV end for the last physical-page DMA.
    leading = prefix % 64
    rows = (leading + n + 63) // 64 * 64
    if rows != n:
        if packed_query:
            padded = q.new_zeros((batch * 32, rows, 128))
            padded[:, leading:leading + n].copy_(q)
        else:
            padded = q.new_zeros((batch, rows, 32, 128))
            padded[:, leading:leading + n].copy_(q.view(batch, n, 32, 128))
        q = padded
    return q, key, value, blocks, batch, rows, n, prefix - leading, leading, output, packed_query
