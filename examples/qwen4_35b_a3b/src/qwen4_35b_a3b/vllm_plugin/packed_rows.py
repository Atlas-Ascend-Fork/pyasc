# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep shape-dependent reductions invariant to the scheduler's request packing."""

import torch

from .paged_qsa import step_tensors


def reduction_groups(spans):
    """Batch verify rows together and preserve each prefill's original reduction geometry."""
    if len(spans) <= 1:
        return ()
    groups = []
    for lo, hi, _ in spans:
        if lo == hi:
            continue
        # Every Q<=4 row must use the arithmetic of a single committed token.
        rows = 1 if hi - lo <= 4 else hi - lo
        # HC and output projections use full-K from 65 rows onward and split-K/decode below 65.
        # Equal-length prompts of at least 65 tokens can share one full-K projection.
        if groups and groups[-1][2] == rows and (rows >= 65 or hi - groups[-1][0] <= 64):
            groups[-1] = (groups[-1][0], hi, rows)
        else:
            groups.append((lo, hi, rows))
    return tuple(groups)


def packed_apply(op, layer, *inputs):
    """Apply a row-local op without changing the order or layout of the attention batch."""
    cache = step_tensors.get(None)
    groups = cache.get("reduction_groups") if cache else None
    if not groups:
        return op(layer, *inputs)
    if len(groups) == 1 or groups[-1][1] != len(inputs[0]):
        # The existing target-only replay path can pad a pure decode batch.
        return op(layer, *inputs, reduction_rows=groups[0][2])
    pieces = [op(layer, *(x[lo:hi] for x in inputs), reduction_rows=rows) for lo, hi, rows in groups]
    if isinstance(pieces[0], tuple):
        return tuple(None if cols[0] is None else torch.cat(cols) for cols in zip(*pieces, strict=True))
    return torch.cat(pieces)
