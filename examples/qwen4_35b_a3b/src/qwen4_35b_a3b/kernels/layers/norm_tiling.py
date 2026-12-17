# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 reduction order for four 2048-channel streams on CANN 9.2.2 / Ascend 950PR."""

from functools import lru_cache


def _ceil_div(n, d):
    return (n + d - 1) // d


def _active_cores(outer, columns):
    tasks = outer * columns
    cores = tasks // _ceil_div(tasks, 56)
    return cores // outer * outer if cores > outer else cores


@lru_cache(maxsize=256)
def reduction_plan(tokens):
    # The CANN ReduceMean tiler chooses a row tile and a reduction tile against
    # 56 vector cores and a 59,136-byte basic block. Evaluate only on a shape change.
    rows = 4 * tokens
    if not rows:
        return 0, 2048, 1024, 4
    best, row_tile = 0, 1
    for height in range(1, min(rows, 128) + 1):
        active = _active_cores(_ceil_div(rows, height), 32)
        if active > best:
            best = active
            if active >= 54:
                row_tile = height
            if active == 56:
                break
    # 14784 = 59136 B / 4 B (FP32 elements fitting in one CANN basic block); 54/56 = core utilization threshold.
    capacity = 14784 // row_tile
    if capacity >= 2048:
        # CANN reduces two half-row vectors independently before the horizontal sum.
        return 0, 2048, 1024, 4
    outer = _ceil_div(rows, row_tile)
    tile = capacity // 8 * 8
    for width in range(tile, 63, -8):
        if _active_cores(outer, _ceil_div(2048, width)) >= 54:
            tile = width
            break
    divisor = 1 << (tile.bit_length() - 1)
    if divisor >= capacity // 2:
        tile = divisor
    parts = _ceil_div(2048, tile)
    blocks = _ceil_div(outer * parts, _ceil_div(outer * parts, 56))
    if blocks > outer:
        rounded = _ceil_div(blocks, outer) * outer
        blocks = rounded if rounded <= 56 else blocks // outer * outer
    per_core = _ceil_div(parts, _ceil_div(blocks, outer))
    groups = _ceil_div(parts, per_core)

    if groups == 1:
        span = tile * (1 << ((parts - 1).bit_length() - 1))
        mode = 1  # Per-tile horizontal sums, combined in adjacent pairs.
    elif groups == 2 and per_core > 2:
        span, mode = 1024, 3  # Fold the two halves independently before reducing their tiles.
    else:
        tile *= per_core
        span, mode = 2048, 2  # Sum one partial per core group, then fold the groups in halves.
    # Other context lengths can yield a different partition. The full-row tree
    # is defined for every row and retains FP32 accumulation in that case.
    partials = _ceil_div(span, tile)
    if partials not in (1, 2, 4, 8, 16) or span % tile > 64 or tile < 64:
        return 0, 2048, 1024, 4
    return mode, span, tile, (tile // 64).bit_length() - 1
