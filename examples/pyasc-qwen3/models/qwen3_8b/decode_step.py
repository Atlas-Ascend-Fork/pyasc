# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Select grouped verifier attention when building a target-model graph."""

import os


def verify_mode():
    mode = os.environ.get("PYASC_FLASH_VERIFY", "baseline")
    if mode not in ("baseline", "v2", "v2_splitk", "det_splitk", "auto"):
        raise ValueError("PYASC_FLASH_VERIFY must be baseline, v2, v2_splitk, det_splitk or auto")
    return mode


def prepare_verify_workspace(bucket, device, mode, *, max_pages=None, chunk_pages=None):
    """The graph owns one workspace shared by all serial layer calls."""
    if mode == "baseline":
        return None
    from kernels.attention.flash_verify_opt import allocate_workspace

    if mode == "v2":
        # 8 pages x 128 tokens/page = 1024 KV tokens per tile.
        return allocate_workspace(bucket, device, tile_pages=8)
    if mode == "det_splitk":
        from kernels.attention.flash_verify_opt import allocate_det_workspace

        return allocate_det_workspace(bucket, device, max_pages, chunk_pages=chunk_pages)
    if mode == "auto":
        # Table width is fixed for a captured graph. Never specialize on live positions.
        # Skip split-K above 128 rows or <= 8 pages (1024 tokens); splits=2/5 divide 20 AIC / 40 AIV cores (max 5).
        if bucket > 128 or (max_pages is not None and max_pages <= 8):
            return allocate_workspace(bucket, device)
        if bucket <= 8:
            return allocate_workspace(bucket, device, splits=2)
        # The device identifies the incomplete wave on every replay.
        return allocate_workspace(bucket, device, splits=5, tail_only=True)
    if mode == "v2_splitk":
        return allocate_workspace(bucket, device, splits=5)
    raise ValueError(f"Unknown verify mode {mode!r}")


def prepare_decode_workspace(bucket, table):
    """Only the fixed-chunk mode shares the verifier's workspace with ordinary decode."""
    if bucket and verify_mode() == "det_splitk":
        return prepare_verify_workspace(bucket, table.device, "det_splitk", max_pages=table.size(1))
    return None


def verify_attention(query, key, value, table, slots, positions, desc, meta, *, output, scratch):
    if scratch is None:
        from kernels.attention.flash_verify import flash_verify

        # A graph built explicitly for baseline stays baseline even in a mode sweep.
        return flash_verify(query, key, value, table, slots, positions, desc, meta, output=output, use_env=False)
    from kernels.attention.flash_verify_opt import flash_verify_opt

    return flash_verify_opt(query, key, value, table, slots, positions, desc, meta, output=output, scratch=scratch)
