# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-side Verify policy. Only the verifier warmup and capture see these options."""

import os
from contextlib import contextmanager
from contextvars import ContextVar

# Supported 16-aligned verifier row buckets; PYASC_P8_VERIFY_GEMM=160 enables only 160.
ROWS = (64, 96, 128, 160, 192, 256)
SHAPES = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (24576, 4096), "down": (4096, 12288)}
# Ascend 910B4 AIC (Cube) core count.
CORES = 20

GEMM = os.environ.get("PYASC_P8_VERIFY_GEMM", "0")
if GEMM not in ("0", "160", "all"):
    raise ValueError("PYASC_P8_VERIFY_GEMM must be 0, 160 or all")

# Only eager warmup and capture of a verifier graph may change GEMM layout.
# A prefill with the same row count must continue to use its own plan.
verify_rows = ContextVar("pyasc_verify_rows", default=0)


@contextmanager
def verify_scope(rows):
    enabled = rows in ROWS if GEMM == "all" else GEMM == "160" and rows == 160
    token = verify_rows.set(rows if enabled else 0)
    try:
        yield
    finally:
        verify_rows.reset(token)


def schedule(m, n, k, fixed_width=0):
    """Return K step, maximum N tile and passes per core (zero for fixed-N trials).

    Partition N/16 fractals among 20 cores first, then divide each core's
    interval into equal-cost passes. No K reduction or second row owner.
    """
    if m not in ROWS or (n, k) not in SHAPES.values() or fixed_width not in (0, 64, 128):
        raise ValueError("Unsupported Verify GEMM geometry")
    step = 128 if m < 128 else 64  # preserve raw/direct reduction order
    if fixed_width:
        return step, fixed_width, 0
    # 16384 bf16 = 32 KiB (one L0B bank), 32768 fp32 = 128 KiB (full CO1); 16 cols/fractal.
    limit = min(16384 // step, 32768 // m) // 16  # one L0B bank and full FP32 CO1
    fracts = (n // 16 + CORES - 1) // CORES
    passes = (fracts + limit - 1) // limit
    width = (fracts + passes - 1) // passes * 16
    return step, width, passes
