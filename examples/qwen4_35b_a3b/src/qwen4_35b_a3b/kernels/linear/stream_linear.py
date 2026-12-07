# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Weight-streaming dense GEMV / small-M GEMM for Qwen4 dense projections.

Decoding streams every cold weight exactly once, so the kernel is bound by HBM
bandwidth rather than by Cube throughput.  ``stream_linear`` therefore gives each
of the 28 Cube cores one contiguous span of output columns and lets it walk the
matching weight rows tile by tile, instead of slicing the whole problem into
``single_core_n`` tiles the way ``project_shared`` does.  The per-shape tiling
``(baseN requested, baseK)`` comes from a measured cold-weight sweep and is
selected per (K, N-bucket) class; ``baseM`` is 16 for up to 16 rows and 32 above.
"""

from functools import lru_cache

import numpy as np
import torch
import asc
import asc.lib.host as host
from asc.runtime import config

from ..runtime.launch import stream_id

CORES = 28
MAX_ROWS = 32
# Measured cold against the tiled `project_shared` kernel: streaming wins only with a long span per core.
# Below 16 MB of weight, or below 4096 output columns, one wave of the tiled kernel is as fast or faster.
MIN_WEIGHT_BYTES = 16 << 20
MIN_COLUMNS = 4096
_BUFFERS = (True, True, False, False)
_runtime = None

# Best measured (tile, base_k) per (K, N-bucket) for cold weights.  N-buckets: 0 = N < 2048,
# 1 = N < 16384, 2 = otherwise.  base_m is 16 for rows <= 16 and 32 above.
_PLANS = {
    (2048, 0): (48, 128),
    (2048, 1): (64, 256),
    (2048, 2): (64, 256),
    (256, 1): (128, 128),
    (8192, 0): (16, 128),
}
_DEFAULT = (64, 256)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _stream_cube(x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
                 workspace: asc.GlobalAddress, n: int, k: int, rows: int, span: int, tile: int,
                 spec: asc.ConstExpr[int]):
    core = asc.get_block_idx()
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    last = (n - core * span).min(span)
    col0 = core * span
    pipe = asc.TPipe()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(y)
    mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, b.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, c.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    for col in asc.range(0, last, tile):
        width = (last - col).min(tile)
        b.set_global_buffer(w + (col0 + col) * k)
        c.set_global_buffer(y + (col0 + col))
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        mm.set_tail(rows, width)
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=64)
def _span_cache(n):
    # One span per core: never more launches than cores, multiples of 16 so that
    # every tile width and the B-row offsets stay 32-byte aligned.  The last core
    # simply gets a shorter span.
    return max(16, ((-(-n // CORES) + 15) // 16) * 16)


def span_for(n):
    """Column span per core: keeps all 28 cores busy, multiples of 16, last core shorter."""
    return _span_cache(n)


@lru_cache(maxsize=256)
def _tiling(n, k, m_pad, base_m, tile, base_k, db, device, stream):
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    nd, bf = host.CubeFormat.ND, host.DataType.DT_BF16
    tiler.set_a_type(host.TPosition.GM, nd, bf, False)
    tiler.set_b_type(host.TPosition.GM, nd, bf, True)
    tiler.set_c_type(host.TPosition.GM, nd, bf)
    tiler.set_bias_type(host.TPosition.GM, nd, host.DataType.DT_FLOAT)
    tiler.set_double_buffer(*db)
    tiler.set_dim(CORES)
    tiler.set_org_shape(m_pad, n, k)
    tiler.set_shape(m_pad, n, k)
    tiler.set_single_shape(m_pad, tile, k)
    tiler.set_fix_split(base_m, tile, base_k)
    tiler.enable_bias(False)
    tiler.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if tiler.get_tiling(tiling) < 0:
        raise RuntimeError(f"Unsupported Qwen4 stream_linear shape (n={n}, k={k}, tile={tile}, base_k={base_k})")
    blob = torch.from_numpy(np.frombuffer(tiling.pack(), dtype=np.uint8).copy()).to(device)
    return tiling, blob


def _bucket(value, edges):
    for bucket, edge in enumerate(edges):
        if value < edge:
            return bucket
    return len(edges)


def plan_for(n, k, rows):
    """Measured (base_m, tile, base_k, buffers) for a shape class, with a safe default."""
    tile, base_k = _PLANS.get((k, _bucket(n, (2048, 16384))), _DEFAULT)
    return (32 if rows > 16 else 16, tile, base_k, _BUFFERS)


def stream_linear(x, weight):
    """Return ``x @ weight.T`` for BF16 ``x [M, K]`` and row-major BF16 ``weight [N, K]``.

    Weight-streaming Cube kernel for M <= 32 (cold weights); raises ValueError for
    larger M so the caller can fall back to the existing path.
    """
    global _runtime
    rows, k = x.shape
    n = weight.size(0)
    if rows > MAX_ROWS:
        raise ValueError(f"stream_linear expects at most {MAX_ROWS} rows, got {rows}")
    out = x.new_empty((rows, n))
    if not rows:
        return out
    if _runtime is None:
        # Imported here: routed_projection dispatches to this module and must be importable first.
        from . import routed_projection

        _runtime = routed_projection
    current = stream_id(x.device)
    base_m, tile, base_k, db = plan_for(n, k, rows)
    tiling, blob = _tiling(n, k, max(16, rows), base_m, tile, base_k, db, x.device, current)
    span = _span_cache(n)
    _runtime._launch_cube(_stream_cube, -(-n // span), (x, weight, out), tiling, blob,
                          _runtime._workspace(x.device, current), 0, current, dimensions=(n, k, rows, span, tile))
    return out


def streamed(x, weight):
    """Return ``stream_linear(x, weight)`` where it is the faster kernel, else ``None`` (use the caller's path)."""
    if (0 < x.size(0) <= MAX_ROWS and weight.size(0) >= MIN_COLUMNS
            and weight.numel() * weight.element_size() >= MIN_WEIGHT_BYTES):
        return stream_linear(x, weight)
    return None
