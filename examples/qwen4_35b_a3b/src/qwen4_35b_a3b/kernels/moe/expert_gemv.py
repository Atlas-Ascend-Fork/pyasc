# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Decode-batch routed expert projections: one contiguous column span per core.

Drop-in replacement of ``project_routes`` for 1-8 token decode batches. Every Cube
core owns a contiguous run of 128-wide output-column tiles over the routed rows
(and the shared rows, when present) and streams the matching weight rows tile by
tile, so all 28 cores move about the same number of weight bytes and finish
together. Each route is a single row, so a tile is one GEMV against one expert.
"""

from functools import lru_cache

import asc
import asc.lib.host as host
import numpy as np
import torch
from asc.runtime import config

from ..linear.routed_projection import _launch_cube, _workspace
from ..runtime.launch import stream_id

CORES = 28


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _routes_cube(
    x: asc.GlobalAddress,
    w: asc.GlobalAddress,
    ids: asc.GlobalAddress,
    y: asc.GlobalAddress,
    shared: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    n: int,
    k: int,
    routed: int,
    units_route: int,
    per: int,
    rem: int,
    fan: int,
    spec: asc.ConstExpr[tuple],
):
    # Work is counted in 16-column units so the 28 cores get byte counts that
    # differ by at most one unit; every core streams a contiguous span.
    tile, with_shared = spec
    core = asc.get_block_idx()
    start = core * per
    count = per
    if core < rem:
        start = start + core
        count = count + 1
    else:
        start = start + rem
    stop = start + count
    a, b, c, sel = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(y)
    sel.set_global_buffer(ids)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, b.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, c.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    # Tasks advance by their true width, which shrinks at route and core ends.
    pos = start
    for i in asc.range(0, count + 1, 1):
        if pos < stop:
            route = pos // units_route
            col0 = (pos - route * units_route) * 16
            width = ((stop - pos) * 16).min((n - col0).min(tile))
            # The A row is route // fan for routed and shared rows alike, exactly as
            # _routed_cube does: with fan=1 the caller appends the shared activations.
            a.set_global_buffer(x + (route // fan) * k)
            c.set_global_buffer(y + route * n + col0)
            mm.set_tensor_a(a, False)
            if route < routed:
                expert = sel.get_value(route)
                b.set_global_buffer(w + (expert * n + col0) * k)
                mm.set_tensor_b(b, True)
            else:
                b.set_global_buffer(shared + col0 * k)
                mm.set_tensor_b(b, True)
            mm.set_tail(1, width)
            mm.iterate_all(c)
            pos = pos + (width // 16)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=128)
def _tile_plan(n, k, tile, base_k, device, stream_id):
    """One Cube core per matmul: M=16 (one real row), N=tile, K split by base_k."""
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    nd, bf = host.CubeFormat.ND, host.DataType.DT_BF16
    tiler.set_a_type(host.TPosition.GM, nd, bf, False)
    tiler.set_b_type(host.TPosition.GM, nd, bf, True)
    tiler.set_c_type(host.TPosition.GM, nd, bf)
    tiler.set_bias_type(host.TPosition.GM, nd, host.DataType.DT_FLOAT)
    tiler.set_double_buffer(True, True, False, False)
    tiler.set_dim(CORES)
    tiler.set_org_shape(16, tile, k)
    tiler.set_shape(16, tile, k)
    tiler.set_single_shape(16, tile, k)
    tiler.set_fix_split(16, tile, base_k)
    tiler.enable_bias(False)
    tiler.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if tiler.get_tiling(tiling) < 0 or tiling.single_core_n != tile:
        raise RuntimeError(f"Unsupported Qwen4 expert GEMV tile {(n, k, tile, base_k)}")
    blob = torch.from_numpy(np.frombuffer(tiling.pack(), dtype=np.uint8).copy()).to(device)
    return tiling, blob


def _routes(x, weights, ids, fan, shared, tile, base_k):
    tokens = ids.numel() // 8
    _, n, k = weights.shape
    routed = ids.numel()
    rows = routed + (tokens if shared is not None else 0)
    out = x.new_empty((rows, n))
    tpr = n // 16
    total = tpr * rows
    blocks = CORES if total >= CORES else total
    per, rem = divmod(total, blocks)
    current = stream_id(x.device)
    tiling, blob = _tile_plan(n, k, tile, base_k, x.device, current)
    ws = _workspace(x.device, current)
    _launch_cube(_routes_cube, blocks, (x, weights, ids, out, weights if shared is None else shared), tiling, blob, ws,
                 (tile, shared is not None), current, dimensions=(n, k, routed, tpr, per, rem, fan))
    return out


def _tiles(tokens, n):
    """Pick (tile, base_k), the best of the measured sweep per shape."""
    if n == 1024:
        return (64, 256) if tokens <= 2 else (128, 128)
    return (128, 256)


def expert_routes(x, weights, ids, fan, *, shared=None):
    """Routed expert projection for decode batches, same rows and values as ``project_routes``."""
    tokens = ids.numel() // 8
    if tokens > 8:
        from ..linear.routed_projection import project_routes

        return project_routes(x, weights, ids, fan, shared=shared)
    tile, base_k = _tiles(tokens, weights.shape[1])
    return _routes(x, weights, ids, fan, shared, tile, base_k)
