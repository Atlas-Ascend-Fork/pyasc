# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Flat-task grouped BF16 Cube projection for Qwen4 routed experts (prefill).

Drop-in replacement of ``project_grouped``: the (expert, m-tile, n-tile) tasks of all experts are
flattened into one list and the 28 Cube cores walk contiguous, equal-work ranges of that list, so the
M work of experts with many rows is spread over every core instead of loading two or four of them.
B tiles are read once per (expert, n-tile) group because the m-tiles of a group stay consecutive on
one core.
"""

from functools import lru_cache

import asc
import asc.lib.host as host
import numpy as np
import torch
from asc.runtime import config

from ..linear.routed_projection import _launch_cube, _workspace
from ..runtime.launch import stream_id


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _grouped_flat_cube(
    x: asc.GlobalAddress,
    w: asc.GlobalAddress,
    ends: asc.GlobalAddress,
    y: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    base_m: int,
    base_n: int,
    width: int,
    depth: int,
    n_tiles: int,
    experts: asc.ConstExpr[int],
):
    core = asc.get_block_idx()
    ranks = asc.GlobalTensor()
    ranks.set_global_buffer(ends)
    aa, bb, cc = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    aa.set_global_buffer(x)
    bb.set_global_buffer(w)
    cc.set_global_buffer(y)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, aa.dtype, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bb.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, cc.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    # First pass: the total number of m-tiles decides the contiguous range of this core.
    total = core * 0
    for expert in asc.range(experts):
        start = core * 0
        if expert > 0:
            start = ranks.get_value(expert - 1)
        last = ranks.get_value(expert)
        total = total + (last - start).ceildiv(base_m)
    tasks = total * n_tiles
    first = tasks * core // asc.get_block_num()
    stop = tasks * (core + 1) // asc.get_block_num()
    # Second pass: walk the experts again, keep the cumulative m-tile count, and run the
    # m-tiles of every (expert, n-tile) group that overlaps this core's range.
    acc = core * 0
    for expert in asc.range(experts):
        start = core * 0
        if expert > 0:
            start = ranks.get_value(expert - 1)
        last = ranks.get_value(expert)
        count = (last - start).ceildiv(base_m)
        for tile in asc.range(n_tiles):
            base = tile * total + acc
            low = first - base
            if low < 0:
                low = core * 0
            high = stop - base
            if high > count:
                high = count
            if low < high:
                bb.set_global_buffer(w + (expert * width + tile * base_n) * depth)
                for mt in asc.range(low, high):
                    row = start + mt * base_m
                    height = last - row
                    if height > base_m:
                        height = base_m
                    aa.set_global_buffer(x + row * depth)
                    cc.set_global_buffer(y + row * width + tile * base_n)
                    mm.set_tensor_a(aa, False)
                    mm.set_tensor_b(bb, True)
                    mm.set_tail(height.cast(asc.int32), base_n)
                    mm.iterate_all(cc)
        acc = acc + count
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=64)
def _plan(n, k, base_m, base_n, base_k, device, current):
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    tiler.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    tiler.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, True)
    tiler.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16)
    tiler.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    tiler.set_double_buffer(True, True, False, False)
    tiler.set_dim(28)
    tiler.set_org_shape(base_m, n, k)
    tiler.set_shape(base_m, n, k)
    tiler.set_single_shape(base_m, base_n, k)
    tiler.set_fix_split(base_m, base_n, base_k)
    tiler.enable_bias(False)
    tiler.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if tiler.get_tiling(tiling) < 0:
        raise RuntimeError(f"Unsupported Qwen4 expert projection {(n, k, base_m, base_n, base_k)}")
    blob = torch.from_numpy(np.frombuffer(tiling.pack(), dtype=np.uint8).copy()).to(device)
    return tiling, blob


def _divides(n, steps):
    for step in steps:
        if n % step == 0:
            return step
    return n


def expert_grouped(x, weights, ends, base_m=128, base_n=128, base_k=64):
    """Grouped expert projection: ``x [rows, K]`` sorted by expert times ``weights [experts, N, K]``.

    ``ends`` is the inclusive prefix over the experts built by ``dispatch``.  The kernel always
    uses all 28 Cube cores; ``base_n`` and ``base_k`` are reduced to divisors of ``n`` and ``k``.
    """
    experts, n, k = weights.shape
    out = x.new_empty((x.size(0), n))
    if x.size(0):
        current = stream_id(x.device)
        step_n = _divides(n, (base_n, base_n // 2, 128, 64, 32, 16))
        step_k = _divides(k, (base_k, 32, 16))
        try:
            tiling, blob = _plan(n, k, base_m, step_n, step_k, x.device, current)
        except RuntimeError:
            raise RuntimeError(f"no tiling for grouped projection {(n, k, base_m, step_n, step_k)}") from None
        ws = _workspace(x.device, current)
        n_tiles = (n + step_n - 1) // step_n
        _launch_cube(_grouped_flat_cube, 28, (x, weights, ends, out), tiling, blob, ws, experts,
                     dimensions=(base_m, step_n, n, k, n_tiles))
    return out
