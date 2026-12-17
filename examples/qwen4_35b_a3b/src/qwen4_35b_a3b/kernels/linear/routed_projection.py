# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Direct and expert-grouped BF16 Cube projections for Qwen4 routed experts."""

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import asc
import asc.lib.host as host
import numpy as np
import torch
from asc.runtime import config
from asc._C import ir
from asc.runtime.kernel_meta import LaunchedKernel

from ..moe.tiled_gate_up import tiled_gate_up
from ..runtime.launch import stream_id, submit_pointers
from .stream_linear import streamed

_capture_buffers = ContextVar("pyasc_qwen4_cube_buffers", default=None)


@contextmanager
def retain_cube_buffers():
    buffers = {}
    token = _capture_buffers.set(buffers)
    try:
        yield buffers
    finally:
        _capture_buffers.reset(token)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _routed_cube(
    x: asc.GlobalAddress,
    w: asc.GlobalAddress,
    ids: asc.GlobalAddress,
    y: asc.GlobalAddress,
    shared: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    spec: asc.ConstExpr[tuple],
):
    fan, with_shared = spec
    block = asc.get_block_idx()
    route = block // tiling.used_core_num
    col = (block % tiling.used_core_num) * tiling.single_core_n
    selected = asc.GlobalTensor()
    selected.set_global_buffer(ids)
    # Gate/up reads the token eight times. Down reads a distinct activated row per slot.
    aa, bb, cc = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    aa.set_global_buffer(x + (route // fan) * tiling.k_a)
    bb.set_global_buffer(w)
    cc.set_global_buffer(y + route * tiling.n + col)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, aa.dtype, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bb.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, cc.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    width = tiling.n - col
    if width > tiling.single_core_n:
        width = tiling.single_core_n
    mm.set_tensor_a(aa, False)
    if with_shared:
        routes = asc.get_block_num() // tiling.used_core_num // 9 * 8
        if route >= routes:
            common = asc.GlobalTensor()
            common.set_global_buffer(shared + col * tiling.k_b)
            mm.set_tensor_b(common, True)
        else:
            mm.set_tensor_b(bb[(selected.get_value(route) * tiling.n + col) * tiling.k_b:], True)
    else:
        mm.set_tensor_b(bb[(selected.get_value(route) * tiling.n + col) * tiling.k_b:], True)
    mm.set_tail(1, width)
    mm.iterate_all(cc)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _grouped_cube(
    x: asc.GlobalAddress,
    w: asc.GlobalAddress,
    ends: asc.GlobalAddress,
    y: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    experts: asc.ConstExpr[int],
):
    block = asc.get_block_idx()
    indices = asc.GlobalTensor()
    indices.set_global_buffer(ends)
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
    for task in asc.range(block, experts * tiling.used_core_num, asc.get_block_num()):
        expert = task // tiling.used_core_num
        col = (task % tiling.used_core_num) * tiling.single_core_n
        start = block * 0
        if expert > 0:
            start = indices.get_value(expert - 1)
        last = indices.get_value(expert)
        width = tiling.n - col
        if width > tiling.single_core_n:
            width = tiling.single_core_n
        bb.set_global_buffer(w + (expert * tiling.n + col) * tiling.k_b)
        for row in asc.range(start, last, tiling.m):
            aa.set_global_buffer(x + row * tiling.k_a)
            cc.set_global_buffer(y + row * tiling.n + col)
            height = last - row
            if height > tiling.m:
                height = tiling.m
            mm.set_tensor_a(aa, False)
            mm.set_tensor_b(bb, True)
            mm.set_tail(height.cast(asc.int32), width)
            mm.iterate_all(cc)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _shared_cube(x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
                 workspace: asc.GlobalAddress, short_rows: asc.ConstExpr[int]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(w)
    c.set_global_buffer(y)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, b.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, c.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    rows = short_rows if short_rows else tiling.m
    m_tiles = (rows + tiling.single_core_m - 1) // tiling.single_core_m
    n_tiles = (tiling.n + tiling.single_core_n - 1) // tiling.single_core_n
    for task in asc.range(asc.get_block_idx(), m_tiles * n_tiles, asc.get_block_num()):
        row = (task % m_tiles) * tiling.single_core_m
        col = (task // m_tiles) * tiling.single_core_n
        a.set_global_buffer(x + row * tiling.k_a)
        b.set_global_buffer(w + col * tiling.k_b)
        c.set_global_buffer(y + row * tiling.n + col)
        height = rows - row
        if height > tiling.single_core_m:
            height = tiling.single_core_m
        width = tiling.n - col
        if width > tiling.single_core_n:
            width = tiling.single_core_n
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        mm.set_tail(height.cast(asc.int32), width)
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=128)
def _plan(n, k, tile_m, cores, device, stream_id, grouped=False, biased=False, fp32_output=False, transpose_b=True):
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    tiler.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    tiler.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, transpose_b)
    tiler.set_c_type(host.TPosition.GM, host.CubeFormat.ND,
                     host.DataType.DT_FLOAT if fp32_output else host.DataType.DT_BF16)
    tiler.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    tiler.set_double_buffer(True, True, False, False)
    tiler.set_dim(cores)
    if grouped:
        tiler.set_single_shape(tile_m, n // cores, k)
    tiler.set_org_shape(tile_m, n, k)
    tiler.set_shape(tile_m, n, k)
    tiler.enable_bias(biased)
    tiler.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if tiler.get_tiling(tiling) < 0 or (grouped and tiling.single_core_m != tile_m):
        raise RuntimeError(f"Unsupported Qwen4 expert projection {(n, k)}")
    blob = torch.from_numpy(np.frombuffer(tiling.pack(), dtype=np.uint8).copy()).to(device)
    return tiling, blob


@lru_cache(maxsize=16)
def _workspace(device, stream_id):
    return torch.empty(16 << 20, device=device, dtype=torch.uint8)


_compiled = {}


def _launch_cube(kernel, blocks, tensors, tiling, blob, ws, specialization, *, dimensions=()):
    buffers = _capture_buffers.get()
    if buffers is not None:
        # The graph stores device pointers. The eager LRU caches may evict their
        # tiling descriptors and scratch storage while the graph is still live.
        buffers[id(blob)] = blob
        buffers[id(ws)] = ws
    key = (kernel, tensors[0].device, tuple(t.dtype for t in tensors), specialization, len(dimensions))
    code = _compiled.get(key)
    if code is None:
        stream = torch.npu.current_stream(tensors[0].device)
        handle = ctypes.c_void_p(stream.npu_stream)
        args = (*tensors, tiling, ws, *dimensions, specialization)
        kernel[blocks, handle](*args)
        for tensor in (*tensors, ws):
            tensor.record_stream(stream)
        prereqs, _ = kernel.create_compile_prereqs(*args)
        code, _ = kernel._compile_and_cache(prereqs)
        if (not prereqs.compile_options.always_compile and isinstance(code, LaunchedKernel)
                and not code.meta.enable_debug and tuple(code.meta.kernel_args) == (ir.KernelArgument.Explicit, ) *
            (len(tensors) + 2 + len(dimensions))):
            _compiled[key] = code
    else:
        submit_pointers(code, blocks, (*tensors, blob, ws), dimensions=dimensions)


def _project(kernel, x, weights, ids, rows, tile_m, cores, specialization, shared=None):
    _, n, k = weights.shape
    out = x.new_empty((rows, n))
    current = stream_id(x.device)
    grouped = kernel is _grouped_cube
    tiling, blob = _plan(n, k, tile_m, cores, x.device, current, grouped)
    ws = _workspace(x.device, current)
    blocks = 28 if grouped else tiling.used_core_num * rows
    tensors = (x, weights, ids, out)
    if not grouped:
        tensors += (weights if shared is None else shared, )
        specialization = (specialization, shared is not None)
    _launch_cube(kernel, blocks, tensors, tiling, blob, ws, specialization)
    return out


def pack_projection_weights(projections):
    """Keep the checkpoint parameters as row views of one concatenated BF16 projection."""
    weights = [proj.weight for proj in projections]
    packed = torch.cat([weight.detach() for weight in weights])
    for weight, rows in zip(weights, packed.split([len(w) for w in weights]), strict=True):
        weight.set_(rows)
    return packed


def project_shared(x, weight):
    out = streamed(x, weight)
    if out is not None:
        return out
    rows = x.size(0)
    n, k = weight.shape
    if (rows >= 65 and n >= 64 and n % 64 == 0 and 256 <= k <= 4096 and k % 128 == 0 and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16 and rows * k < (1 << 31) and rows * n < (1 << 31) and n * k < (1 << 31)):
        from .cube_tile import prefill_projection

        return prefill_projection(x if x.is_contiguous() else x.contiguous(),
                                  weight if weight.is_contiguous() else weight.contiguous())
    out = x.new_empty((rows, n))
    if rows:
        current = stream_id(x.device)
        tiling, blob = _plan(n, k, max(16, rows), 28, x.device, current)
        ws = _workspace(x.device, current)
        m_tiles = (rows + tiling.single_core_m - 1) // tiling.single_core_m
        n_tiles = (n + tiling.single_core_n - 1) // tiling.single_core_n
        _launch_cube(_shared_cube, min(28, m_tiles * n_tiles), (x, weight, out), tiling, blob, ws,
                     rows if rows < 16 else 0)
    return out


def project_routes(x, weights, ids, fan, *, shared=None):
    # Short decode batches have too few rows per expert to amortize packing.
    tokens = ids.numel() // 8
    gate_cores, down_cores = {1: (8, 14), 2: (8, 1), 3: (4, 1), 4: (4, 2)}.get(tokens, (8, 2))
    rows = ids.numel() if shared is None else ids.numel() + tokens
    return _project(_routed_cube, x, weights, ids, rows, 16, gate_cores if fan == 8 else down_cores, fan, shared)


# Up to this many rows the flat-task expert kernel is faster; beyond it the per-expert split wins.
_FLAT_GROUPED_MAX_ROWS = 8192


def project_grouped(x, weights, ends, cores):
    if 0 < len(x) <= 65536 and weights.shape in ((256, 1024, 2048), (256, 2048, 512)):
        return tiled_gate_up(x, weights, ends)
    if 0 < len(x) <= _FLAT_GROUPED_MAX_ROWS:
        # Imported here: grouped_experts uses this module's Cube launch helpers.
        from ..moe.grouped_experts import expert_grouped
        return expert_grouped(x, weights, ends)
    return _project(_grouped_cube, x, weights, ends, len(x), 256, cores, weights.size(0))
