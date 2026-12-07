# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 Cube products and vector updates for the 64-token DeltaNet scan."""

from functools import lru_cache

import asc
import numpy as np
import torch
from asc.lib import host
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from ..linear.routed_projection import _launch_cube, _workspace


@lru_cache(maxsize=32)
def _plan(m, n, k, transpose_b, device, current):
    tiler = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    nd, fp32 = host.CubeFormat.ND, host.DataType.DT_FLOAT
    tiler.set_a_type(host.TPosition.GM, nd, fp32, False)
    tiler.set_b_type(host.TPosition.GM, nd, fp32, transpose_b)
    tiler.set_c_type(host.TPosition.GM, nd, fp32)
    tiler.set_bias_type(host.TPosition.GM, nd, fp32)
    tiler.set_dim(1)
    tiler.set_double_buffer(True, True, False, False)
    tiler.set_org_shape(m, n, k)
    tiler.set_shape(m, n, k)
    tiler.set_single_shape(m, n, k)
    tiler.enable_bias(False)
    tiler.set_buffer_space(-1, -1, -1)
    tiling = asc.adv.TCubeTiling()
    if tiler.get_tiling(tiling) < 0:
        raise RuntimeError(f"Unsupported FP32 chunk product {(m, n, k, transpose_b)}")
    blob = torch.from_numpy(np.frombuffer(tiling.pack(), dtype=np.uint8).copy()).to(device)
    return tiling, blob


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _gram_products(
    query: asc.GlobalAddress,
    key: asc.GlobalAddress,
    weighted_key: asc.GlobalAddress,
    system: asc.GlobalAddress,
    attention: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    systems_count: asc.ConstExpr[int],
):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(query)
    b.set_global_buffer(key)
    c.set_global_buffer(system)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_hf32(False)
    for row in asc.range(asc.get_block_idx(), systems_count, asc.get_block_num()):
        b.set_global_buffer(key + row * 8192)
        a.set_global_buffer(weighted_key + row * 8192)
        c.set_global_buffer(system + row * 4096)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        mm.iterate_all(c)
        a.set_global_buffer(query + row * 8192)
        c.set_global_buffer(attention + row * 4096)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _paired_products(
    first_left: asc.GlobalAddress,
    second_left: asc.GlobalAddress,
    right: asc.GlobalAddress,
    output: asc.GlobalAddress,
    tiling: asc.adv.TCubeTiling,
    workspace: asc.GlobalAddress,
    spec: asc.ConstExpr[tuple],
):
    chunks, phase, right_stride = spec
    job = asc.get_block_idx()
    group = job // 2
    a, b_gm, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, False),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_hf32(False)
    # Phase one projects the incoming state. Phase two projects the corrected values.
    if phase == 1:
        mm.set_org_shape(64, 128, 128, 128, 128)
        mm.set_tail(64, 128, 128)
        b_gm.set_global_buffer(right + group * 16384)
        c.set_global_buffer(output + job * 8192)
        if job % 2 == 0:
            a.set_global_buffer(first_left + group * chunks * 8192)
            mm.set_tensor_a(a, False)
        else:
            a.set_global_buffer(second_left + group * chunks * 8192)
            mm.set_tensor_a(a, False)
    else:
        m = 64 + (job % 2) * 64
        mm.set_org_shape(m, 128, 64, 64, 128)
        mm.set_tail(m, 128, 64)
        b_gm.set_global_buffer(right + group * right_stride)
        c.set_global_buffer(output + group * 24576 + (job % 2) * 8192)
        if job % 2 == 0:
            a.set_global_buffer(first_left + group * chunks * 4096)
            mm.set_tensor_a(a, False)
        else:
            a.set_global_buffer(second_left + group * chunks * 8192)
            mm.set_tensor_a(a, False)
    mm.set_tensor_b(b_gm, False)
    mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _correct_values(values: asc.GlobalAddress, products: asc.GlobalAddress, corrected: asc.GlobalAddress,
                    chunks: asc.ConstExpr[int]):
    job = asc.get_block_idx()
    group = job // 4
    stripe = job % 4
    source, predicted, target = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    source.set_global_buffer(values + group * chunks * 8192 + stripe * 2048)
    predicted.set_global_buffer(products + group * 16384 + stripe * 2048)
    target.set_global_buffer(corrected + job * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16384)
    x = buf.get(asc.float32)
    y = x[2048:]
    asc.data_copy(x, source, count=2048)
    asc.data_copy(y, predicted, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.sub(x, x, y, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(target, x, count=2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _update_chunk(
    state_products: asc.GlobalAddress,
    correction_products: asc.GlobalAddress,
    decay: asc.GlobalAddress,
    state: asc.GlobalAddress,
    output: asc.GlobalAddress,
    chunks: asc.ConstExpr[int],
    fresh: asc.ConstExpr[bool],
):
    job = asc.get_block_idx()
    group = job // 4
    stripe = job % 4
    from_query, from_attention, from_key, rate, history, dest = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    from_query.set_global_buffer(state_products + group * 16384 + 8192 + stripe * 2048)
    from_attention.set_global_buffer(correction_products + group * 24576 + stripe * 2048)
    from_key.set_global_buffer(correction_products + group * 24576 + 8192 + stripe * 4096)
    rate.set_global_buffer(decay)
    history.set_global_buffer(state + job * 4096)
    dest.set_global_buffer(output + group * chunks * 8192 + stripe * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 49152)
    x = buf.get(asc.float32)
    y = x[2048:]
    s = y[2048:]
    v = s[4096:]
    asc.data_copy(y, from_attention, count=2048)
    asc.data_copy(v, from_key, count=4096)
    if fresh:
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dest, y, count=2048)
        asc.data_copy(history, v, count=4096)
    else:
        asc.data_copy(x, from_query, count=2048)
        asc.data_copy(s, history, count=4096)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.add(x, x, y, count=2048)
        asc.muls(s, s, rate.get_value(group * chunks), count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(s, s, v, count=4096)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dest, x, count=2048)
        asc.data_copy(history, s, count=4096)


def gram_products(query, key, weighted_key):
    """Compute the two 64×64 systems for each head and chunk."""
    systems = query.numel() // 8192
    system = query.new_empty((*query.shape[:-1], 64))
    attention = torch.empty_like(system)
    current = stream_id(query.device)
    tiling, blob = _plan(64, 64, 128, True, query.device, current)
    _launch_cube(
        _gram_products,
        min(28, systems),
        (query, key, weighted_key, system, attention),
        tiling,
        blob,
        _workspace(query.device, current),
        systems,
        current,
    )
    return system, attention


def scan(query, key, attention, decayed_keys, values, decay, initial, *, inplace=False):
    """Advance each head's FP32 state through its chunks in time order."""
    batch, heads, chunks = values.shape[:3]
    groups = batch * heads
    keys_t = key.transpose(-1, -2).contiguous()
    decay = decay.contiguous()
    if initial is None:
        state = query.new_empty((batch, heads, 128, 128))
    elif inplace and initial.is_contiguous() and initial.dtype == query.dtype and initial.device == query.device:
        state = initial
    else:
        state = initial.to(query, copy=True, memory_format=torch.contiguous_format)
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    # Per head: two 64×128 products, then one 64×128 and one 128×128 product.
    first = query.new_empty((groups, 16384))
    second = query.new_empty((groups, 24576))
    correction = query.new_empty((groups, 8192))
    current = stream_id(query.device)
    ws = _workspace(query.device, current)
    state_tile, state_blob = _plan(64, 128, 128, False, query.device, current)
    update_tile, update_blob = _plan(128, 128, 64, False, query.device, current)
    for i in range(chunks):
        fresh = initial is None and i == 0
        if fresh:
            right, right_stride = values.select(2, 0), chunks * 8192
        else:
            _launch_cube(
                _paired_products,
                2 * groups,
                (decayed_keys.select(2, i), query.select(2, i), state, first),
                state_tile,
                state_blob,
                ws,
                (chunks, 1, 16384),
                current,
            )
            launch(_correct_values, 4 * groups, (values.select(2, i), first, correction), (chunks, ))
            right, right_stride = correction, 8192
        _launch_cube(
            _paired_products,
            2 * groups,
            (attention.select(2, i), keys_t.select(2, i), right, second),
            update_tile,
            update_blob,
            ws,
            (chunks, 2, right_stride),
            current,
        )
        launch(_update_chunk, 4 * groups, (first, second, decay.select(2, i), state, output.select(2, i)),
               (chunks, fresh))
    return output, state
