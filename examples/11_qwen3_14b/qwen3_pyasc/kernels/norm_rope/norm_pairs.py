# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fuse input norm with QKV projection and post norm with residual addition.

The native RMSNorm body below is copied verbatim except for explicit row
ownership, so mixed AIV subcores cannot duplicate another owner's row.
FP32 chunks, accumulation and BF16 rounding boundaries are unchanged.
"""
import torch
import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.norm_rope.native_norm import _check
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _workspace
from qwen3_pyasc.kernels.gemm.grouped_linear import cube_phase


@asc.jit
def _rmsnorm_owned(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                   inverse: asc.GlobalAddress, rows: int, hidden: asc.ConstExpr[int],
                   reduction_chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float], deferred: asc.ConstExpr[bool],
                   raw_rsqrt: asc.ConstExpr[bool], gamma_first: asc.ConstExpr[bool], owner: int, owners: int):
    x_gm, gamma_gm, output_gm, inverse_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    output_gm.set_global_buffer(output)
    inverse_gm.set_global_buffer(inverse)

    source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, hidden)
    gamma_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 4 * hidden, hidden)
    weighted = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 8 * hidden, hidden)
    squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden, reduction_chunk)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 4 * reduction_chunk, reduction_chunk)
    variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 8 * reduction_chunk, 8)
    inv_local = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 12 * hidden + 8 * reduction_chunk + 32, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 8 * reduction_chunk + 64, 8)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 12 * hidden + 8 * reduction_chunk + 96, hidden)

    asc.data_copy(gamma_local, gamma_gm, count=hidden)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in asc.range(owner, rows, owners):
        asc.data_copy(source, x_gm[row * hidden:], count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        # Keep a runtime FP32 scalar throughout the loop, including its zero.
        total = row.cast(asc.float32) * 0.0
        for column in asc.range(0, hidden, reduction_chunk):
            asc.mul(squares, source[column:], source[column:], count=reduction_chunk)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # PTO TRowSum folds corresponding 64-lane segments before
            # vcadd. ReduceSum(count) instead sums each segment first and
            # accumulates its scalars, a different FP32 association.
            if reduction_chunk == 256:
                asc.add(scratch, squares, squares[64:], count=64)
                asc.add(scratch[64:], squares[128:], squares[192:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(scratch, scratch, scratch[64:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=8)
            elif reduction_chunk == 128:
                asc.add(scratch, squares, squares[64:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=8)
            else:
                asc.whole_reduce_sum(variance, squares, mask=reduction_chunk, repeat_time=1, dst_rep_stride=1,
                                     src_blk_stride=1, src_rep_stride=8)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            total = total + variance.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)

        asc.duplicate(variance, total, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(variance, variance, 1.0 / hidden, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(variance, variance, eps, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if raw_rsqrt:
            asc.rsqrt(inv_local, variance, count=8)
        else:
            asc.sqrt(variance, variance, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(ones, 1.0, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inv_local, ones, variance, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if deferred:
            asc.mul(weighted, source, gamma_local, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rounded, weighted, asc.RoundMode.CAST_RINT, count=hidden)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * hidden:], rounded, count=hidden)
            asc.data_copy(inverse_gm[row * 8:], inv_local, count=8)
        else:
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            factor = inv_local.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            if gamma_first:
                asc.mul(weighted, source, gamma_local, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(weighted, weighted, factor, count=hidden)
            else:
                asc.muls(weighted, source, factor, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(weighted, weighted, gamma_local, count=hidden)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * hidden:], weighted, count=hidden)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _zero_tail(out: asc.GlobalAddress, rows: int, padded: int, hidden: asc.ConstExpr[int], owner: int, owners: int):
    gm = asc.GlobalTensor()
    gm.set_global_buffer(out)
    zero = asc.LocalTensor(out.dtype, asc.TPosition.VECCALC, 0, 4096)
    for row in asc.range(rows + owner, padded, owners):
        for col in asc.range(0, hidden, 4096):
            count = (hidden - col).min(4096)
            asc.duplicate(zero, 0.0, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(gm[row * hidden + col:], zero, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _norm_qkv_projection_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, normed: asc.GlobalAddress,
                                inverse: asc.GlobalAddress, wq: asc.GlobalAddress, wk: asc.GlobalAddress,
                                wv: asc.GlobalAddress, q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress,
                                scratch: asc.GlobalAddress, tq: asc.adv.TCubeTiling, tk: asc.adv.TCubeTiling,
                                tv: asc.adv.TCubeTiling, rows: int, padded: int, hidden: asc.ConstExpr[int],
                                chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    pipe = asc.TPipe()
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            _rmsnorm_owned(x, gamma, normed, inverse, rows, hidden, chunk, eps, True, False, False, core, cores)
            _zero_tail(normed, rows, padded, hidden, core, cores)
    asc.sync_all(is_aiv_only=False)
    for group in asc.range(3):
        if asc.ascend_is_aic():
            if group == 0:
                if core < tq.used_core_num:
                    cube_phase(pipe, normed, wq, q, scratch, tq, core, 0, 0, 0, False)
            elif group == 1:
                if core < tk.used_core_num:
                    cube_phase(pipe, normed, wk, k, scratch, tk, core, 0, 0, 0, False)
            else:
                if core < tv.used_core_num:
                    cube_phase(pipe, normed, wv, v, scratch, tv, core, 0, 0, 0, False)
        asc.sync_all(is_aiv_only=False)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _residual_norm_kernel(hidden_in: asc.GlobalAddress, delta: asc.GlobalAddress, residual: asc.GlobalAddress,
                          gamma: asc.GlobalAddress, normed: asc.GlobalAddress, inverse: asc.GlobalAddress, rows: int,
                          padded: int, hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                          deferred: asc.ConstExpr[bool]):
    x, d, r = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(hidden_in)
    d.set_global_buffer(delta)
    r.set_global_buffer(residual)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 256)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, 256)
    c = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, 256)
    owner, owners = asc.get_block_idx(), asc.get_block_num()
    # Exactly the same owner later normalizes every element of this row.
    for row in asc.range(owner, rows, owners):
        for col in asc.range(0, hidden, 256):
            count = (hidden - col).min(256)
            asc.data_copy(a, x[row * hidden + col:], count=count)
            asc.data_copy(b, d[row * hidden + col:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.add(c, a, b, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(r[row * hidden + col:], c, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    _rmsnorm_owned(residual, gamma, normed, inverse, rows, hidden, chunk, eps, deferred, False, False, owner, owners)
    if deferred:
        _zero_tail(normed, rows, padded, hidden, owner, owners)


def norm_qkv_projection(x, gamma, weights, eps):
    rows, hidden, chunk = _check(x, gamma, eps, 256)
    if x.ndim != 2 or len(weights) != 3:
        raise ValueError('require x[T,H] and three QKV weights')
    padded = (rows + 15) // 16 * 16
    normed = torch.empty((padded, hidden), dtype=torch.bfloat16, device=x.device)
    inverse = torch.empty((rows, 8), dtype=torch.float32, device=x.device)
    outputs = [torch.empty((padded, w.shape[1]), dtype=torch.float32, device=x.device) for w in weights]
    tiles = [_build_tiling(padded, w.shape[1], hidden, False, False, torch.float32) for w in weights]
    for t in tiles:
        readonly_launch_argument(t)
    launch(_norm_qkv_projection_kernel, max(t.used_core_num for t in tiles), x.device, x, gamma, normed, inverse,
           *weights, *outputs, _workspace(x.device), *tiles, rows, padded, hidden, chunk, eps)
    return (*[o[:rows] for o in outputs], inverse)


def residual_norm(hidden_in, delta, gamma, eps, mode):
    rows, hidden, chunk = _check(hidden_in, gamma, eps, 256)
    if hidden_in.ndim != 2 or delta.shape != hidden_in.shape or delta.dtype != torch.float32:
        raise ValueError('require matching FP32 residual inputs [T,H]')
    if delta.device != hidden_in.device or not delta.is_contiguous():
        raise ValueError('residual inputs must be contiguous on the same device')
    deferred = mode == 'decode'
    padded = (rows + 15) // 16 * 16 if deferred else rows
    residual = torch.empty_like(hidden_in)
    normed = torch.empty((padded, hidden), dtype=torch.bfloat16 if deferred else torch.float32, device=hidden_in.device)
    inverse = torch.empty((rows, 8), dtype=torch.float32, device=hidden_in.device)
    launch(_residual_norm_kernel, min(32, padded), hidden_in.device, hidden_in, delta, residual, gamma, normed, inverse,
           rows, padded, hidden, chunk, eps, deferred)
    logical = normed[:rows]
    if deferred:
        logical._qwen_padded_input = normed
    return residual, logical, inverse if deferred else None
