# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure PyASC RMSNorm with the native model's chunked FP32 reduction order.

Squared elements are reduced in fixed chunks, then added in FP32 from left
to right. The normal inverse path is sqrt followed by one / denominator;
the optional raw-rsqrt path deliberately uses the hardware estimate without
Newton refinement. Torch supplies allocation and metadata only.
"""

import math

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch

_MAX_BLOCKS = 32
_UB_BYTES = 192 * 1024


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _rmsnorm_native_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                           inverse: asc.GlobalAddress, rows: int, hidden: asc.ConstExpr[int],
                           reduction_chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                           deferred: asc.ConstExpr[bool], raw_rsqrt: asc.ConstExpr[bool],
                           gamma_first: asc.ConstExpr[bool]):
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
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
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


def _check(x, gamma, eps, reduction_chunk):
    for name, value in [('x', x), ('gamma', gamma)]:
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise TypeError(f'{name} must be an FP32 tensor')
        if value.device.type not in ('cpu', 'npu') or not value.is_contiguous():
            raise ValueError(f'{name} must be contiguous on CPU or NPU')
    if x.ndim < 1 or x.numel() == 0 or gamma.ndim != 1 or gamma.numel() != x.shape[-1]:
        raise ValueError('require nonempty x[...,H] and gamma[H]')
    if x.device != gamma.device:
        raise ValueError('x and gamma must be on the same device')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    if type(reduction_chunk) is not int or reduction_chunk not in (128, 256):
        raise ValueError('reduction_chunk must be 128 or 256')
    hidden = x.shape[-1]
    chunk = min(hidden, reduction_chunk)
    if hidden % 16 or hidden % chunk:
        raise ValueError('H must be 16-aligned and divisible by min(H,reduction_chunk)')
    if 14 * hidden + 8 * chunk + 96 >= _UB_BYTES:
        raise ValueError('native RMSNorm buffers must fit below 192 KiB UB')
    return x.numel() // hidden, hidden, chunk


def rmsnorm_native(x, gamma, eps=1e-6, reduction_chunk=256, raw_rsqrt=False, gamma_first=False):
    """FP32 (x * inverse RMS) * gamma, preserving x's shape.

    H is 16-aligned and divisible by min(H,reduction_chunk). Pass
    raw_rsqrt=True only when the native source uses bare rsqrt; no Newton
    refinement is applied to that explicit path.
    """
    rows, hidden, chunk = _check(x, gamma, eps, reduction_chunk)
    if type(raw_rsqrt) is not bool:
        raise TypeError('raw_rsqrt must be a bool')
    output = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    inverse_placeholder = torch.empty((8, ), dtype=torch.float32, device=x.device)
    launch(_rmsnorm_native_kernel, min(_MAX_BLOCKS, rows), x.device, x, gamma, output, inverse_placeholder, rows,
           hidden, chunk, eps, False, raw_rsqrt, gamma_first)
    return output


def deferred_rmsnorm_native(x, gamma, eps=1e-6):
    """Return BF16 x*gamma and FP32 inverse[T,8] using 256-wide sum chunks.

    The inverse is sqrt followed by one / denominator, repeated in all
    eight lanes of each aligned FP32 row. It is not applied to x*gamma.
    """
    rows, hidden, chunk = _check(x, gamma, eps, 256)
    if x.ndim != 2:
        raise ValueError('deferred native RMSNorm requires x[T,H]')
    weighted = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    inverse = torch.empty((rows, 8), dtype=torch.float32, device=x.device)
    launch(_rmsnorm_native_kernel, min(_MAX_BLOCKS, rows), x.device, x, gamma, weighted, inverse, rows, hidden, chunk,
           eps, True, False, False)
    return weighted, inverse
