# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 normalization and residual addition."""
import math

import asc
import asc.runtime.config as config
import torch

from qwen3_14b.kernels.launch import launch

_TILE = 256
_MAX_BLOCKS = 32
_UB_BYTES = 192 * 1024


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_rmsnorm_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                              delta: asc.GlobalAddress, residual: asc.GlobalAddress, rows: int,
                              hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                              input_bf16: asc.ConstExpr[bool], gamma_bf16: asc.ConstExpr[bool],
                              raw_rsqrt: asc.ConstExpr[bool], add_residual: asc.ConstExpr[bool],
                              packed_output: asc.ConstExpr[bool]):
    x_gm, gamma_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    out_gm.set_global_buffer(output)
    delta_gm, residual_gm = asc.GlobalTensor(), asc.GlobalTensor()
    delta_gm.set_global_buffer(delta)
    residual_gm.set_global_buffer(residual)
    input_bytes = hidden * x.dtype.sizeof()
    gamma_bytes = hidden * gamma.dtype.sizeof()
    raw = asc.LocalTensor(x.dtype, asc.TPosition.VECIN, 0, hidden)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes, hidden)
    gamma_raw = asc.LocalTensor(gamma.dtype, asc.TPosition.VECIN, input_bytes + 4 * hidden, hidden)
    gamma_fp32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 4 * hidden + gamma_bytes, hidden)
    normalized = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 8 * hidden + gamma_bytes, hidden)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, input_bytes + 12 * hidden + gamma_bytes, hidden)
    restored = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, input_bytes + 14 * hidden + gamma_bytes, hidden)
    tail = input_bytes + 18 * hidden + gamma_bytes
    squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail, chunk)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 4 * chunk, chunk)
    variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk, 8)
    inverse = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk + 32, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, tail + 8 * chunk + 64, 8)

    if gamma_bf16:
        asc.data_copy(gamma_raw, gamma_gm, count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(gamma_fp32, gamma_raw, asc.RoundMode.CAST_NONE, count=hidden)
    else:
        asc.data_copy(gamma_fp32, gamma_gm, count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        # The loader stores HF BF16 norm weights in FP32. Make that BF16
        # interpretation explicit even if a caller supplied wider values.
        asc.cast(rounded, gamma_fp32, asc.RoundMode.CAST_RINT, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(gamma_fp32, rounded, asc.RoundMode.CAST_NONE, count=hidden)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if add_residual:
        asc.set_flag(asc.HardEvent.V_MTE2)
        asc.wait_flag(asc.HardEvent.V_MTE2)
    group_rows = 4 if packed_output and hidden == 5120 else 1
    if group_rows == 4:
        nz_rows = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, tail + 8 * chunk + 96, 4 * hidden)
        scatter = asc.CopyRepeatParams(dst_stride=4, src_stride=1, dst_repeat_size=32, src_repeat_size=8)
    core, cores = asc.get_block_idx(), asc.get_block_num()
    groups = (rows // group_rows + cores - 1 - core) // cores
    for visit in asc.range(groups * group_rows):
        row = (core + visit // group_rows * cores) * group_rows + visit % group_rows
        if input_bf16:
            asc.data_copy(raw, x_gm[row * hidden:], count=hidden)
            if add_residual:
                # Gamma has already been expanded into its permanent FP32 buffer.
                delta_raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, input_bytes + 4 * hidden, hidden)
                asc.data_copy(delta_raw, delta_gm[row * hidden:], count=hidden)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if add_residual:
                asc.cast(restored, delta_raw, asc.RoundMode.CAST_NONE, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(normalized, source, restored, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
                asc.data_copy(residual_gm[row * hidden:], rounded, count=hidden)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(source, rounded, asc.RoundMode.CAST_NONE, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            asc.data_copy(source, x_gm[row * hidden:], count=hidden)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
        total = row.cast(asc.float32) * 0.0
        if hidden == 5120:
            # Native FP32 mean on 910B folds 2048 lanes before its final vector reduction.
            asc.mul(normalized, source, source, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(normalized, normalized, 1.0 / hidden, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, normalized, normalized[2048:], count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, normalized[4096:], count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[1024:], count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[512:], count=512)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[256:], count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[128:], count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(restored, restored, restored[64:], count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(variance, restored, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            for column in asc.range(0, hidden, chunk):
                asc.mul(squares, source[column:], source[column:], count=chunk)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                if chunk == 256:
                    asc.add(scratch, squares, squares[64:], count=64)
                    asc.add(scratch[64:], squares[128:], squares[192:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.add(scratch, scratch, scratch[64:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                         src_rep_stride=8)
                elif chunk == 128:
                    asc.add(scratch, squares, squares[64:], count=64)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                    asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                         src_rep_stride=8)
                else:
                    asc.whole_reduce_sum(variance, squares, mask=chunk, repeat_time=1, dst_rep_stride=1,
                                         src_blk_stride=1, src_rep_stride=8)
                asc.set_flag(asc.HardEvent.V_S)
                asc.wait_flag(asc.HardEvent.V_S)
                total = total + variance.get_value(0)
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
        if hidden == 5120:
            asc.brcb(scratch, variance, 1, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(variance, scratch, eps, count=8)
        else:
            asc.duplicate(variance, total, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(variance, variance, 1.0 / hidden, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(variance, variance, eps, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if raw_rsqrt:
            asc.rsqrt(inverse, variance, count=8)
        else:
            asc.sqrt(variance, variance, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(ones, 1.0, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inverse, ones, variance, count=8)
        if hidden == 5120:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(scratch, inverse, 1, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(normalized, source, scratch, 64, hidden // 64, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
        else:
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            factor = inverse.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.muls(normalized, source, factor, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if add_residual:
            asc.wait_flag(asc.HardEvent.MTE3_V, 1)
        # HF RMSNorm converts normalized FP32 values back to the input BF16
        # dtype before its BF16 norm-weight multiplication.
        asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(restored, rounded, asc.RoundMode.CAST_NONE, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(normalized, restored, gamma_fp32, count=hidden)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=hidden)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        if group_rows == 4:
            asc.copy(nz_rows[visit % 4 * 16:].reinterpret_cast(asc.float16), rounded.reinterpret_cast(asc.float16), 128,
                     hidden // 128, scatter)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if visit % 4 == 3:
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
                asc.data_copy(out_gm[(row - 3) * 16:], nz_rows, asc.DataCopyParams(hidden // 16, 4, 0, rows - 4))
        elif packed_output:
            asc.data_copy(out_gm[row * 16:], rounded, asc.DataCopyParams(hidden // 16, 1, 0, rows - 1))
        else:
            asc.data_copy(out_gm[row * hidden:], rounded, count=hidden)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_add_kernel(x: asc.GlobalAddress, delta: asc.GlobalAddress, output: asc.GlobalAddress, elements: int,
                          tile: asc.ConstExpr[int]):
    x_gm, delta_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    delta_gm.set_global_buffer(delta)
    out_gm.set_global_buffer(output)
    a = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 0, tile)
    b = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 2 * tile, tile)
    a32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * tile, tile)
    b32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * tile, tile)
    result = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 12 * tile, tile)
    for offset in asc.range(asc.get_block_idx() * tile, elements, asc.get_block_num() * tile):
        count = (elements - offset).min(tile)
        asc.data_copy(a, x_gm[offset:], count=count)
        asc.data_copy(b, delta_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(a32, a, asc.RoundMode.CAST_NONE, count=count)
        asc.cast(b32, b, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(a32, a32, b32, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result, a32, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _tensor(value, name, *, bf16_only=False):
    if not isinstance(value, torch.Tensor):
        raise TypeError('%s must be a Tensor' % name)
    allowed = (torch.bfloat16, ) if bf16_only else (torch.bfloat16, torch.float32)
    if value.dtype not in allowed:
        raise TypeError('%s has an unsupported dtype' % name)
    if value.device.type != 'npu' or not value.is_contiguous() or value.numel() == 0:
        raise ValueError('%s must be a nonempty contiguous NPU tensor' % name)


def canonical_rmsnorm(x, gamma, eps=1e-6, *, name='norm', raw_rsqrt=False, residual_delta=None, packed_output=False):
    """Return BF16 ``BF16(x * inverse_rms) * BF16(gamma)``.

    Variance and normalization use FP32. The inverse uses sqrt/div by default;
    raw_rsqrt selects the unrefined hardware rsqrt explicitly. FP32 input is
    accepted for diagnostic entry points, but output boundaries remain BF16.
    With residual_delta, return the BF16 residual sum and its normalized result.
    """
    _tensor(x, 'x')
    _tensor(gamma, 'gamma')
    if x.ndim < 1 or gamma.ndim != 1 or gamma.shape[0] != x.shape[-1] or x.device != gamma.device:
        raise ValueError('Require x[...,H] and gamma[H] on one device')
    if not math.isfinite(eps) or eps <= 0 or type(raw_rsqrt) is not bool:
        raise ValueError('eps must be finite/positive and raw_rsqrt must be bool')
    hidden = x.shape[-1]
    chunk = min(hidden, _TILE)
    if hidden % 16 or hidden % chunk:
        raise ValueError('RMSNorm width must be 16-aligned and divisible by min(H,256)')
    ub_bytes = hidden * (x.element_size() + gamma.element_size() + 18) + chunk * 8 + 96
    if packed_output and hidden == 5120:
        ub_bytes += 4 * hidden * 2
    if ub_bytes >= _UB_BYTES:
        raise ValueError('Canonical RMSNorm local buffers exceed 192 KiB')
    rows = x.numel() // hidden
    if packed_output and (x.ndim != 2 or rows % 16 or rows > 65536):
        raise ValueError('Packed BF16 RMSNorm requires complete 16-row fragments and a representable DMA stride')
    add_residual = residual_delta is not None
    if add_residual:
        _tensor(residual_delta, 'residual_delta', bf16_only=True)
        if x.dtype != torch.bfloat16 or residual_delta.shape != x.shape or residual_delta.device != x.device:
            raise ValueError('Fused residual addition requires equal BF16 shapes and devices')
        residual = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    result = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    launch(_canonical_rmsnorm_kernel, min(40,
                                          rows // 4 if packed_output and hidden == 5120 else rows), x.device, x, gamma,
           result, residual_delta if add_residual else x, residual if add_residual else result, rows, hidden, chunk,
           float(eps), x.dtype == torch.bfloat16, gamma.dtype == torch.bfloat16, raw_rsqrt, add_residual, packed_output)
    return (residual, result) if add_residual else result


def canonical_add(x, delta, *, name='residual', carry=True):
    """Return BF16 addition, with explicit role names and two carry slots."""
    _tensor(x, 'x', bf16_only=True)
    _tensor(delta, 'delta', bf16_only=True)
    if x.shape != delta.shape or x.device != delta.device or x.numel() % 16:
        raise ValueError('BF16 addition requires equal shapes/device and a 16-aligned element count')
    if type(carry) is not bool:
        raise TypeError('carry must be bool')
    result = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    elements = x.numel()
    tile = _TILE
    if elements >= _MAX_BLOCKS * 8192:
        tile = 8192
    elif elements >= 5120:
        tile = 1024
    blocks = min(_MAX_BLOCKS, (elements + tile - 1) // tile)
    launch(_canonical_add_kernel, blocks, x.device, x, delta, result, elements, tile)
    return result
