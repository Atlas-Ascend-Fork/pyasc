# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 forward substitution for the 64-token DeltaNet prefill chunk."""

from functools import lru_cache

import asc
from asc.runtime import config
import torch
from torch.overrides import TorchFunctionMode

from ..runtime.launch import launch


@asc.jit
def _accumulate(dst, source, coefficients, rows, width: asc.ConstExpr[int]):
    # Every repeat advances one RHS row. Its scalar coefficient fills an aligned block.
    for coltile in asc.static_range(width // 64):
        asc.mul_add_dst(
            dst[coltile * 64:],
            source[coltile * 64:],
            coefficients,
            mask=64,
            repeat_times=rows,
            repeat_params=asc.BinaryRepeatParams(1, 1, 0, width // 8, 0, 1),
        )


@asc.jit
def _subtract_panel(a, x, acc, wide, row_start, row_end, col_start: asc.ConstExpr[int], col_end: asc.ConstExpr[int],
                    width: asc.ConstExpr[int]):
    rows = row_end - row_start
    asc.duplicate(acc, 0.0, count=rows * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for first in asc.static_range(col_start, col_end, 16):
        cols = min(16, col_end - first)
        asc.brcb(wide, a[first * 64:], repeat_times=8 * cols, repeat_params=asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for offset in asc.static_range(cols):
            _accumulate(acc, x[(first + offset) * width:], wide[offset * 512 + row_start * 8:], rows, width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(x[row_start * width:], x[row_start * width:], acc, count=rows * width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit
def _diagonal_panel(negative_a, x, wide, start: asc.ConstExpr[int], end: asc.ConstExpr[int], width: asc.ConstExpr[int]):
    asc.brcb(wide, negative_a[start * 64:], repeat_times=8 * (end - start - 1),
             repeat_params=asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for col in asc.static_range(start, end - 1):
        _accumulate(x[(col + 1) * width:], x[col * width:], wide[(col - start) * 512 + (col + 1) * 8:], end - col - 1,
                    width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _solve(
    a_ptr: asc.GlobalAddress,
    b_ptr: asc.GlobalAddress,
    k_ptr: asc.GlobalAddress,
    out_ptr: asc.GlobalAddress,
    key_out_ptr: asc.GlobalAddress,
    width: asc.ConstExpr[int],
):
    batch = asc.get_block_idx()
    ag, bg, og = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ag.set_global_buffer(a_ptr + batch * 4096)
    bg.set_global_buffer(b_ptr + batch * 8192)
    og.set_global_buffer(out_ptr + batch * 8192)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Sixteen columns of coefficients, each broadcast into eight FP32 lanes per row.
    pipe.init_buffer(buf, (16384 + 88 * width) * 4)
    a = buf.get(asc.float32)
    x = a[4096:]
    acc = x[64 * width:]
    negative_a = acc[24 * width:]
    wide = negative_a[4096:]
    asc.data_copy(a, ag, count=4096)
    if width == 256:
        kg = asc.GlobalTensor()
        kg.set_global_buffer(k_ptr + batch * 8192)
        # Interleave the two 128-column right-hand sides in the on-chip buffer.
        asc.data_copy(x, bg, asc.DataCopyParams(64, 16, 0, 16))
        asc.data_copy(x[128:], kg, asc.DataCopyParams(64, 16, 0, 16))
    else:
        asc.data_copy(x, bg, count=8192)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # These panel boundaries reproduce the reference solve's FP32 rounding on 950PR.
    asc.muls(negative_a, a, -1.0, count=4096)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    _diagonal_panel(negative_a, x, wide, 0, 12, width)
    _subtract_panel(a, x, acc, wide, 12, 24, 0, 12, width)
    _diagonal_panel(negative_a, x, wide, 12, 24, width)
    _subtract_panel(a, x, acc, wide, 24, 36, 0, 24, width)
    _diagonal_panel(negative_a, x, wide, 24, 36, width)
    _subtract_panel(a, x, acc, wide, 36, 40, 0, 36, width)
    _diagonal_panel(negative_a, x, wide, 36, 40, width)
    _subtract_panel(a, x, acc, wide, 40, 64, 0, 40, width)
    _diagonal_panel(negative_a, x, wide, 40, 52, width)
    _subtract_panel(a, x, acc, wide, 52, 64, 40, 52, width)
    _diagonal_panel(negative_a, x, wide, 52, 64, width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if width == 256:
        ko = asc.GlobalTensor()
        ko.set_global_buffer(key_out_ptr + batch * 8192)
        asc.data_copy(og, x, asc.DataCopyParams(64, 16, 16, 0))
        asc.data_copy(ko, x[128:], asc.DataCopyParams(64, 16, 16, 0))
    else:
        asc.data_copy(og, x, count=8192)


@lru_cache(maxsize=8)
def _eye64(device, current):
    return torch.eye(64, dtype=torch.float32, device=device).contiguous()


def solve(a, rhs, keys=None):
    matrices = a.transpose(-1, -2).contiguous().view(-1, 64, 64)
    rows = rhs.contiguous().view(-1, 64, 128)
    out = torch.empty_like(rows)
    paired = keys is not None
    key_rows = keys.contiguous().view_as(rows) if paired else rows
    key_out = torch.empty_like(rows) if paired else out
    # Multiplying by an explicit inverse changes FP32 rounding even for a single 32-head prompt.
    for start in range(0, len(rows), 65535):
        block = rows[start:start + 65535]
        launch(
            _solve,
            len(block),
            (matrices[start:], block, key_rows[start:], out[start:], key_out[start:]),
            (256 if paired else 128, ),
        )
    if paired:
        return out.view_as(rhs), key_out.view_as(keys)
    return out.view_as(rhs)


class _ChunkSolve(TorchFunctionMode):
    """Keep the pinned DeltaNet algorithm and replace its two unit-lower solves."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (func is torch.linalg.solve_triangular and len(args) == 2 and kwargs.get("upper") is False
                and kwargs.get("unitriangular") is True and kwargs.get("left", True) and "out" not in kwargs):
            a, rhs = args
            if (a.device.type == "npu" and a.device == rhs.device and a.dtype == rhs.dtype == torch.float32
                    and a.shape[-2:] == (64, 64) and rhs.shape == (*a.shape[:-1], 128)):
                return solve(a, rhs)
        return func(*args, **kwargs)


def chunk_forward(self, *args, **kwargs):
    with _ChunkSolve():
        return type(self).forward(self, *args, **kwargs)
