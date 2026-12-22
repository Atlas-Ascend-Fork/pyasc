# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 SwiGLU for joined or separate gate and up projections."""
import asc
import asc.runtime.config as config
import torch

from .launch import launch
from .rmsnorm import _MAX_BLOCKS, _TILE, _tensor


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _canonical_swiglu_kernel(gate: asc.GlobalAddress, up: asc.GlobalAddress, output: asc.GlobalAddress, elements: int,
                             tile: asc.ConstExpr[int], joined_width: asc.ConstExpr[int] = 0):
    gate_gm, up_gm, out_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate_gm.set_global_buffer(gate)
    up_gm.set_global_buffer(up)
    out_gm.set_global_buffer(output)
    gate_raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 0, tile)
    up_raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECIN, 2 * tile, tile)
    gate32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * tile, tile)
    up32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * tile, tile)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * tile, tile)
    result32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 16 * tile, tile)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 20 * tile, tile)
    tasks = (elements + tile - 1) // tile
    if joined_width:
        tasks = elements // joined_width * ((joined_width + tile - 1) // tile)
    for task in asc.range(asc.get_block_idx(), tasks, asc.get_block_num()):
        offset = task * tile
        count = (elements - offset).min(tile)
        gate_offset = offset
        up_offset = offset
        if joined_width:
            tiles_per_row = (joined_width + tile - 1) // tile
            row = task // tiles_per_row
            column = (task % tiles_per_row) * tile
            offset = row * joined_width + column
            count = (joined_width - column).min(tile)
            gate_offset = row * (2 * joined_width) + column
            up_offset = gate_offset + joined_width
        asc.data_copy(gate_raw, gate_gm[gate_offset:], count=count)
        asc.data_copy(up_raw, up_gm[up_offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.cast(gate32, gate_raw, asc.RoundMode.CAST_NONE, count=count)
        asc.cast(up32, up_raw, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(denominator, gate32, -1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # HF SiLU divides directly. Reciprocal followed by multiplication
        # crosses the BF16 rounding midpoint for the finite input 5.9375.
        asc.div(result32, gate32, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # F.silu(gate_bf16) produces BF16 before the separate up multiplication.
        asc.cast(rounded, result32, asc.RoundMode.CAST_RINT, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(result32, rounded, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result32, result32, up32, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(rounded, result32, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(out_gm[offset:], rounded, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def canonical_swiglu(gate, up=None, *, name='swiglu', out=None):
    """Return ``BF16(BF16(silu(gate_bf16)) * up_bf16)``."""
    _tensor(gate, 'gate', bf16_only=True)
    joined_width = 0
    if up is None:
        if gate.ndim != 2 or gate.shape[1] < 32 or gate.shape[1] % 32:
            raise ValueError('Joined SwiGLU requires two equal 16-aligned projections per row')
        joined_width = gate.shape[1] // 2
        up = gate
        shape = (gate.shape[0], joined_width)
    else:
        _tensor(up, 'up', bf16_only=True)
        if gate.shape != up.shape or gate.device != up.device or gate.numel() % 16:
            raise ValueError('BF16 SwiGLU requires equal shapes/device and a 16-aligned element count')
        shape = gate.shape
    result = torch.empty(shape, dtype=torch.bfloat16, device=gate.device) if out is None else out
    if out is not None:
        _tensor(out, 'swiglu output', bf16_only=True)
        if out.shape != shape or out.device != gate.device:
            raise ValueError("Incompatible SwiGLU destination")
    elements = result.numel()
    # Each element uses 22 bytes of UB including the explicitly rounded SiLU.
    # Full prefill tensors can use an 8192-element tile (176 KiB per vector core).
    tile = _TILE
    if elements >= _MAX_BLOCKS * 8192:
        tile = 8192
    elif elements >= 17408:
        tile = 2048
    blocks = min(_MAX_BLOCKS, (elements + tile - 1) // tile)
    launch(_canonical_swiglu_kernel, blocks, gate.device, gate, up, result, elements, tile, joined_width)
    return result
