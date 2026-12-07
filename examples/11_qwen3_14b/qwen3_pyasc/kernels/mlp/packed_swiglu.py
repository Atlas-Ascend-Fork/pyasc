# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream aligned BF16 gate and up activations in their common physical order."""
import asc
from asc.runtime.config import KernelType


@asc.jit(kernel_type=KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False, auto_sync=False)
def packed_swiglu(gate: asc.GlobalAddress, up: asc.GlobalAddress, out: asc.GlobalAddress, elements: int,
                  tile: asc.ConstExpr[int]):
    gate_gm, up_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate_gm.set_global_buffer(gate)
    up_gm.set_global_buffer(up)
    output_gm.set_global_buffer(out)
    x = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, tile)
    y = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * tile, tile)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8 * tile, tile)
    gates = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 12 * tile, 2 * tile)
    factors = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 16 * tile, 2 * tile)
    results = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 20 * tile, 2 * tile)
    core = asc.get_block_idx()
    cores = asc.get_block_num()
    steps = (elements // tile - core + cores - 1) // cores
    for step in asc.range(steps):
        slot = step % 2
        offset = (core + step * cores) * tile
        if step == 0:
            asc.data_copy(gates, gate_gm[offset:], count=tile)
            asc.data_copy(factors, up_gm[offset:], count=tile)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, slot)
        if step + 1 < steps:
            other = (step + 1) % 2
            if step >= 1:
                asc.wait_flag(asc.HardEvent.V_MTE2, other)
            asc.data_copy(gates[other * tile:], gate_gm[offset + cores * tile:], count=tile)
            asc.data_copy(factors[other * tile:], up_gm[offset + cores * tile:], count=tile)
            asc.set_flag(asc.HardEvent.MTE2_V, other)
        asc.cast(x, gates[slot * tile:], asc.RoundMode.CAST_NONE, count=tile)
        asc.cast(y, factors[slot * tile:], asc.RoundMode.CAST_NONE, count=tile)
        if step + 2 < steps:
            asc.set_flag(asc.HardEvent.V_MTE2, slot)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(denominator, x, -1.0, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1.0, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(x, x, denominator, count=tile)
        if step >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, slot)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # The model rounds SiLU to BF16 before multiplying by the up projection.
        asc.cast(results[slot * tile:], x, asc.RoundMode.CAST_RINT, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x, results[slot * tile:], asc.RoundMode.CAST_NONE, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x, x, y, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(results[slot * tile:], x, asc.RoundMode.CAST_RINT, count=tile)
        asc.set_flag(asc.HardEvent.V_MTE3, slot)
        asc.wait_flag(asc.HardEvent.V_MTE3, slot)
        asc.data_copy(output_gm[offset:], results[slot * tile:], count=tile)
        if step + 2 < steps:
            asc.set_flag(asc.HardEvent.MTE3_V, slot)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
