# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 SwiGLU for Qwen4's 512-wide shared and routed experts."""

import asc
import asc.runtime.config as config
import torch

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _swiglu(
    g: asc.GlobalAddress,
    u: asc.GlobalAddress,
    out: asc.GlobalAddress,
    shared: asc.GlobalAddress,
    stride: asc.ConstExpr[int],
    width: asc.ConstExpr[int],
    tile: asc.ConstExpr[int],
    tail: asc.ConstExpr[int],
    shared_stride: asc.ConstExpr[int],
):
    block = asc.get_block_idx()
    row = block * tile
    gate, up, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate.set_global_buffer(g + row * stride)
    up.set_global_buffer(u + row * stride)
    dst.set_global_buffer(out + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*width*12 B): fp32 val/work (2*t*w = 8*t*w B) + bf16 raw/other (2*t*w = 4*t*w B).
    pipe.init_buffer(buf, tile * width * 12)
    val = buf.get(asc.float32)
    work = val[tile * width:]
    raw = buf.get(asc.bfloat16)[4 * tile * width:]
    other = raw[tile * width:]
    rows = block * 0 + tile
    if tail and block == asc.get_block_num() - 1:
        rows = block * 0 + tail
    num = rows * width
    params = asc.DataCopyParams(rows.cast(asc.uint16), width // 16, (stride - width) // 16, 0)
    if shared_stride:
        routes = asc.get_block_num() // 9 * 8
        if row >= routes:
            src = asc.GlobalTensor()
            src.set_global_buffer(shared + (row - routes) * shared_stride)
            asc.data_copy(raw, src, count=width)
            asc.data_copy(other, src[width:], count=width)
        else:
            asc.data_copy(raw, gate, count=width)
            asc.data_copy(other, up, count=width)
    else:
        asc.data_copy(raw, gate, params)
        asc.data_copy(other, up, params)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(work, val, -1.0, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(work, work, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(work, work, 1.0, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(val, val, work, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Round SiLU to BF16 before multiplying by the up projection.
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=num)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(raw, raw, other, count=num)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=num)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _swiglu_persistent(g: asc.GlobalAddress, u: asc.GlobalAddress, out: asc.GlobalAddress, shared: asc.GlobalAddress,
                       total_rows: int, routes: int, stride: asc.ConstExpr[int], shared_stride: asc.ConstExpr[int],
                       tile: asc.ConstExpr[int]):
    gate, up, dst, src = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile * 10240 B; 512-wide expert gate/up): fp32 val/work (2*tile*512 = 4096*tile B),
    # bf16[tile*2048..]: ping-pong raw_g/raw_u/raw_o (3 * 2 * tile * 512 = 6144*tile B).
    pipe.init_buffer(buf, tile * 10240)
    val = buf.get(asc.float32)
    work = val[tile * 512:]
    raw_g = buf.get(asc.bfloat16)[tile * 2048:]
    raw_u = raw_g[tile * 1024:]
    raw_o = raw_u[tile * 1024:]

    jobs = total_rows.ceildiv(tile)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (jobs - bid).ceildiv(bnum) if jobs > bid else bid * 0
    for it in asc.range(n_it):
        job = bid + it * bnum
        bank = it % 2
        b_o = bank * tile * 512
        row = job * tile
        rows = (total_rows - row).min(tile)
        num = rows * 512
        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        if shared_stride:
            if row >= routes:
                src.set_global_buffer(shared + (row - routes) * shared_stride)
                asc.data_copy(raw_g[b_o:], src, count=512)
                asc.data_copy(raw_u[b_o:], src[512:], count=512)
            else:
                gate.set_global_buffer(g + row * stride)
                up.set_global_buffer(u + row * stride)
                asc.data_copy(raw_g[b_o:], gate, count=512)
                asc.data_copy(raw_u[b_o:], up, count=512)
        else:
            gate.set_global_buffer(g + row * stride)
            up.set_global_buffer(u + row * stride)
            params = asc.DataCopyParams(rows.cast(asc.uint16), 32, (stride - 512) // 16, 0)
            asc.data_copy(raw_g[b_o:], gate, params)
            asc.data_copy(raw_u[b_o:], up, params)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        asc.cast(val, raw_g[b_o:], asc.RoundMode.CAST_NONE, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(work, val, -1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(work, work, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(work, work, 1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(val, val, work, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(raw_o[b_o:], val, asc.RoundMode.CAST_RINT, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(raw_o[b_o:], raw_o[b_o:], raw_u[b_o:], count=num)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        dst.set_global_buffer(out + row * 512)
        asc.data_copy(dst, raw_o[b_o:], count=num)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def swiglu(gate, up, *, shared=None):
    if gate.dtype != torch.bfloat16 or gate.device.type != "npu" or gate.ndim != 2 or gate.size(1) != 512:
        raise ValueError("Expected a BF16 NPU matrix with 512 columns")
    if up.device != gate.device or up.dtype != gate.dtype or up.shape != gate.shape:
        raise ValueError("gate and up must have the same shape, device and dtype")
    # Projections may be separate matrices or two column slices of a packed matrix.
    if (gate.stride() != up.stride() or gate.stride(1) != 1 or gate.stride(0) < 512 or gate.stride(0) % 16
            or (gate.stride(0) - 512) // 16 > 65535):
        gate, up = gate.contiguous(), up.contiguous()
    if shared is not None:
        if len(gate) != 8 * len(shared) or len(shared) > 64 or shared.stride(1) != 1 or shared.size(1) < 1024:
            raise ValueError("Expected eight routed gate/up pairs and one packed shared pair per decode token")
        output = gate.new_empty((len(gate) + len(shared), 512))
        if len(shared) >= 2:
            launch(_swiglu_persistent, min(56, len(output)), (gate, up, output, shared),
                   (gate.stride(0), shared.stride(0), 1), dimensions=(len(output), len(gate)))
        else:
            launch(_swiglu, len(output), (gate, up, output, shared), (gate.stride(0), 512, 1, 0, shared.stride(0)))
        return output
    output = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    if len(gate) >= 128 and len(gate) * gate.stride(0) < (1 << 31):
        jobs = (len(gate) + 15) // 16
        launch(_swiglu_persistent, min(56, jobs), (gate, up, output, gate), (gate.stride(0), 0, 16),
               dimensions=(len(gate), 0))
        return output
    tile = 16 if len(gate) >= 1024 else 1
    max_rows = 65535 * tile
    if 0 < len(gate) <= max_rows:
        launch(_swiglu, (len(gate) + tile - 1) // tile, (gate, up, output, gate),
               (gate.stride(0), 512, tile, len(gate) % tile, 0))
        return output
    for start in range(0, len(gate), max_rows):
        end = min(start + max_rows, len(gate))
        rows = end - start
        launch(
            _swiglu,
            (rows + tile - 1) // tile,
            (gate[start:end], up[start:end], output[start:end], gate),
            (gate.stride(0), 512, tile, rows % tile, 0),
        )
    return output
