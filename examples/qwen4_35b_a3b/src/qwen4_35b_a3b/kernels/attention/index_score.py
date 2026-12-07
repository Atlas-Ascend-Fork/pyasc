# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compute QSA compressed-key scores and reduce the four index heads in FP32."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from ..linear.routed_projection import _launch_cube, _workspace
from ..deltanet.chunk_scan import _plan as fp32_plan


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _index_product(query: asc.GlobalAddress, keys: asc.GlobalAddress, result: asc.GlobalAddress,
                   tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress, batches: int, rows: int, columns: int,
                   pitch: int, key_batch: int, query_batch: int, depth: asc.ConstExpr[int]):
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(query)
    b.set_global_buffer(keys)
    c.set_global_buffer(result)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_hf32(False)
    row_tiles = rows.ceildiv(64)
    col_tiles = columns.ceildiv(128)
    for job in asc.range(asc.get_block_idx(), batches * row_tiles * col_tiles, asc.get_block_num()):
        batch = job // (row_tiles * col_tiles)
        row = job % row_tiles * 64
        col = job // row_tiles % col_tiles * 128
        a.set_global_buffer(query + batch * query_batch + row * 128)
        b.set_global_buffer(keys + batch * key_batch + col * 128)
        c.set_global_buffer(result + (batch * rows + row) * pitch + col)
        mm.set_org_shape(rows, columns, depth, depth, pitch)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, True)
        mm.set_tail((rows - row).min(64).cast(asc.int32), (columns - col).min(128).cast(asc.int32), 128)
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _combine(src: asc.GlobalAddress, dest: asc.GlobalAddress, rows: int, columns: int, pitch: int):
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src)
    out.set_global_buffer(dest)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16384)
    data = buf.get(asc.float32)
    tiles = columns.ceildiv(1024)
    for job in asc.range(asc.get_block_idx(), rows * tiles, asc.get_block_num()):
        row, col = job // tiles, job % tiles * 1024
        width = (columns - col).min(1024)
        aligned = width.ceildiv(8) * 8
        for h in asc.static_range(4):
            asc.data_copy(data[h * 1024:], inp[(row * 4 + h) * pitch + col:], count=aligned)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.relu(data, data, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # 950PR reduces the noncontiguous four-head axis by pairing opposite heads.
        asc.add(data, data, data[2048:], count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(data, data, data[1024:], count=aligned)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(data, data, 0.08838834764831845, count=width)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(out[row * columns + col:], data, asc.DataCopyExtParams(1, width * 4, 0, 0, 0))
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def index_scores(query, keys):
    batch, length = query.shape[:2]
    columns = keys.size(1)
    pitch = (columns + 15) // 16 * 16
    rows = length * 4
    dst = query.new_empty((batch, length, 4, pitch), dtype=torch.float32)
    current = stream_id(query.device)
    query, keys = query.float(), keys.float()
    tile, blob = fp32_plan(64, 128, 128, True, query.device, current)
    blocks = min(28, batch * ((rows + 63) // 64) * ((columns + 127) // 128))
    if keys.stride()[1:] != (128, 1):
        keys = keys.contiguous()
    if query.stride()[1:] != (512, 128, 1):
        query = query.contiguous()
    _launch_cube(_index_product, blocks, (query, keys, dst), tile, blob, _workspace(query.device, current), 128,
                 current, (batch, rows, columns, pitch, keys.stride(0), query.stride(0)))
    output = dst.new_empty((batch, length, columns))
    blocks = min(56, batch * length * ((columns + 1023) // 1024))
    launch(_combine, blocks, (dst, output), (), dimensions=(batch * length, columns, pitch))
    return output
