# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""QSA Cube products that directly address shared KV heads and ragged score rows."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch, stream_id
from ..linear.routed_projection import _launch_cube, _plan, _workspace
from ..linear.split_projection import _sum_splits


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _attention_product(x: asc.GlobalAddress, kv: asc.GlobalAddress, output: asc.GlobalAddress,
                       tiling: asc.adv.TCubeTiling, workspace: asc.GlobalAddress, rows: int, keys: int, pitch: int,
                       kv_stride: int, x_stride: int, kv_row: int, x_row: int, spec: asc.ConstExpr[tuple]):
    groups, heads_per_kv, scores, parts = spec
    a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(x)
    b.set_global_buffer(kv)
    c.set_global_buffer(output)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False),
        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, scores),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, c.dtype),
    )
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    columns = keys if scores else 256
    target_pitch = pitch if scores else 256
    depth = 256 if scores else keys
    step = (depth + parts - 1) // parts
    row_tiles = rows.ceildiv(tiling.single_core_m)
    col_tiles = (columns + tiling.single_core_n - 1) // tiling.single_core_n
    grid = row_tiles * col_tiles
    for job in asc.range(asc.get_block_idx(), groups * grid * parts, asc.get_block_num()):
        part = job // (grid * groups)
        group = job // grid % groups
        row = job % row_tiles * tiling.single_core_m
        col = job // row_tiles % col_tiles * tiling.single_core_n
        begin = part * step
        if scores:
            a.set_global_buffer(x + group * x_stride + row * x_row)
            b.set_global_buffer(kv + (group // heads_per_kv) * kv_stride + col * kv_row)
            mm.set_org_shape(rows, keys, x_row, kv_row, pitch)
        else:
            a.set_global_buffer(x + group * x_stride + row * x_row + begin)
            b.set_global_buffer(kv + (group // heads_per_kv) * kv_stride + begin * kv_row + col)
            mm.set_org_shape(rows, kv_row, x_row, keys, 256)
        c.set_global_buffer(output + ((part * groups + group) * rows + row) * target_pitch + col)
        mm.set_tensor_a(a, False)
        mm.set_tensor_b(b, scores)
        mm.set_tail((rows - row).min(tiling.single_core_m).cast(asc.int32),
                    (columns - col).min(tiling.single_core_n).cast(asc.int32),
                    (depth - begin).min(step).cast(asc.int32))
        mm.iterate_all(c)
    mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def attention_product(x, kv, *, scores):
    groups, rows = x.shape[:2]
    kv_groups, keys = kv.shape[:2]
    pitch = (keys + 15) // 16 * 16 if scores else x.size(-1)
    columns = keys if scores else 256
    # Reproduce the long-K batched MatMul reduction on the 28-core 950PR.
    tiles = groups * ((rows + 255) // 256)
    parts = 28 // tiles if not scores and keys > 3840 and tiles <= 14 else 1
    depth = 256 if scores else (keys + parts - 1) // parts
    output = x.new_empty((groups, rows, pitch if scores else 256))
    dest = x.new_empty((parts, *output.shape), dtype=torch.float32) if parts > 1 else output
    current = stream_id(x.device)
    cores = max(1, 28 // (groups * parts))
    # Cache plans by length bucket. Logical dimensions travel with each submission.
    tiling, blob = _plan((columns + 127) // 128 * 128, (depth + 127) // 128 * 128, max(16, rows), cores, x.device,
                         current, fp32_output=parts > 1, transpose_b=scores)
    row_tiles = (rows + tiling.single_core_m - 1) // tiling.single_core_m
    col_tiles = (columns + tiling.single_core_n - 1) // tiling.single_core_n
    blocks = min(28, groups * parts * row_tiles * col_tiles)
    if kv.stride(-1) != 1 or kv.stride(1) < 256:
        kv = kv.contiguous()
    if x.stride(-1) != 1 or x.stride(1) < x.size(-1):
        x = x.contiguous()
    _launch_cube(
        _attention_product, blocks, (x, kv, dest), tiling, blob, _workspace(x.device, current),
        (groups, groups // kv_groups, scores, parts), current,
        dimensions=(rows, keys, pitch, kv.stride(0), x.stride(0), max(256, kv.stride(1)), max(x.size(-1), x.stride(1))))
    if parts > 1:
        launch(_sum_splits, min(56, (output.numel() + 2047) // 2048), (dest, output), (parts, False),
               dimensions=(output.numel(), 256))
    return output
