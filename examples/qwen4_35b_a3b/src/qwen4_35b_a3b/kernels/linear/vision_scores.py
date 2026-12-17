# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compute visual attention scores with explicit L1, L0 and Cube operations."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _visual_scores(query: asc.GlobalAddress, key: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, pitch: int,
                   jobs: int, query_pitch: int, tile_rows: asc.ConstExpr[int], tile_keys: asc.ConstExpr[int],
                   depth: asc.ConstExpr[int]):
    # A visual head has 72 channels padded to 128. One MMAD covers the entire reduction.
    row_tiles, col_tiles = rows.ceildiv(tile_rows), pitch.ceildiv(tile_keys)
    for tile in asc.range(asc.get_block_idx(), jobs, asc.get_block_num()):
        head = tile // (row_tiles * col_tiles)
        row, col = tile // col_tiles % row_tiles * tile_rows, tile % col_tiles * tile_keys
        height, width = (rows - row).min(tile_rows), (pitch - col).min(tile_keys)
        padded_height = height.ceildiv(16) * 16
        q, k, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        q.set_global_buffer(query + (head * query_pitch + row) * 128)
        k.set_global_buffer(key + (head * pitch + col) * 128)
        out.set_global_buffer(dst + (head * rows + row) * pitch + col)
        # Cube SRAM: A1 [0..2*panel B), B1 [2*panel B..) single-buffered; // 256 = 16x16 BF16 fractal blocks.
        panel = tile_rows * depth
        a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, panel)
        b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * panel, tile_keys * depth)
        a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, panel)
        b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, tile_keys * depth)
        acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_rows * tile_keys)
        asc.data_copy(a1, q, asc.Nd2NzParams(1, height, depth, 0, 128, padded_height, 1, 0))
        asc.data_copy(b1, k, asc.Nd2NzParams(1, width, depth, 0, 128, width, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
        asc.load_data(a2, a1, asc.LoadData2DParams(0, padded_height * depth // 256, 1, 0, 0, False, 0))
        asc.load_data(b2, b1, asc.LoadData2DParams(0, width * depth // 256, 1, 0, 0, False, 0))
        asc.set_flag(asc.HardEvent.MTE1_M, 0)
        asc.wait_flag(asc.HardEvent.MTE1_M, 0)
        asc.mmad(
            acc, a2, b2,
            asc.MmadParams(m=padded_height, n=width, k=depth, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(
            out, acc,
            asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=padded_height, dst_stride=pitch,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _score_panels(query: asc.GlobalAddress, key: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, pitch: int,
                  jobs: int, query_pitch: int, stride: int, tile_rows: asc.ConstExpr[int],
                  tile_keys: asc.ConstExpr[int], depth: asc.ConstExpr[int], panels: asc.ConstExpr[int]):
    # Keep Q in L0A while alternating key panels in L1 and L0B.
    row_tiles, col_tiles = rows.ceildiv(tile_rows), pitch.ceildiv(tile_keys * panels)
    for tile in asc.range(asc.get_block_idx(), jobs, asc.get_block_num()):
        head = tile // (row_tiles * col_tiles)
        row, col = tile // col_tiles % row_tiles * tile_rows, tile % col_tiles * (tile_keys * panels)
        height, width = (rows - row).min(tile_rows), (pitch - col).min(tile_keys * panels)
        padded_height = height.ceildiv(16) * 16
        q, k, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        q.set_global_buffer(query + (head * query_pitch + row) * 128)
        k.set_global_buffer(key + (head * pitch + col) * 128)
        out.set_global_buffer(dst + (head * rows + row) * stride + col)
        # Cube SRAM: A1/A2 keep Q resident [0..2*panel B); B1/B2 double-buffer key panels at [2*panel B..).
        panel = tile_rows * depth
        a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, panel)
        b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * panel, 2 * tile_keys * depth)
        a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, panel)
        b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * tile_keys * depth)
        acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_rows * tile_keys * panels)
        asc.data_copy(a1, q, asc.Nd2NzParams(1, height, depth, 0, 128, padded_height, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
        asc.load_data(a2, a1, asc.LoadData2DParams(0, padded_height * depth // 256, 1, 0, 0, False, 0))
        count = width.ceildiv(tile_keys)
        for i in asc.range(count):
            bank = i % 2
            live_keys = (width - i * tile_keys).min(tile_keys)
            offset = bank * tile_keys * depth
            if i >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(b1[offset:], k[i * tile_keys * 128:],
                          asc.Nd2NzParams(1, live_keys, depth, 0, 128, live_keys, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            if i >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
            asc.load_data(b2[offset:], b1[offset:], asc.LoadData2DParams(0, live_keys * depth // 256, 1, 0, 0, False,
                                                                         0))
            if i + 2 < count:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, bank)
            asc.wait_flag(asc.HardEvent.MTE1_M, bank)
            asc.mmad(
                acc[i * tile_keys * padded_height:], a2, b2[offset:],
                asc.MmadParams(m=padded_height, n=live_keys, k=depth, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=True))
            if i + 2 < count:
                asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
            if width != tile_keys * panels:
                # Drain both banks before reusing a partial key tile.
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(
            out, acc,
            asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=padded_height, dst_stride=stride,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def visual_scores(query, key, *, channels=128):
    """Compute QK for 128-wide packed heads, skipping trailing zero channels.

    Multi-panel scores have a physical key stride aligned to 256 elements.
    The attention mask and value layout use the original key count.
    """
    heads, rows, _ = query.shape
    keys = key.size(1)
    pitch = (keys + 15) // 16 * 16
    if not 1 <= channels <= 128:
        raise ValueError("Expected one to 128 live channels per packed visual head")
    if query.stride()[-2:] != (128, 1) or query.stride(0) % 128:
        query = query.contiguous()
    if keys != pitch:
        # Independent callers may supply a key count that is not a full Cube block.
        packed = key.new_zeros((heads, pitch, 128))
        packed[:, :keys].copy_(key)
        key = packed
    else:
        key = key.contiguous()
    # depth <= 80 fits 72 visual channels rounded to 16; 32768 bf16 = 64 KiB L0B budget; 28 AIC cores / 65535 grid cap.
    depth = (channels + 15) // 16 * 16
    panel_count = 4 if depth <= 80 and pitch >= 2048 else 1
    if panel_count == 4 or pitch <= 512:
        tile_rows, tile_keys = 128, 128
    elif rows <= 384:
        tile_rows, tile_keys = 160, min(384, 32768 // depth // 16 * 16)
    else:
        tile_rows, tile_keys = 256, 256
    keys_per_job = tile_keys * panel_count
    tiles = heads * ((rows + tile_rows - 1) // tile_rows) * ((pitch + keys_per_job - 1) // keys_per_job)
    stride = (pitch + 255) // 256 * 256 if panel_count == 4 else pitch
    scores = query.new_empty((heads, rows, stride))
    if tiles:
        blocks = min(tiles, 65535 if pitch <= 512 else 28)
        dimensions = (rows, pitch, tiles, query.stride(0) // 128)
        if panel_count == 4:
            launch(_score_panels, blocks, (query, key, scores), (tile_rows, tile_keys, depth, panel_count),
                   dimensions=(*dimensions, stride))
        else:
            launch(_visual_scores, blocks, (query, key, scores), (tile_rows, tile_keys, depth), dimensions=dimensions)
    return scores if keys == pitch else scores[..., :keys].contiguous()
