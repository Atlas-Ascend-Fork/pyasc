# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 SwiGLU on packed gate/up rows produced by the Qwen3 MLP."""

import ctypes

import asc
import asc.runtime.config as config
import torch

from kernels import p6


@asc.jit
def _silu_values(x, y, work, raw, tile: asc.ConstExpr[int], slot=0):
    # Sync MTE2 -> V and V -> MTE3 on the ping-pong HardEvent ID `slot` (0 or 1; 0 when single-buffered).
    asc.set_flag(asc.HardEvent.MTE2_V, slot)
    asc.wait_flag(asc.HardEvent.MTE2_V, slot)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.cast(y, raw[tile:], asc.RoundMode.CAST_NONE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Compute SiLU(x) * y = x / (1 + exp(-x)) * y in FP32, then round back to BF16 in-place.
    asc.muls(work, x, -1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(work, work, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(work, work, 1.0, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, work, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, y, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, slot)
    asc.wait_flag(asc.HardEvent.V_MTE3, slot)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False, auto_sync=False)
def stream_swiglu(src: asc.GlobalAddress, dst: asc.GlobalAddress, m: int, tile: asc.ConstExpr[int],
                  panels: asc.ConstExpr[bool]):
    # Two independent GM DMA slots share the vector-only FP32 workspace.
    # One 8192-element job occupies 160 KiB including both BF16 slots.
    gate, out = asc.GlobalTensor(), asc.GlobalTensor()
    gate.set_global_buffer(src)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (20 * tile B; 163840 B = 160 KiB at tile=8192):
    # fp32 x[0..tile), y[tile..2*tile), work[2*tile..3*tile) = 12 * tile B (= 6 * tile bf16);
    # bf16 slots[6*tile..10*tile) = 8 * tile B (2 ping-pong banks x 2 gate/up halves x tile bf16).
    pipe.init_buffer(buf, 20 * tile)
    x = buf.get(asc.float32)
    y, work = x[tile:], x[2 * tile:]
    slots = buf.get(asc.bfloat16)[6 * tile:]
    # Pre-signal both double-buffer MTE3 -> MTE2 HardEvent IDs (0 and 1).
    for bank in asc.static_range(2):
        asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
    core = asc.get_block_idx()
    cores = asc.get_block_num()
    # Qwen3-8B intermediate_size = 12288; alternate DMA bank (slot 0/1) across core iterations.
    for job in asc.range(core, m * 12288 // tile, cores):
        slot = job // cores % 2
        raw = slots[slot * tile * 2:]
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, slot)
        if panels:
            # One K64 panel by 64 or 128 rows. Fetch four long NZ stripes,
            # then scatter complete 16x16 fractals into the Cube tile order.
            # K64 panel width = 64 ch (height = 64 at tile=4096, 128 at tile=8192); NZ C0 = 16 bf16 (32 B block).
            # DataCopyParams(block_count=4 stripes, block_len=height blocks, src_stride=m-height blocks, dst_stride=0).
            # Packed up NZ matrix starts after the 12288 * m bf16 gate matrix.
            height = tile // 64
            col = job // (m // height) * 64
            row = job % (m // height) * height
            start = col * m + row * 16
            transfer = asc.DataCopyParams(4, height, m - height, 0)
            asc.data_copy(raw, gate[start:], transfer)
            asc.data_copy(raw[tile:], gate[start + 12288 * m:], transfer)
        else:
            # Row-major interleaved [gate(12288), up(12288)] = 24576 bf16/row, split into 2 halves (tile=6144).
            start = job // 2 * 24576 + job % 2 * tile
            asc.data_copy(raw, gate[start:], count=tile)
            asc.data_copy(raw[tile:], gate[start + 12288:], count=tile)
        _silu_values(x, y, work, raw, tile, slot)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if panels:
            # Store K64 layout [K/64, m/16, 4, 16, 16]: 4 x 16-ch stripes, 16*16 = 256 bf16 (16 blocks) per fractal.
            # DataCopyParams(block_count=height//16, block_len=16 blocks, src_stride=0, dst_stride=48 = 3*16 blocks).
            for stripe in asc.static_range(4):
                asc.data_copy(out[col * m + row * 64 + stripe * 256:], raw[stripe * height * 16:],
                              asc.DataCopyParams(height // 16, 16, 0, 48))
        else:
            asc.data_copy(out[job * tile:], raw, count=tile)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, slot)
    # Drain both double-buffer MTE3 -> MTE2 HardEvent IDs (0 and 1).
    for bank in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def swiglu_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, width: asc.ConstExpr[int], tile: asc.ConstExpr[int],
                  packed: asc.ConstExpr[bool] = False, half_length: int = 0, first_block: int = 0):
    block = asc.get_block_idx() + first_block
    row = block // (width // tile)
    col = block % (width // tile) * tile
    gate = asc.GlobalTensor()
    up = asc.GlobalTensor()
    result = asc.GlobalTensor()
    if packed:
        gate.set_global_buffer(src + block * tile)
        up.set_global_buffer(src + half_length + block * tile)
        result.set_global_buffer(dst + block * tile)
    else:
        gate.set_global_buffer(src + row * 2 * width + col)
        up.set_global_buffer(src + row * 2 * width + width + col)
        result.set_global_buffer(dst + row * width + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16 * tile B): fp32 x/y/work (3 * 4 * tile = 12 * tile B = 6 * tile bf16),
    # bf16 raw[6*tile..8*tile) = 4 * tile B (gate [0..tile), up [tile..2*tile)).
    pipe.init_buffer(buf, tile * 16)
    x = buf.get(asc.float32)
    y = x[tile:]
    work = x[tile * 2:]
    raw = buf.get(gate.dtype)[tile * 6:]
    asc.data_copy(raw, gate, count=tile)
    asc.data_copy(raw[tile:], up, count=tile)
    _silu_values(x, y, work, raw, tile)
    asc.data_copy(result, raw, count=tile)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def panel_silu_kernel(src: asc.GlobalAddress, dst: asc.GlobalAddress, m: int, k: asc.ConstExpr[int],
                      group_tiles: asc.ConstExpr[int]):
    # Each independently writable 16-row tile is contiguous in the consumer's L0A order.
    # 16 rows/fractal, 128 ch/panel (2 x K64), 256 = 16*16 bf16/fractal, 16*64 = 1024 bf16/K64 tile,
    # 2048 = 16*128 bf16 per 16-row tile.
    job = asc.get_block_idx()
    panel = job // ((m // 16 + group_tiles - 1) // group_tiles)
    first = job % ((m // 16 + group_tiles - 1) // group_tiles) * group_tiles
    gate, up, result = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate.set_global_buffer(src + panel * 128 * m + first * 256)
    up.set_global_buffer(src + (k + panel * 128) * m + first * 256)
    result.set_global_buffer(dst + panel * m * 128 + first * 16 * 64)
    tile = 2048 * group_tiles
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16 * tile B): fp32 x/y/work (3 * 4 * tile = 12 * tile B = 6 * tile bf16),
    # bf16 raw[6*tile..8*tile) = 4 * tile B (gate [0..tile), up [tile..2*tile)).
    pipe.init_buffer(buf, tile * 16)
    x = buf.get(asc.float32)
    y = x[tile:]
    work = x[tile * 2:]
    raw = buf.get(asc.bfloat16)[tile * 6:]
    # DataCopyParams(block_count=8 stripes of 16 ch, block_len=16 blocks of 16 bf16, src_stride=m-16, dst_stride=0).
    for tile_id in asc.static_range(group_tiles):
        if first + tile_id < m // 16:
            asc.data_copy(raw[tile_id * 2048:], gate[tile_id * 256:], asc.DataCopyParams(8, 16, m - 16, 0))
            asc.data_copy(raw[tile + tile_id * 2048:], up[tile_id * 256:], asc.DataCopyParams(8, 16, m - 16, 0))
    _silu_values(x, y, work, raw, tile)
    live = m // 16 - first
    if live > group_tiles:
        live = group_tiles + job * 0
    # Each 128-channel vector tile feeds a pair of contiguous 64-channel Cube panels.
    # DataCopyParams(live tiles, 64 blocks = 1024 bf16, src_stride=64 blocks to skip sibling half, dst_stride=0).
    # m * 64 offsets to the second complete K64 panel (m rows x 64 ch).
    asc.data_copy(result, raw, asc.DataCopyParams(live, 64, 64, 0))
    asc.data_copy(result[m * 64:], raw[1024:], asc.DataCopyParams(live, 64, 64, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def decode_panel_swiglu(src: asc.GlobalAddress, dst: asc.GlobalAddress, rows: int, width: asc.ConstExpr[int],
                        valid: asc.ConstExpr[int] = 16):
    # Sixteen rows share a 128-channel tile. Its two 64-channel halves are
    # stored in the order consumed directly by L0A in the down projection.
    # 16 rows x 128 ch = 2048 bf16 tile; output row offset = (row // 16) * (16 * 64) = row * 64.
    span, tile = 128, 2048
    job = asc.get_block_idx()
    row = job // (width // span) * 16
    col = job % (width // span) * span
    gate, result = asc.GlobalTensor(), asc.GlobalTensor()
    gate.set_global_buffer(src + row * 2 * width + col)
    result.set_global_buffer(dst + col * rows + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16 * tile B): fp32 x/y/work (3 * 4 * tile = 12 * tile B = 6 * tile bf16),
    # bf16 raw[6*tile..8*tile) = 4 * tile B (gate [0..tile), up [tile..2*tile)).
    pipe.init_buffer(buf, tile * 16)
    x = buf.get(asc.float32)
    y, work = x[tile:], x[tile * 2:]
    raw = buf.get(asc.bfloat16)[tile * 6:]
    # Zero-pad inactive tail rows (valid..16) in both gate and up halves of raw.
    if valid < 16:
        asc.duplicate(raw[valid * span:].reinterpret_cast(asc.int16), 0, count=(16 - valid) * span)
        asc.duplicate(raw[tile + valid * span:].reinterpret_cast(asc.int16), 0, count=(16 - valid) * span)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    # DataCopyParams(valid rows, 8 blocks = 128 bf16, src_stride=(2*width-128)//16 blocks, dst_stride=0).
    transfer = asc.DataCopyParams(valid, span // 16, (2 * width - span) // 16, 0)
    asc.data_copy(raw, gate, transfer)
    asc.data_copy(raw[tile:], gate[width:], transfer)
    _silu_values(x, y, work, raw, tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    packed = x.reinterpret_cast(asc.float16)
    # Transpose 16 rows x 8 blocks (mask=128 fp16-bitcast lanes = 256 B/repeat, 16 repeats) to NZ [8, 16, 16]:
    # dst_stride=16 blocks (next 16-ch stripe), dst_repeat_size=1 block (next row), src_repeat_size=8 blocks.
    order = asc.CopyRepeatParams(dst_stride=16, src_stride=1, dst_repeat_size=1, src_repeat_size=span // 16)
    asc.copy(packed, raw.reinterpret_cast(asc.float16), 128, 16, order)
    # Sync V -> MTE3 on HardEvent ID 0, then write 2 K64 halves (64 blocks = 1024 bf16 each).
    # dst_stride = (rows - 16) * 4 blocks (64 bf16 / 16 = 4 blocks per row).
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(result, packed.reinterpret_cast(asc.bfloat16), asc.DataCopyParams(2, 64, 0, (rows - 16) * 4))


def fused_swiglu(x, *, packed=False, panel_output=False, streaming=None):
    width = x.shape[-1] // 2
    # Supported intermediate_size: 3072 (Qwen3-0.6B draft), 12288 (Qwen3-8B target).
    if width not in (3072, 12288) or (panel_output and width != 12288):
        raise ValueError("Unsupported Qwen3 intermediate width or panel layout")
    if x.dtype != torch.bfloat16 or x.device.type != "npu" or x.shape[-1] != 2 * width:
        raise ValueError("Expected packed BF16 Qwen3-8B gate/up activations on NPU")
    rows = x.contiguous().view(-1, 2 * width)
    # Pad 8-row decode bucket to 16 rows (one Cube fractal height) for panel output.
    if panel_output and not packed and len(rows) == 8:
        output = x.new_empty((16, width))
    else:
        output = x.new_empty((*x.shape[:-1], width))
    # With 32 or more rows there are enough blocks for full-row vector tiles.
    tile = min(width, 6144) if rows.shape[0] < 32 else width
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if streaming is None:
        streaming = p6.SWIGLU
    # Streaming tile: 8192 (128x64) or 4096 (64x64) for K64 panels, 6144 (12288/2) row-major; 40 AIV cores (910B4).
    if (streaming and width == 12288 and 64 <= len(rows) <= 8192 and len(rows) % 64 == 0 and packed == panel_output):
        tile = (8192 if len(rows) % 128 == 0 else 4096) if packed else 6144
        stream_swiglu[40, stream](rows, output, len(rows), tile, packed)
        return output
    if panel_output:
        # Small decode/verify row buckets (8, 16, 32); pad <16 to one 16-row fractal.
        if not packed and len(rows) in (8, 16, 32):
            storage_rows = max(16, len(rows))
            decode_panel_swiglu[storage_rows // 16 * (width // 128), stream](rows, output, storage_rows, width,
                                                                             min(16, len(rows)))
            return output
        if not packed or len(rows) % 16 or len(rows) > 8192:
            raise ValueError("64-channel SwiGLU panels require aligned packed rows up to 8192")
        if len(rows):
            # Group 4 x 16 = 64 rows per block for panel_silu_kernel.
            group_tiles = 4
            jobs = width // 128 * ((len(rows) // 16 + group_tiles - 1) // group_tiles)
            panel_silu_kernel[jobs, stream](rows, output, len(rows), width, group_tiles)
        return output
    if packed:
        # Physical NZ order stores the complete gate matrix before the up matrix.
        # Applying the elementwise function in storage order preserves NZ.
        elements = rows.shape[0] * width
        blocks = elements // tile
        # Chunk launches to Ascend's 16-bit max grid blockDim (65535).
        for start in range(0, blocks, 65535):
            swiglu_kernel[min(65535, blocks - start), stream](rows, output, width, tile, True, elements, start)
        return output
    # Chunk launches to Ascend's 16-bit max grid blockDim (65535).
    rows_per_launch = 65535 // (width // tile)
    for src, dst in zip(rows.split(rows_per_launch), output.view(-1, width).split(rows_per_launch)):
        if src.shape[0]:
            swiglu_kernel[src.shape[0] * (width // tile), stream](src, dst, width, tile)
    return output
