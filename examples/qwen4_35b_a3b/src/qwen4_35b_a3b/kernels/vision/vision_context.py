# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Accumulate visual attention probabilities times V and store the merged BF16 heads."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_values(src: asc.GlobalAddress, offsets: asc.GlobalAddress, dest: asc.GlobalAddress, length: int, pitch: int,
                 tiles: int):
    x, lut, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src)
    lut.set_global_buffer(offsets)
    out.set_global_buffer(dest)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (163840 B): index[0..20480) u32 (81920 B = 16 heads x 80 ch x 16 keys gather offsets),
    # raw at i16[40960..] (18448 i16 = 16*1152 live V + 16 zero sentinel), packed (20480 i16).
    pipe.init_buffer(buf, 163840)
    index = buf.get(asc.uint32)
    raw = buf.get(asc.int16)[40960:]
    packed = raw[18448:]
    asc.data_copy(index.reinterpret_cast(asc.int32), lut, count=20480)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for job in asc.range(asc.get_block_idx(), tiles, asc.get_block_num()):
        segment = job // (pitch // 16)
        row = job % (pitch // 16) * 16
        live = (length - row).min(16)
        asc.duplicate(raw, 0, count=18448)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        # QKV row = 3 x 16 heads x 72 dim = 3456 (V starts at 2304; 2304 B copy, 4608 B Q+K stride;
        # output stores 16 heads x 2560 B (80x16 i16), skipping (pitch-16)*160 B per head).
        asc.data_copy_pad(raw, x[(segment * length + row) * 3456 + 2304:],
                          asc.DataCopyExtParams(live, 2304, 4608, 0, 0), asc.DataCopyPadExtParams(dtype=asc.int16))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.gather(packed, raw, index, 0, count=20480)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(out[(segment * 16 * pitch + row) * 80:], packed,
                          asc.DataCopyExtParams(16, 2560, 0, (pitch - 16) * 160, 0))
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)


@lru_cache(maxsize=4)
def _value_offsets(device):
    # Each head is stored as [key block, channel(80=ceil16(72)), key lane(16)] = 1280 elems/head;
    # 1152 = 16 heads * 72 live channels, sentinel index 16 * 1152 points to zero padding.
    lane = torch.arange(16 * 80 * 16, dtype=torch.int32)
    channel = lane // 16 % 80
    source = lane % 16 * 1152 + lane // 1280 * 72 + channel
    return (2 * torch.where(channel < 72, source, 16 * 1152)).to(device)


def pack_value_tiles(qkv, segments, length):
    pitch = (length + 15) // 16 * 16
    tiles = segments * pitch // 16
    values = qkv.new_empty((segments * 16, pitch // 16, 80, 16))
    launch(_pack_values, min(56, tiles), (qkv.view(torch.int16), _value_offsets(qkv.device), values.view(torch.int16)),
           (), dimensions=(length, pitch, tiles))
    return values


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _visual_context(prob: asc.GlobalAddress, values: asc.GlobalAddress, output: asc.GlobalAddress, rows: int,
                    pitch: int, key_pitch: int, length: int, start: int, first_head: int,
                    wide_pitch: asc.ConstExpr[bool], tile: asc.ConstExpr[int], step: asc.ConstExpr[int],
                    packed: asc.ConstExpr[bool]):
    # Visual head_dim=72 padded to width=80 (ceil16); output dst_stride=1152 (16 heads * 72).
    # Cube SRAM: A1 [0..4*a_size B) + B1 [4*a_size B..) double-buffered; A2/B2 mirror L1; CO1 = tile x 80 fp32.
    width = 80
    job = asc.get_block_idx()
    row_tiles = rows.ceildiv(tile)
    head, row = job // row_tiles, job % row_tiles * tile
    height = (rows - row).min(tile)
    padded_height = height.ceildiv(16) * 16
    a, b, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(prob + (head * rows + row) * pitch)
    b.set_global_buffer(values + head * key_pitch * (width if packed else 128))
    dest_head = head + first_head
    out.set_global_buffer(output + ((dest_head // 16 * length + start + row) * 16 + dest_head % 16) * 72)

    a_size, b_size = tile * step, width * step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_size)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_size, 2 * b_size)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile * width)
    chunks = key_pitch.ceildiv(step)
    for i in asc.range(chunks):
        bank = i % 2
        ao, bo = bank * a_size, bank * b_size
        k = (key_pitch - i * step).min(step)
        if i >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        if wide_pitch:
            # Nd2NzParams stores the source row stride in 16 bits. Build the same NZ
            # layout one C0 stripe at a time with the DMA stride in 32-byte blocks.
            for stripe in asc.range(k // 16):
                asc.data_copy(a1[ao + stripe * padded_height * 16:], a[i * step + stripe * 16:],
                              asc.DataCopyParams(height, 1, pitch // 16 - 1, 0))
        else:
            asc.data_copy(a1[ao:], a[i * step:], asc.Nd2NzParams(1, height, k, 0, pitch, padded_height, 1, 0))
        if packed:
            asc.data_copy(b1[bo:], b[i * step * width:], count=k * width)
        else:
            asc.data_copy(b1[bo:], b[i * step * 128:], asc.Nd2NzParams(1, k, width, 0, 128, k, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        if i >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, k * padded_height // 256, 1, 0, 0, False, 0))
        if packed:
            asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, k * width // 256, 1, 0, 0, False, 0))
        else:
            for stripe in asc.range(k // 16):
                asc.load_data(b2[bo + stripe * 16 * width:], b1[bo + stripe * 256:],
                              asc.LoadData2DParams(0, width // 16, k // 16, 0, 0, True, 0))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        asc.mmad(
            acc, a2[ao:], b2[bo:],
            asc.MmadParams(m=padded_height, n=width, k=k, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.fixpipe(
        out, acc,
        asc.FixpipeParamsV220(n_size=72, m_size=height, src_stride=padded_height, dst_stride=1152,
                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def visual_context(prob, values, output, length, start, *, first_head=0):
    heads, rows, pitch = prob.shape
    packed = values.ndim == 4
    key_pitch = values.size(1) * (16 if packed else 1)
    tile, step = (96, 160) if packed else (128, 64 if pitch >= 384 else 128)
    row_tiles = (rows + tile - 1) // tile
    per_launch = min(65535 // row_tiles, ((1 << 31) - 1) // max(rows * pitch, pitch * (80 if packed else 128)))
    for first in range(0, heads, per_launch):
        count = min(heads - first, per_launch)
        batch = slice(first, first + count)
        segment, head = divmod(first_head + first, 16)
        launch(_visual_context, count * row_tiles, (prob[batch], values[batch], output[segment * length:]),
               (pitch > 65535, tile, step, packed), dimensions=(rows, pitch, key_pitch, length, start, head))
