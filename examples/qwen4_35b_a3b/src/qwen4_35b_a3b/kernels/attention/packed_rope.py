# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gather interleaved Qwen4 temporal, height and width rotary angles."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _angles(pos: asc.GlobalAddress, table: asc.GlobalAddress, co: asc.GlobalAddress, si: asc.GlobalAddress, first: int,
            axis_pitch: int, token_pitch: int, multi: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    p, freq, cos, sin = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    p.set_global_buffer(pos + row * token_pitch)
    freq.set_global_buffer(table)
    cos.set_global_buffer(co + row * 64)
    sin.set_global_buffer(si + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (640 B = 320 bf16): [0..192) up to 3 MRoPE axes x 64 freq (cos32+sin32), [192..256) cos, [256..320) sin.
    pipe.init_buffer(buf, 640)
    data = buf.get(asc.bfloat16)
    for axis in asc.static_range(3 if multi else 1):
        idx = p.get_value(axis * axis_pitch).cast(asc.int32)
        asc.data_copy(data[axis * 64:], freq[idx * 64:], count=64)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    for lane in asc.range(32):
        selected_axis = lane % 3 if multi else 0
        c = data.get_value(selected_axis * 64 + lane)
        s = data.get_value(selected_axis * 64 + 32 + lane)
        for half in asc.static_range(2):
            data.set_value(192 + half * 32 + lane, c)
            data.set_value(256 + half * 32 + lane, s)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(cos, data[192:], count=64)
    asc.data_copy(sin, data[256:], count=64)


def packed_angles(table, positions):
    axes, rows = positions.shape
    if axes not in (1, 3) or table.dtype != torch.bfloat16 or table.shape[1:] != (64, ) or not table.is_contiguous():
        raise ValueError("Expected Qwen4 BF16 rotary cache and one or three position axes")
    cos = table.new_empty((1, rows, 64))
    sin = torch.empty_like(cos)
    for first in range(0, rows, 65535):
        launch(_angles, min(rows - first, 65535), (positions, table, cos, sin),
               (axes == 3 and positions.stride(0) != 0, ), dimensions=(first, positions.stride(0), positions.stride(1)))
    return cos, sin


def checkpoint_table(rope, length):
    # Transformers constructs the inverse frequencies on CPU and evaluates the
    # trigonometric functions in FP32 on the NPU before each BF16 rounding.
    inv = 1.0 / (rope.base**(torch.arange(0, 64, 2, device="cpu", dtype=torch.float32) / 64))
    device = rope.cos_sin_cache.device
    inv = inv.to(device)
    table = torch.empty((length, 64), device=device, dtype=torch.bfloat16)
    for start in range(0, length, 8192):
        end = min(start + 8192, length)
        phase = torch.arange(start, end, device=device, dtype=torch.float32)[:, None] * inv
        table[start:end, :32].copy_(phase.cos())
        table[start:end, 32:].copy_(phase.sin())
    return table
