# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Elementwise BF16 arithmetic with a separate rounding at each eager operation."""
import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F
from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def binary_tiles(lhs: asc.GlobalAddress, rhs: asc.GlobalAddress, dest: asc.GlobalAddress, multiply: asc.ConstExpr[bool],
                 tile: asc.ConstExpr[int], start: int):
    pos = (asc.get_block_idx() + start) * tile
    a, b, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(lhs + pos)
    b.set_global_buffer(rhs + pos)
    dst.set_global_buffer(dest + pos)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 12)
    x = buf.get(asc.float32)
    y = x[tile:]
    raw = buf.get(asc.bfloat16)[4 * tile:]
    asc.data_copy(raw, a, count=tile)
    asc.data_copy(raw[tile:], b, count=tile)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=tile)
    asc.cast(y, raw[tile:], asc.RoundMode.CAST_NONE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if multiply:
        asc.mul(x, x, y, count=tile)
    else:
        asc.add(x, x, y, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=tile)


def binary(a, b, *, multiply=False):
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.device != b.device:
        raise ValueError("Expected two BF16 tensors on one device")
    a, b = torch.broadcast_tensors(a, b)
    shape = a.shape
    a, b = a.contiguous().view(-1), b.contiguous().view(-1)
    tile = 16 if len(a) < 256 else 256
    extra = -len(a) % tile
    if extra:
        a, b = F.pad(a, (0, extra)), F.pad(b, (0, extra))
    out = torch.empty_like(a)
    launch_rows(binary_tiles, len(out) // tile, a, b, out, multiply, tile)
    return out[:out.numel() - extra].view(shape)
