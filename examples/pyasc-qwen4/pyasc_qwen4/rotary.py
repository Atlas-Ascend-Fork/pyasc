# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Partial BF16 rotary embedding shared by paged and standalone QSA."""

import ctypes

import asc
import asc.runtime.config as config
import torch


def stream(x):
    return ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rotate(source: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress, dest: asc.GlobalAddress,
            heads: int, start: int, width: asc.ConstExpr[int]):
    row = asc.get_block_idx() + start
    src, cos, sin, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + row * width)
    dst.set_global_buffer(dest + row * width)
    cos.set_global_buffer(cosine + row // heads * 64)
    sin.set_global_buffer(sine + row // heads * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 4096)
    x = buf.get(asc.float32)
    c, s, cross = x[64:], x[128:], x[192:]
    raw = buf.get(asc.bfloat16)[512:]
    asc.data_copy(raw, src, count=width)
    asc.data_copy(raw[256:], cos, count=64)
    asc.data_copy(raw[320:], sin, count=64)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=64)
    asc.cast(c, raw[256:], asc.RoundMode.CAST_NONE, count=64)
    asc.cast(s, raw[320:], asc.RoundMode.CAST_NONE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(cross, x[32:], s, count=32)
    asc.mul(cross[32:], x, s[32:], count=32)
    asc.mul(c, x, c, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The official implementation rounds each product before the BF16 sum.
    asc.cast(raw[256:], c, asc.RoundMode.CAST_RINT, count=64)
    asc.cast(raw[320:], cross, asc.RoundMode.CAST_RINT, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(c, raw[256:], asc.RoundMode.CAST_NONE, count=64)
    asc.cast(cross, raw[320:], asc.RoundMode.CAST_NONE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(x, c, cross, count=32)
    asc.add(x[32:], c[32:], cross[32:], count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=64)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=width)


def rotate(x, cos, sin):
    batch, length, heads, width = x.shape
    if width not in (
            128,
            256) or cos.size(-1) != 64 or x.dtype != torch.bfloat16 or cos.dtype != x.dtype or sin.dtype != x.dtype:
        raise ValueError("Expected Qwen4 BF16 heads of width 128 or 256 and 64 rotary channels")
    x = x.contiguous()
    cos = cos.expand(batch, length, 64).contiguous()
    sin = sin.expand_as(cos).contiguous()
    out = torch.empty_like(x)
    rows = batch * length * heads
    for start in range(0, rows, 65535):
        _rotate[min(rows - start, 65535), stream(x)](x, cos, sin, out, heads, start, width)
    return out.transpose(1, 2)
