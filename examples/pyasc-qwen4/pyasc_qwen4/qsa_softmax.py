# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tiled row softmax for Qwen4 eager-compatible BF16 attention probabilities."""
import ctypes

import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def softmax_streamed(src: asc.GlobalAddress, dest: asc.GlobalAddress, stride: int, start: int,
                     tile: asc.ConstExpr[int]):
    row = asc.get_block_idx() + start
    source, out = asc.GlobalTensor(), asc.GlobalTensor()
    source.set_global_buffer(src + row * stride)
    out.set_global_buffer(dest + row * stride)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, tile * 16 + 64)
    x = buf.get(asc.float32)
    scratch = x[tile:]
    result = x[tile * 2:]
    raw = buf.get(asc.bfloat16)[tile * 6:]
    high = source.get_value(0)
    for i in asc.range(0, stride, tile):
        asc.data_copy(x, source[i:], count=tile)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.reduce_max(result, x, shared_tmp_buffer=scratch, count=tile, cal_index=False)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        value = result.get_value(0)
        if value > high:
            high = value
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    total = high * 0.0
    for i in asc.range(0, stride, tile):
        asc.data_copy(x, source[i:], count=tile)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.adds(x, x, 0.0 - high, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(x, x, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(result, x, shared_tmp_buffer=scratch, count=tile)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        total += result.get_value(0)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    for i in asc.range(0, stride, tile):
        asc.data_copy(x, source[i:], count=tile)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.adds(x, x, 0.0 - high, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(x, x, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(x, x, 1.0 / total, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=tile)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(out[i:], raw, count=tile)
        # The next tile reloads x through MTE2 and overwrites raw through V.
        # Finish both the vector read and the preceding GM write first.
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def softmax_rows(src: asc.GlobalAddress, dest: asc.GlobalAddress, start: int, width: asc.ConstExpr[int],
                 fp32: asc.ConstExpr[bool]):
    row = start + asc.get_block_idx()
    source, out = asc.GlobalTensor(), asc.GlobalTensor()
    source.set_global_buffer(src + row * width)
    out.set_global_buffer(dest + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8 * width + 1024)
    x = buf.get(asc.float32)
    work, partial, result = x[width:], x[2 * width:], x[2 * width + 128:]
    asc.data_copy(x, source, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.reduce_max(result, x, shared_tmp_buffer=work, count=width, cal_index=False)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.adds(x, x, 0.0 - result.get_value(0), count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(x, x, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Fold paired 64-lane registers before the two levels of horizontal sums.
    # The eager Ascend FP32 softmax divides each exponential by that sum.
    if width > 64:
        asc.add(work, x, x[width // 2:], count=width // 2)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(partial, work, mask=64, repeat_time=width // 128, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.whole_reduce_sum(result, partial, mask=width // 128, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=8)
    else:
        asc.whole_reduce_sum(result, x, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(work, result.get_value(0), count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(x, x, work, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if not fp32:
        raw = buf.get(asc.bfloat16)[2 * width:]
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if fp32:
        asc.data_copy(out, x, count=width)
    else:
        asc.data_copy(out, buf.get(asc.bfloat16)[2 * width:], count=width)


def probabilities(logits, *, fp32=False):
    nk = logits.shape[-1]
    tile = 256
    width = max(64, 1 << (nk - 1).bit_length()) if nk <= 8192 else nk + (-nk % tile)
    x = F.pad(logits.float(), (0, width - nk), value=-torch.inf).contiguous()
    if fp32 and nk > 8192:
        raise ValueError("FP32 softmax is supported for rows up to 8192")
    out = torch.empty_like(x, dtype=torch.float32 if fp32 else torch.bfloat16)
    rows = logits.numel() // nk
    stream = ctypes.c_void_p(torch.npu.current_stream(logits.device).npu_stream)
    for start in range(0, rows, 65535):
        count = min(rows - start, 65535)
        if nk <= 8192:
            softmax_rows[count, stream](x, out, start, width, fp32)
        else:
            softmax_streamed[count, stream](x, out, width, start, tile)
    return out[..., :nk].contiguous()
