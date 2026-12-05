# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 prefix sums and lower-triangular decay weights for 64-token DeltaNet chunks."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prefix64(src: asc.GlobalAddress, dst: asc.GlobalAddress, start: int):
    chunk = start + asc.get_block_idx()
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + chunk * 64)
    out.set_global_buffer(dst + chunk * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 256)
    x = buf.get(asc.float32)
    asc.data_copy(x, inp, count=64)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    # Each right half receives the complete left-half prefix in this order.
    for level in asc.range(6):
        half = 1 << level
        for lane in asc.range(32):
            left = (lane // half) * (2 * half)
            i = left + half + lane % half
            x.set_value(i, x.get_value(i) + x.get_value(left + half - 1))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(out, x, count=64)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def triangular_decay(cumulative: asc.GlobalAddress, dest: asc.GlobalAddress, start: int):
    row = start + asc.get_block_idx()
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(cumulative + row // 64 * 64)
    out.set_global_buffer(dest + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 512)
    x = buf.get(asc.float32)
    delta = x[64:]
    asc.data_copy(x, inp, count=64)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.duplicate(delta, x.get_value(row % 64), count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(delta, delta, x, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Use a vector mask to avoid exponentiating unused positive differences.
    asc.exp(delta, delta, count=row % 64 + 1)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for j in asc.range(row % 64 + 1, 64):
        delta.set_value(j, 0.0)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.data_copy(out, delta, count=64)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def chunk_scales(cumulative: asc.GlobalAddress, forward: asc.GlobalAddress, backward: asc.GlobalAddress, start: int):
    row = start + asc.get_block_idx()
    src, f, b = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(cumulative + row * 64)
    f.set_global_buffer(forward + row * 64)
    b.set_global_buffer(backward + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 512)
    x = buf.get(asc.float32)
    y = x[64:]
    asc.data_copy(x, src, count=64)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.duplicate(y, x.get_value(63), count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(y, y, x, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(y, y, count=64)
    asc.exp(x, x, count=64)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(f, x, count=64)
    asc.data_copy(b, y, count=64)


def decay_factors(padded):
    if padded.dtype != torch.float32 or padded.size(-1) != 64:
        raise ValueError("Expected 64-token FP32 gate chunks")
    padded = padded.contiguous()
    cumulative = torch.empty_like(padded)
    decay = padded.new_empty((*padded.shape, 64))
    stream = ctypes.c_void_p(torch.npu.current_stream(padded.device).npu_stream)
    for kernel, source, target, count in ((prefix64, padded, cumulative, padded.numel() // 64),
                                          (triangular_decay, cumulative, decay, padded.numel())):
        for start in range(0, count, 65535):
            kernel[min(count - start, 65535), stream](source, target, start)
    forward = torch.empty_like(padded)
    backward = torch.empty_like(padded)
    chunks = padded.numel() // 64
    for start in range(0, chunks, 65535):
        chunk_scales[min(chunks - start, 65535), stream](cumulative, forward, backward, start)
    return forward, backward, decay
