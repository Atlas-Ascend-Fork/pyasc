# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 forward substitution for 64-token DeltaNet prefill blocks."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def solve_unit64(system: asc.GlobalAddress, rhs: asc.GlobalAddress, result: asc.GlobalAddress, first: int):
    job = first + asc.get_block_idx()
    a, b, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(system + job * 4096)
    b.set_global_buffer(rhs + job * 8192)
    y.set_global_buffer(result + job * 8192)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 33280)
    x = buf.get(asc.float32)
    dot = x[8192:]
    asc.data_copy(x, b, count=8192)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # The 950PR reference solves this RHS in two blocks (40 + 24).
    # Within each block it subtracts each completed dot once, then performs
    # fused forward substitution in 12-row panels. Reassociating the two
    # updates can change BF16 outputs after multiple decoder layers.
    for i in asc.range(1, 64):
        block = (i // 40) * 40
        panel = block + ((i - block) // 12) * 12
        if block > 0:
            asc.duplicate(dot, 0.0, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for j in asc.range(40):
                asc.axpy(dot, x[j * 128:], a.get_value(i * 64 + j), count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(x[i * 128:], x[i * 128:], dot, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if panel > block:
            asc.duplicate(dot, 0.0, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for j in asc.range(block, panel):
                asc.axpy(dot, x[j * 128:], a.get_value(i * 64 + j), count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(x[i * 128:], x[i * 128:], dot, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        for j in asc.range(panel, i):
            asc.axpy(x[i * 128:], x[j * 128:], 0.0 - a.get_value(i * 64 + j), count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(y, x, count=8192)


def solve_triangular(system, rhs):
    if (system.shape[-2:] != (64, 64) or rhs.shape != (*system.shape[:-1], 128) or system.dtype != torch.float32
            or rhs.dtype != torch.float32 or rhs.device != system.device or rhs.device.type != "npu"):
        raise ValueError("Expected matching FP32 NPU blocks [..., 64, 64] and [..., 64, 128]")
    system, rhs = system.contiguous(), rhs.contiguous()
    output = torch.empty_like(rhs)
    jobs = system.numel() // 4096
    stream = ctypes.c_void_p(torch.npu.current_stream(rhs.device).npu_stream)
    for first in range(0, jobs, 65535):
        solve_unit64[min(jobs - first, 65535), stream](system, rhs, output, first)
    return output
