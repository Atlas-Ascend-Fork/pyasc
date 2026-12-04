# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""128-channel Q/K normalization and gated output RMSNorm for DeltaNet."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def square_sum128(hidden: asc.GlobalAddress, variance: asc.GlobalAddress, factor: float, eps: float, first: int,
                  bf16: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(hidden + row * 128)
    dst.set_global_buffer(variance + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1536)
    x = buf.get(asc.float32)
    scratch, result = x[128:], x[256:]
    raw = buf.get(asc.bfloat16)[640:]
    if bf16:
        asc.data_copy(raw, src, count=128)
    else:
        asc.data_copy(x, src, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if bf16:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, x, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.reduce_sum(result, x, shared_tmp_buffer=scratch, count=128)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    asc.duplicate(result, result.get_value(0) * factor + eps, count=8)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, result, count=8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def gated_rms128(hidden: asc.GlobalAddress, gate: asc.GlobalAddress, scale: asc.GlobalAddress,
                 inverse: asc.GlobalAddress, output: asc.GlobalAddress, first: int, sigmoid: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    inp, gating, weight, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(hidden + row * 128)
    gating.set_global_buffer(gate + row * 128)
    weight.set_global_buffer(scale)
    inv = asc.GlobalTensor()
    inv.set_global_buffer(inverse)
    out.set_global_buffer(output + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 4096)
    x = buf.get(asc.float32)
    g, w, tmp = x[128:], x[256:], x[384:]
    raw = buf.get(asc.bfloat16)[1536:]
    asc.data_copy(raw, inp, count=128)
    asc.data_copy(raw[128:], gating, count=128)
    asc.data_copy(raw[256:], weight, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(g, raw[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(w, raw[256:], asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, inv.get_value(row), count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Transformers rounds the normalized value, then rounds the scaled value
    # again before applying its FP32 output gate.
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, w, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=128)
    asc.muls(tmp, g, -1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=128)
    asc.exp(tmp, tmp, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(tmp, tmp, 1.0, count=128)
    if sigmoid:
        asc.duplicate(g, 1.0, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(g, g, tmp, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(x, x, g, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, count=128)


def inverse_norm(hidden, factor, eps, stream):
    rows = hidden.numel() // 128
    squares = torch.empty((rows, 8), dtype=torch.float32, device=hidden.device)
    for first in range(0, rows, 65535):
        square_sum128[min(rows - first, 65535), stream](hidden, squares, factor, eps, first,
                                                        hidden.dtype == torch.bfloat16)
    # Vector Rsqrt rounds differently from aclnnRsqrt on 950PR.
    return squares[:, 0].contiguous().rsqrt()


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def normalize_head128(hidden: asc.GlobalAddress, inverse: asc.GlobalAddress, output: asc.GlobalAddress, first: int,
                      bf16: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    src, inv, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(hidden + row * 128)
    inv.set_global_buffer(inverse)
    dst.set_global_buffer(output + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 768)
    x = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[256:]
    if bf16:
        asc.data_copy(raw, src, count=128)
    else:
        asc.data_copy(x, src, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if bf16:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(x, x, inv.get_value(row), count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=128)


def l2norm128(hidden):
    if hidden.shape[-1] != 128 or hidden.device.type != "npu" or hidden.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected FP32 or BF16 DeltaNet Q/K heads of width 128 on NPU")
    hidden = hidden.contiguous()
    producer = torch.npu.current_stream(hidden.device)
    inverse = inverse_norm(hidden, 1.0, 1e-6, ctypes.c_void_p(producer.npu_stream))
    output = torch.empty_like(hidden, dtype=torch.float32)
    rows = hidden.numel() // 128
    # Reading npu_stream submits the queued Torch rsqrt before the raw PyAsc launch.
    stream = ctypes.c_void_p(producer.npu_stream)
    for first in range(0, rows, 65535):
        normalize_head128[min(rows - first, 65535), stream](hidden, inverse, output, first,
                                                            hidden.dtype == torch.bfloat16)
    return output


def gated_norm128(hidden, gate, weight, eps, activation):
    if (hidden.shape != gate.shape or hidden.shape[-1] != 128 or weight.shape != (128, )
            or activation not in ("sigmoid", "silu") or hidden.device.type != "npu"
            or any(t.dtype != torch.bfloat16 or t.device != hidden.device for t in (hidden, gate, weight))):
        raise ValueError("Expected BF16 DeltaNet inputs, sigmoid or SiLU gates, and 128 scales on one NPU")
    hidden, gate, weight = hidden.contiguous(), gate.contiguous(), weight.contiguous()
    output = torch.empty_like(hidden)
    rows = hidden.numel() // 128
    producer = torch.npu.current_stream(hidden.device)
    inverse = inverse_norm(hidden, 1.0 / 128, eps, ctypes.c_void_p(producer.npu_stream))
    stream = ctypes.c_void_p(producer.npu_stream)
    for first in range(0, rows, 65535):
        gated_rms128[min(rows - first, 65535), stream](hidden, gate, weight, inverse, output, first,
                                                       activation == "sigmoid")
    return output


def gated_norm(self, hidden, gate):
    return gated_norm128(hidden, gate, self.weight, self.variance_epsilon, self.activation)
