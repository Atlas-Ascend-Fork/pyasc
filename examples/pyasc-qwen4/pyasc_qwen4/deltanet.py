# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 gated delta recurrence for the 30 linear-attention decoder layers."""
import ctypes

import asc
import asc.runtime.config as config
import torch
import torch.nn.functional as F
from .delta_solve import solve_triangular
from .delta_norm import l2norm128
from .projection import chunk_matmul


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def reduce_keys(terms: asc.GlobalAddress, result: asc.GlobalAddress, start: int, tiled: asc.ConstExpr[bool]):
    head = asc.get_block_idx() + start
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(terms + head * 16384)
    dst.set_global_buffer(result + head * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 65536)
    x = buf.get(asc.float32)
    asc.data_copy(x, src, count=16384)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if tiled:
        # 950PR ReduceSum for one or two requests, 32 value heads. The 28 tail
        # rows fold into the first four 25-row tiles before each tile reduces.
        asc.add(x, x, x[12800:], count=3584)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for tile in asc.range(4):
            y = x[tile * 3200:]
            asc.add(y, y, y[2048:], count=1152)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for level in asc.range(4):
                width = 1024 >> level
                asc.add(y, y, y[width:], count=width)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, x[3200:], count=128)
        asc.add(x[6400:], x[6400:], x[9600:], count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, x[6400:], count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    else:
        for level in asc.range(7):
            width = 8192 >> level
            asc.add(x, x, x[width:], count=width)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=128)


def sum_keys(terms):
    batch, heads, _, _ = terms.shape
    out = terms.new_empty((batch, 1, heads, 128))
    stream = ctypes.c_void_p(torch.npu.current_stream(terms.device).npu_stream)
    for start in range(0, batch * heads, 65535):
        reduce_keys[min(batch * heads - start, 65535), stream](terms, out, start, heads == 32 and batch in (1, 2))
    return out


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def delta_state(state: asc.GlobalAddress, decay: asc.GlobalAddress, key: asc.GlobalAddress, delta: asc.GlobalAddress,
                query: asc.GlobalAddress, updated: asc.GlobalAddress, terms: asc.GlobalAddress, start: int,
                correct: asc.ConstExpr[bool]):
    row = asc.get_block_idx() + start
    head = row // 128
    src, g, k, d, q, dst, prod = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                  asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    src.set_global_buffer(state + row * 128)
    g.set_global_buffer(decay)
    k.set_global_buffer(key + head // 2 * 128)
    q.set_global_buffer(query + head // 2 * 128)
    d.set_global_buffer(delta + head * 128)
    dst.set_global_buffer(updated + row * 128)
    prod.set_global_buffer(terms + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    x = buf.get(asc.float32)
    tmp = x[128:]
    asc.data_copy(x, src, count=128)
    if correct:
        asc.data_copy(tmp, d, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if correct:
        asc.muls(tmp, tmp, k.get_value(row % 128), count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, tmp, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(tmp, x, q.get_value(row % 128), count=128)
    else:
        asc.muls(x, x, g.get_value(head), count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(tmp, x, k.get_value(row % 128), count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=128)
    asc.data_copy(prod, tmp, count=128)


def recurrence(q, k, v, g, beta, state):
    batch, length, heads, width = v.shape
    if length != 1 or width != 128 or k.size(2) * 2 != heads:
        raise ValueError("Expected a single Qwen4 grouped-value decode step")
    key = l2norm128(k)
    query = (l2norm128(q) / (128**0.5)).contiguous()
    decay = g.float().exp().contiguous()
    value = v.float().contiguous()
    if state is None:
        state = value.new_zeros((batch, heads, 128, 128))
    source = state.float().contiguous()
    terms = torch.empty_like(source)
    jobs = batch * heads * 128
    producer = torch.npu.current_stream(q.device)
    for correct in (False, True):
        updated = torch.empty_like(source)
        # The second pass consumes the correction enqueued by Torch after the first.
        stream = ctypes.c_void_p(producer.npu_stream)
        for start in range(0, jobs, 65535):
            delta_state[min(jobs - start, 65535), stream](source, decay, key, value, query, updated, terms, start,
                                                          correct)
        reduced = sum_keys(terms)
        if not correct:
            value = ((value - reduced) * beta.float().unsqueeze(-1)).contiguous()
        source = updated
    return reduced.to(q.dtype), updated


def chunk_prefill(q, k, v, g, beta, state):
    """Use Qwen4's 64-token triangular formulation and its FP32 operation order."""
    batch, length, heads, dim = v.shape
    pad = -length % 64
    q = q.repeat_interleave(heads // q.size(2), dim=2)
    k = k.repeat_interleave(heads // k.size(2), dim=2)
    q = l2norm128(q.transpose(1, 2)) * (dim**-0.5)
    k = l2norm128(k.transpose(1, 2))
    v, beta, g = (x.transpose(1, 2).float().contiguous() for x in (v, beta, g))
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta = F.pad(beta, (0, pad)).unsqueeze(-1)
    cumulative = F.pad(g, (0, pad)).reshape(batch, heads, -1, 64).cumsum(-1)
    q, k, kb, vb = (x.reshape(batch, heads, -1, 64, dim) for x in (q, k, k * beta, v * beta))
    upper = torch.ones((64, 64), dtype=torch.bool, device=q.device).triu(1)
    decay = (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)).masked_fill(upper, -torch.inf).exp()
    system = chunk_matmul(kb, k.transpose(-2, -1)) * decay
    intra = chunk_matmul(q, k.transpose(-2, -1)) * decay
    scales = cumulative.exp().unsqueeze(-1)
    values = solve_triangular(system, vb)
    keys = solve_triangular(system, kb * scales)
    if state is None:
        state = v.new_zeros((batch, heads, dim, dim))
    q = q * scales
    k = k * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
    step = cumulative[..., -1].exp()[..., None, None]
    outputs = []
    for i in range(q.size(2)):
        delta = values[:, :, i] - chunk_matmul(keys[:, :, i], state)
        read = chunk_matmul(q[:, :, i], state)
        outputs.append(read + chunk_matmul(intra[:, :, i], delta))
        state = state * step[:, :, i] + chunk_matmul(k[:, :, i].transpose(-2, -1), delta)
    output = torch.cat(outputs, dim=2)[:, :, :length].transpose(1, 2)
    return output.contiguous().bfloat16(), state
