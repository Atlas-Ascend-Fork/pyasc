# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply Qwen4 BF16 partial RoPE to all query and key heads in one launch.

The `_rows` kernels give each block several tokens (18 heads each for `rotate_qk`, `heads` for
`index_heads`): the whole token is copied with a few pipelined copies, the old per-head arithmetic
runs unchanged per item (`_rotate_head_math`), and the outputs leave in one or two strided copies.
The `_one` kernels are the original block-per-item versions, kept for decode-size inputs.
"""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

# Up to this many tokens the block-per-item kernels are as fast (decode is latency-bound).
_ROW_KERNEL_MAX_TOKENS = 8


# BF16 product rounding follows qsa._rotate from the Qwen4 ab5e369 branch.
@asc.jit
def _rotate_head(source, cosine, sine, scale, output, normalize: asc.ConstExpr[bool], eps: asc.ConstExpr[float],
                 width: asc.ConstExpr[int], pool_stride: asc.ConstExpr[int], fp32_output: asc.ConstExpr[bool]):
    src, cos, sin, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source)
    dst.set_global_buffer(output)
    cos.set_global_buffer(cosine)
    sin.set_global_buffer(sine)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (4096 B base / 8192 B +norm / 12288 B +4-tok pool): fp32 RoPE x/c/s/cross (4x64) + raw bf16[512..],
    # optional norm scratch fp32[512..] (val/sq/learned/total/tmp) and pool16/pool32 at bf16[4096..]/fp32[2304..].
    pipe.init_buffer(buf, 12288 if pool_stride else (8192 if normalize else 4096))
    x = buf.get(asc.float32)
    c, s, cross = x[64:], x[128:], x[192:]
    raw = buf.get(asc.bfloat16)[512:]
    if normalize:
        weights = asc.GlobalTensor()
        weights.set_global_buffer(scale)
        value = buf.get(asc.float32)[512:]
        squares, learned, total, tmp = value[256:], value[512:], value[768:], value[832:]
        asc.data_copy(learned, weights, count=width)
    if pool_stride:
        pool16 = buf.get(asc.bfloat16)[4096:]
        pool32 = buf.get(asc.float32)[2304:]
        asc.data_copy(pool16, src, asc.DataCopyParams(4, 8, (pool_stride - 128) // 16, 0))
    else:
        asc.data_copy(raw, src, count=width)
    asc.data_copy(raw[256:], cos, count=64)
    asc.data_copy(raw[320:], sin, count=64)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if pool_stride:
        asc.cast(pool32, pool16, asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(pool32, pool32, pool32[256:], count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(pool32, pool32, pool32[128:], count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(pool32, pool32, 0.25, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, pool32, asc.RoundMode.CAST_RINT, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if normalize:
        asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(squares, value, value, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # Match the device ReduceMean tree before rounding the normalized head to BF16.
        if width == 256:
            asc.add(squares, squares, squares[128:], count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(squares, squares, squares[64:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(total, squares, tmp, count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(total, total, 1.0 / width, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(total, total, eps, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sqrt(total, total, count=1)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.muls(value, value, 1.0 / total.get_value(0), count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(value, value, learned, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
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
    if fp32_output:
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if fp32_output:
        asc.data_copy(dst, x, count=width)
    else:
        asc.data_copy(dst, raw, count=width)


@asc.jit
def _rotate_head_math(raw, cosb, sinb, pool16, learned, dest, t1, t2, x, normalize: asc.ConstExpr[bool],
                      eps: asc.ConstExpr[float], width: asc.ConstExpr[int], pool_stride: asc.ConstExpr[int],
                      fp32_output: asc.ConstExpr[bool], dest_out: asc.ConstExpr[bool]):
    """`_rotate_head` with its input and output copies hoisted into the caller: identical arithmetic in
    identical order. `raw[0:width]` holds the head, `cosb`/`sinb` the 64 angles, `pool16` the gathered
    four tokens when `pool_stride`, `learned` the layer-norm scale, `t1`/`t2` the product-rounding
    scratch of the old `raw` and `x` the FP32 scratch of the old `buf` (12288 B for `pool_stride`, else
    8192 B). The rounded result lands in `raw[0:width]` (and `dest` as FP32 when `fp32_output`), or in
    `dest[0:width]` directly when `dest_out`."""
    c, s, cross = x[64:], x[128:], x[192:]
    if pool_stride:
        pool32 = x[2304:]
        asc.cast(pool32, pool16, asc.RoundMode.CAST_NONE, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(pool32, pool32, pool32[256:], count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(pool32, pool32, pool32[128:], count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(pool32, pool32, 0.25, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, pool32, asc.RoundMode.CAST_RINT, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if normalize:
        value = x[512:]
        squares, total, tmp = value[256:], value[768:], value[832:]
        asc.cast(value, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(squares, value, value, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        # Match the device ReduceMean tree before rounding the normalized head to BF16.
        if width == 256:
            asc.add(squares, squares, squares[128:], count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(squares, squares, squares[64:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(total, squares, tmp, count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(total, total, 1.0 / width, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(total, total, eps, count=1)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sqrt(total, total, count=1)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.muls(value, value, 1.0 / total.get_value(0), count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(value, value, learned, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if dest_out:
            asc.cast(dest, value, asc.RoundMode.CAST_RINT, count=width)
        else:
            asc.cast(raw, value, asc.RoundMode.CAST_RINT, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if dest_out:
        asc.cast(x, dest, asc.RoundMode.CAST_NONE, count=64)
    else:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=64)
    asc.cast(c, cosb, asc.RoundMode.CAST_NONE, count=64)
    asc.cast(s, sinb, asc.RoundMode.CAST_NONE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(cross, x[32:], s, count=32)
    asc.mul(cross[32:], x, s[32:], count=32)
    asc.mul(c, x, c, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The official implementation rounds each product before the BF16 sum.
    asc.cast(t1, c, asc.RoundMode.CAST_RINT, count=64)
    asc.cast(t2, cross, asc.RoundMode.CAST_RINT, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(c, t1, asc.RoundMode.CAST_NONE, count=64)
    asc.cast(cross, t2, asc.RoundMode.CAST_NONE, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(x, c, cross, count=32)
    asc.add(x[32:], c[32:], cross[32:], count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if dest_out:
        asc.cast(dest, x, asc.RoundMode.CAST_RINT, count=64)
    else:
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=64)
        if fp32_output:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(dest, raw, asc.RoundMode.CAST_NONE, count=width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rotate_qk_one(q: asc.GlobalAddress, k: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress,
                   qw: asc.GlobalAddress, kw: asc.GlobalAddress, qo: asc.GlobalAddress, ko: asc.GlobalAddress,
                   length: int, first: int, q_row: int, k_row: int, q_stride: asc.ConstExpr[int],
                   normalize: asc.ConstExpr[bool], eps: asc.ConstExpr[float]):
    job = first + asc.get_block_idx()
    token = job // 18
    head = job % 18
    batch, pos = token // length, token % length
    if head < 16:
        out = ((batch * 16 + head) * length + pos) * 256
        _rotate_head(q + token * q_row + head * q_stride, cosine + token * 64, sine + token * 64, qw, qo + out,
                     normalize, eps, 256, 0, False)
    else:
        out = ((batch * 2 + head - 16) * length + pos) * 256
        _rotate_head(k + token * k_row + (head - 16) * 256, cosine + token * 64, sine + token * 64, kw, ko + out,
                     normalize, eps, 256, 0, False)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rotate_qk_rows(q: asc.GlobalAddress, k: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress,
                    qw: asc.GlobalAddress, kw: asc.GlobalAddress, qo: asc.GlobalAddress, ko: asc.GlobalAddress,
                    length: int, first: int, q_row: int, k_row: int, per_block: int, tokens: int, q_delta: int,
                    q_stride: asc.ConstExpr[int], normalize: asc.ConstExpr[bool], eps: asc.ConstExpr[float]):
    """Each block normalizes and rotates `per_block` whole tokens (16 query + 2 key heads each). The
    16 query heads and 2 key heads of one token are copied in two gathers, the per-head arithmetic runs
    as in `_rotate_qk_one`, and the results leave in two strided copies into `[batch, heads, length, 256]`."""
    base = first + asc.get_block_idx() * per_block
    count = per_block
    if base + per_block > tokens:
        count = tokens - base
    qg, kg, cg, sg, qog, kog, qwg, kwg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                          asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                          asc.GlobalTensor(), asc.GlobalTensor())
    qg.set_global_buffer(q)
    kg.set_global_buffer(k)
    cg.set_global_buffer(cosine)
    sg.set_global_buffer(sine)
    qog.set_global_buffer(qo)
    kog.set_global_buffer(ko)
    qwg.set_global_buffer(qw)
    kwg.set_global_buffer(kw)
    pipe = asc.TPipe()
    scratch = asc.TBuf(asc.TPosition.VECCALC)
    # UB scratch (8192 B +norm with Q/K scales lw/lk at fp32[1408/1664], else 1024 B).
    pipe.init_buffer(scratch, 8192 if normalize else 1024)
    x = scratch.get(asc.float32)
    lw, lk = x[1408:], x[1664:]
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    # 4-deep queues: inbox = cos+sin+tmp (256 bf16 = 512 B), outbox = 18 heads x 256 bf16 (9216 B).
    pipe.init_buffer(que=inbox, num=4, len=512)
    pipe.init_buffer(que=outbox, num=4, len=9216)
    if normalize:
        asc.data_copy(lw, qwg, count=256)
        asc.data_copy(lk, kwg, count=256)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for i in asc.range(count):
        token = base + i
        batch, pos = token // length, token % length
        out = outbox.alloc_tensor(asc.bfloat16)
        if q_stride == 256:
            asc.data_copy(out[0:], qg[token * q_row:], count=4096)
        else:
            asc.data_copy(out[0:], qg[token * q_row:], asc.DataCopyParams(16, 16, q_delta.cast(asc.uint16), 0))
        asc.data_copy(out[4096:], kg[token * k_row:], count=512)
        angles = inbox.alloc_tensor(asc.bfloat16)
        asc.data_copy(angles[0:], cg[token * 64:], count=64)
        asc.data_copy(angles[64:], sg[token * 64:], count=64)
        inbox.enque(angles)
        pair = inbox.deque(asc.bfloat16)
        for head in asc.range(16):
            _rotate_head_math(out[head * 256:], pair[0:], pair[64:], out, lw, out, pair[128:], pair[192:], x, normalize,
                              eps, 256, 0, False, False)
        for head in asc.range(2):
            _rotate_head_math(out[4096 + head * 256:], pair[0:], pair[64:], out, lk, out, pair[128:], pair[192:], x,
                              normalize, eps, 256, 0, False, False)
        outbox.enque(out)
        result = outbox.deque(asc.bfloat16)
        pitch = ((length - 1) * 16).cast(asc.uint16)
        asc.data_copy(qog[(batch * 16 * length + pos) * 256:], result[0:], asc.DataCopyParams(16, 16, 0, pitch))
        asc.data_copy(kog[(batch * 2 * length + pos) * 256:], result[4096:], asc.DataCopyParams(2, 16, 0, pitch))
        outbox.free_tensor(result)
        inbox.free_tensor(pair)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _index_heads_one(x: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress, scale: asc.GlobalAddress,
                     output: asc.GlobalAddress, length: int, first: int, x_batch: int, x_row: int, angle_batch: int,
                     angle_row: int, out_batch: int, spec: asc.ConstExpr[tuple]):
    heads, head_stride, pool_stride, eps, fp32_output = spec
    job = first + asc.get_block_idx()
    token, head = job // heads, job % heads
    batch, pos = token // length, token % length
    src = x + batch * x_batch + pos * x_row + head * head_stride
    offset = batch * angle_batch + pos * angle_row
    dest = output + batch * out_batch + (pos * heads + head) * 128
    _rotate_head(src, cosine + offset, sine + offset, scale, dest, True, eps, 128, pool_stride, fp32_output)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _index_heads_rows(x: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress,
                      scale: asc.GlobalAddress, output: asc.GlobalAddress, length: int, first: int, x_batch: int,
                      x_row: int, angle_batch: int, angle_row: int, out_batch: int, per_block: int, tokens: int,
                      stride_delta: int, spec: asc.ConstExpr[tuple]):
    """Each block normalizes and rotates `per_block` whole tokens (`heads` heads of 128 each). One token
    is copied in a single gather, the per-head arithmetic of `_index_heads_one` runs unchanged, and the
    token leaves in one contiguous copy. The four-token pool gather keeps its `DataCopyParams` shape."""
    heads, head_stride, pool_stride, eps, fp32_output = spec
    base = first + asc.get_block_idx() * per_block
    count = per_block
    if base + per_block > tokens:
        count = tokens - base
    xg, cg, sg, og, scg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                           asc.GlobalTensor())
    xg.set_global_buffer(x)
    cg.set_global_buffer(cosine)
    sg.set_global_buffer(sine)
    og.set_global_buffer(output)
    scg.set_global_buffer(scale)
    pipe = asc.TPipe()
    scratch = asc.TBuf(asc.TPosition.VECCALC)
    # UB scratch (12288 B; learned scale at fp32[2816..]).
    pipe.init_buffer(scratch, 12288)
    x = scratch.get(asc.float32)
    learned = scratch.get(asc.float32)[2816:]
    inbox = asc.TQue(asc.TPosition.VECIN, 1)
    outbox = asc.TQue(asc.TPosition.VECOUT, 1)
    # 4-deep queues: inbox = 4x128 bf16 + cos/sin/tmp (768 bf16 = 1536 B), outbox = 4x128 fp32 (2048 B).
    pipe.init_buffer(que=inbox, num=4, len=1536)
    pipe.init_buffer(que=outbox, num=4, len=2048)
    asc.data_copy(learned, scg, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for i in asc.range(count):
        token = base + i
        batch, pos = token // length, token % length
        source = batch * x_batch + pos * x_row
        offset = batch * angle_batch + pos * angle_row
        place = batch * out_batch + pos * heads * 128
        if fp32_output:
            out = outbox.alloc_tensor(asc.float32)
            data = inbox.alloc_tensor(asc.bfloat16)
            if pool_stride:
                asc.data_copy(data[0:], xg[source:], asc.DataCopyParams(4, 8, stride_delta.cast(asc.uint16), 0))
            elif head_stride == 128:
                asc.data_copy(data[0:], xg[source:], count=heads * 128)
            else:
                asc.data_copy(data[0:], xg[source:], asc.DataCopyParams(heads, 8, stride_delta.cast(asc.uint16), 0))
            asc.data_copy(data[512:], cg[offset:], count=64)
            asc.data_copy(data[576:], sg[offset:], count=64)
            inbox.enque(data)
            head_data = inbox.deque(asc.bfloat16)
            for head in asc.range(heads):
                _rotate_head_math(head_data[head * 128:], head_data[512:], head_data[576:], head_data[0:], learned,
                                  out[head * 128:], head_data[640:], head_data[704:], x, True, eps, 128, pool_stride,
                                  True, False)
            inbox.free_tensor(head_data)
            outbox.enque(out)
            result = outbox.deque(asc.float32)
            asc.data_copy(og[place:], result[0:], count=heads * 128)
            outbox.free_tensor(result)
        else:
            out = outbox.alloc_tensor(asc.bfloat16)
            data = inbox.alloc_tensor(asc.bfloat16)
            if pool_stride:
                asc.data_copy(data[0:], xg[source:], asc.DataCopyParams(4, 8, stride_delta.cast(asc.uint16), 0))
            elif head_stride == 128:
                asc.data_copy(data[0:], xg[source:], count=heads * 128)
            else:
                asc.data_copy(data[0:], xg[source:], asc.DataCopyParams(heads, 8, stride_delta.cast(asc.uint16), 0))
            asc.data_copy(data[512:], cg[offset:], count=64)
            asc.data_copy(data[576:], sg[offset:], count=64)
            inbox.enque(data)
            head_data = inbox.deque(asc.bfloat16)
            for head in asc.range(heads):
                _rotate_head_math(head_data[head * 128:], head_data[512:], head_data[576:], head_data[0:], learned,
                                  out[head * 128:], head_data[640:], head_data[704:], x, True, eps, 128, pool_stride,
                                  False, True)
            inbox.free_tensor(head_data)
            outbox.enque(out)
            result = outbox.deque(asc.bfloat16)
            asc.data_copy(og[place:], result[0:], count=heads * 128)
            outbox.free_tensor(result)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rotate_qk_fast(q: asc.GlobalAddress, k: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress,
                    qw: asc.GlobalAddress, kw: asc.GlobalAddress, qo: asc.GlobalAddress, ko: asc.GlobalAddress,
                    length: int, q_row: int, k_row: int, q_stride: asc.ConstExpr[int], normalize: asc.ConstExpr[bool],
                    eps: asc.ConstExpr[float]):
    """Persistent head-major prefill QK norm + partial RoPE with contiguous 32-token GM stores."""
    tile = 32
    chunks = length.ceildiv(tile)
    total_jobs = 18 * chunks
    qg, kg, cg, sg, qog, kog, qwg, kwg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                          asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                          asc.GlobalTensor(), asc.GlobalTensor())
    qg.set_global_buffer(q)
    kg.set_global_buffer(k)
    cg.set_global_buffer(cosine)
    sg.set_global_buffer(sine)
    qog.set_global_buffer(qo)
    kog.set_global_buffer(ko)
    qwg.set_global_buffer(qw)
    kwg.set_global_buffer(kw)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (114688 B = 112 KiB; tile=32 tokens x 256 head_dim = 8192 elems, RoPE partial dim=64 -> 2048):
    #   [0..100864 B) fp32 (25216 elems): val(8192), sq(8192), x64/c64/s64/cr64(4x2048),
    #                                     lw_q(256), lw_k(256), red(128)
    #   bf16[50432..]: raw(8192), cosb(2048), sinb(2048). 18 heads = 16 Q + 2 K.
    pipe.init_buffer(buf, 114688)
    val = buf.get(asc.float32)
    sq = val[8192:]
    x64 = sq[8192:]
    c64 = x64[2048:]
    s64 = c64[2048:]
    cr64 = s64[2048:]
    lw_q = cr64[2048:]
    lw_k = lw_q[256:]
    red = lw_k[256:]
    raw = buf.get(asc.bfloat16)[50432:]
    cosb = raw[8192:]
    sinb = cosb[2048:]
    if normalize:
        asc.data_copy(lw_q, qwg, count=256)
        asc.data_copy(lw_k, kwg, count=256)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for job in asc.range(asc.get_block_idx(), total_jobs, asc.get_block_num()):
        head = job // chunks
        t0 = (job % chunks) * tile
        n = (length - t0).min(tile)
        if head < 16:
            asc.data_copy(raw, qg[t0 * q_row + head * q_stride:],
                          asc.DataCopyParams(n.cast(asc.uint16), 16, ((q_row - 256) // 16).cast(asc.uint16), 0))
        else:
            asc.data_copy(raw, kg[t0 * k_row + (head - 16) * 256:],
                          asc.DataCopyParams(n.cast(asc.uint16), 16, ((k_row - 256) // 16).cast(asc.uint16), 0))
        asc.data_copy(cosb, cg[t0 * 64:], count=n * 64)
        asc.data_copy(sinb, sg[t0 * 64:], count=n * 64)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        if normalize:
            asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=n * 256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(sq, val, val, count=n * 256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            p_add = asc.BinaryRepeatParams(1, 1, 1, 32, 32, 32)
            asc.add(sq, sq, sq[128:], mask=64, repeat_times=n, repeat_params=p_add)
            asc.add(sq[64:], sq[64:], sq[192:], mask=64, repeat_times=n, repeat_params=p_add)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(sq, sq, sq[64:], mask=64, repeat_times=n, repeat_params=p_add)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(red, sq, mask=64, repeat_time=n, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=32)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(red, red, 1.0 / 256.0, count=n)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(red, red, eps, count=n)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(red, red, count=n)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            for r in asc.range(n):
                asc.muls(val[r * 256:], val[r * 256:], 1.0 / red.get_value(r), count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            p_mul_w = asc.BinaryRepeatParams(1, 1, 1, 32, 32, 0)
            if head < 16:
                for blk in asc.static_range(4):
                    asc.mul(val[blk * 64:], val[blk * 64:], lw_q[blk * 64:], mask=64, repeat_times=n,
                            repeat_params=p_mul_w)
            else:
                for blk in asc.static_range(4):
                    asc.mul(val[blk * 64:], val[blk * 64:], lw_k[blk * 64:], mask=64, repeat_times=n,
                            repeat_params=p_mul_w)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=n * 256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(x64, raw, asc.RoundMode.CAST_NONE, mask=64, repeat_times=n,
                 repeat_params=asc.UnaryRepeatParams(1, 1, 8, 16))
        asc.cast(c64, cosb, asc.RoundMode.CAST_NONE, count=n * 64)
        asc.cast(s64, sinb, asc.RoundMode.CAST_NONE, count=n * 64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        p32 = asc.BinaryRepeatParams(1, 1, 1, 8, 8, 8)
        asc.mul(cr64, x64[32:], s64, mask=32, repeat_times=n, repeat_params=p32)
        asc.mul(cr64[32:], x64, s64[32:], mask=32, repeat_times=n, repeat_params=p32)
        asc.mul(c64, x64, c64, count=n * 64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(cosb, c64, asc.RoundMode.CAST_RINT, count=n * 64)
        asc.cast(sinb, cr64, asc.RoundMode.CAST_RINT, count=n * 64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(c64, cosb, asc.RoundMode.CAST_NONE, count=n * 64)
        asc.cast(cr64, sinb, asc.RoundMode.CAST_NONE, count=n * 64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(x64, c64, cr64, mask=32, repeat_times=n, repeat_params=p32)
        asc.add(x64[32:], c64[32:], cr64[32:], mask=32, repeat_times=n, repeat_params=p32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x64, asc.RoundMode.CAST_RINT, mask=64, repeat_times=n,
                 repeat_params=asc.UnaryRepeatParams(1, 1, 16, 8))
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        if head < 16:
            asc.data_copy(qog[(head * length + t0) * 256:], raw, count=n * 256)
        else:
            asc.data_copy(kog[((head - 16) * length + t0) * 256:], raw, count=n * 256)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def _per_block(tokens, target=896):
    return max(1, -(-tokens // target))


def rotate_qk(q, k, cos, sin, scales=None, eps=1e-6):
    batch, length = q.shape[:2]
    if q.stride(-1) != 1 or (batch > 1 and length > 1 and q.stride(0) != length * q.stride(1)):
        q = q.contiguous()
    if (k.stride(-1) != 1 or k.stride(2) != 256 or (batch > 1 and length > 1 and k.stride(0) != length * k.stride(1))):
        k = k.contiguous()
    cos = cos.expand(batch, length, 64).contiguous()
    sin = sin.expand(batch, length, 64).contiguous()
    qo = q.new_empty((batch, 16, length, 256))
    ko = k.new_empty((batch, 2, length, 256))
    qw, kw = (q, k) if scales is None else scales
    q_row = q.stride(0) if length == 1 else q.stride(1)
    k_row = k.stride(0) if length == 1 else k.stride(1)
    tokens = batch * length
    if (batch == 1 and length >= 64 and q_row >= 256 and q_row % 16 == 0 and (q_row - 256) // 16 <= 65535
            and k_row >= 256 and k_row % 16 == 0 and (k_row - 256) // 16 <= 65535 and q.stride(2) >= 256
            and q.stride(2) % 16 == 0 and tokens * q_row < 1 << 31):
        chunks = (length + 31) // 32
        launch(_rotate_qk_fast, min(56, 18 * chunks), (q, k, cos, sin, qw, kw, qo, ko),
               (q.stride(2), scales is not None, eps), dimensions=(length, q_row, k_row))
        return qo, ko
    small = tokens <= _ROW_KERNEL_MAX_TOKENS or length > 4096 or q.stride(2) % 16 or q.stride(2) < 256 or q.stride(
        2) > 65535 * 16 + 256
    if small:
        for first in range(0, tokens * 18, 65535):
            launch(_rotate_qk_one, min(65535, tokens * 18 - first), (q, k, cos, sin, qw, kw, qo, ko),
                   (q.stride(2), scales is not None, eps), dimensions=(length, first, q_row, k_row))
        return qo, ko
    per = _per_block(tokens)
    for first in range(0, tokens, 65535 * per):
        span = min(65535 * per, tokens - first)
        launch(_rotate_qk_rows, -(-span // per), (q, k, cos, sin, qw, kw, qo, ko),
               (q.stride(2), scales is not None, eps),
               dimensions=(length, first, q_row, k_row, per, tokens, (q.stride(2) - 256) // 16))
    return qo, ko


def index_heads(x, cos, sin, scale, eps, *, pool=False, output=None, fp32=False):
    """Normalize and rotate four queries or one four-token compressed key per position."""
    batch, length = x.shape[:2]
    heads = 1 if pool else 4
    if x.stride(-1) != 1 or (pool and (x.stride(2) % 16 or x.stride(2) < 128)):
        x = x.contiguous()
    cos, sin = cos.expand(batch, length, 64), sin.expand(batch, length, 64)
    if cos.stride() != sin.stride() or cos.stride(-1) != 1:
        cos, sin = cos.contiguous(), sin.contiguous()
    if output is None:
        output = x.new_empty((batch, length, heads, 128), dtype=torch.float32 if fp32 else x.dtype)
    tokens = batch * length
    if (tokens <= _ROW_KERNEL_MAX_TOKENS
            or (not pool and (x.stride(2) % 16 or x.stride(2) < 128 or x.stride(2) > 65535 * 16 + 128))):
        jobs = tokens * heads
        for first in range(0, jobs, 65535):
            launch(_index_heads_one, min(jobs - first, 65535), (x, cos, sin, scale, output),
                   ((heads, x.stride(2), x.stride(2) if pool else 0, eps, output.dtype == torch.float32), ),
                   dimensions=(length, first, x.stride(0), x.stride(1), cos.stride(0), cos.stride(1), output.stride(0)))
        return output
    per = _per_block(tokens)
    for first in range(0, tokens, 65535 * per):
        span = min(65535 * per, tokens - first)
        launch(
            _index_heads_rows, -(-span // per), (x, cos, sin, scale, output),
            ((heads, x.stride(2), x.stride(2) if pool else 0, eps, output.dtype == torch.float32), ),
            dimensions=(length, first, x.stride(0), x.stride(1), cos.stride(0), cos.stride(1), output.stride(0), per,
                        tokens, (x.stride(2) - 128) // 16))
    return output
