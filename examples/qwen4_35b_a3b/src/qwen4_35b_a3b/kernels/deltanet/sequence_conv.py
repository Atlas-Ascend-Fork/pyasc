# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Token-major four-tap convolution, including the BF16 rounding before SiLU."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

# Up to this many 32-token by 128-channel tiles the one-tile kernel is as fast: decode is latency-bound.
_ROW_KERNEL_MAX_TILES = 512


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _conv_rows(
    x: asc.GlobalAddress,
    weights: asc.GlobalAddress,
    output: asc.GlobalAddress,
    length: int,
    kept: int,
    first: int,
    dilation: asc.ConstExpr[int],
):
    tile = first + asc.get_block_idx()
    col = (tile % 64) * 128
    seqs = kept.ceildiv(32)
    row = tile // 64 % seqs * 32
    batch = tile // 64 // seqs
    valid = (kept - row).min(32)
    begin = length - kept + row - 3 * dilation
    skip = (0 - begin).max(0)
    t0 = begin.max(0)
    count = valid + 3 * dilation - skip
    src, wgt, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + (batch * length + t0) * 8192 + col)
    wgt.set_global_buffer(weights + col)
    dst.set_global_buffer(output + (batch * kept + row) * 8192 + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (110592 B = 108 KiB; 32 output rows + up to 9 halo = 41..42 rows x 128 = 5376 elems):
    #   fp32 val(5376)/w(4x128=512)/acc(32x128=4096)/den(4096); bf16[28672:] raw(5376)/wx(512)/out(4096).
    # DMA block gap 504 = (8192 - 128) // 16.
    pipe.init_buffer(buf, 110592)
    val = buf.get(asc.float32)
    w = val[5376:]
    acc = val[5888:]
    den = val[9984:]
    raw = buf.get(asc.bfloat16)[28672:]
    wx = raw[5376:]
    out = raw[5888:]
    # A tile holds 32 outputs and up to nine preceding tokens. Zero the left halo
    # before DMA loads the available rows, including the tail of the previous cache.
    clear = raw.reinterpret_cast(asc.int32)
    asc.duplicate(clear, 0, count=2688)
    asc.set_flag(asc.HardEvent.V_MTE2, 0)
    asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.data_copy(raw[skip * 128:], src, asc.DataCopyParams(count.cast(asc.uint16), 8, 504, 0))
    asc.data_copy(wx, wgt, asc.DataCopyParams(4, 8, 504, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=(32 + 3 * dilation) * 128)
    asc.cast(w, wx, asc.RoundMode.CAST_NONE, count=512)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for h in asc.static_range(2):
        asc.mul(
            acc[h * 64:],
            val[h * 64:],
            w[h * 64:],
            mask=64,
            repeat_times=32,
            repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0),
        )
    for tap in asc.static_range(1, 4):
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for h in asc.static_range(2):
            asc.mul_add_dst(
                acc[h * 64:],
                val[tap * dilation * 128 + h * 64:],
                w[tap * 128 + h * 64:],
                mask=64,
                repeat_times=32,
                repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0),
            )
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(acc, out, asc.RoundMode.CAST_NONE, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(den, acc, -1.0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(den, den, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(den, den, 1.0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(acc, acc, den, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, out, asc.DataCopyParams(valid.cast(asc.uint16), 8, 0, 504))


@asc.jit
def _conv_tile(data, out, val, w, acc, den, dilation: asc.ConstExpr[int]):
    """The per-tile arithmetic of `_conv_rows`, unchanged: cast, four taps, BF16 round, SiLU, round."""
    asc.cast(val, data, asc.RoundMode.CAST_NONE, count=(32 + 3 * dilation) * 128)
    asc.cast(w, data[(32 + 3 * dilation) * 128:], asc.RoundMode.CAST_NONE, count=512)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for h in asc.static_range(2):
        asc.mul(
            acc[h * 64:],
            val[h * 64:],
            w[h * 64:],
            mask=64,
            repeat_times=32,
            repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0),
        )
    for tap in asc.static_range(1, 4):
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for h in asc.static_range(2):
            asc.mul_add_dst(
                acc[h * 64:],
                val[tap * dilation * 128 + h * 64:],
                w[tap * 128 + h * 64:],
                mask=64,
                repeat_times=32,
                repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0),
            )
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(acc, out, asc.RoundMode.CAST_NONE, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(den, acc, -1.0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(den, den, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(den, den, 1.0, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(acc, acc, den, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(out, acc, asc.RoundMode.CAST_RINT, count=4096)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _conv_rows_g(
    x: asc.GlobalAddress,
    weights: asc.GlobalAddress,
    output: asc.GlobalAddress,
    length: int,
    kept: int,
    first: int,
    total: int,
    per_block: int,
    dilation: asc.ConstExpr[int],
    depth: asc.ConstExpr[int],
):
    """`_conv_rows` with `per_block` tiles per block and pipelined tile copies (arithmetic unchanged)."""
    base = first + asc.get_block_idx() * per_block
    inp, wgt, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(x)
    wgt.set_global_buffer(weights)
    dst.set_global_buffer(output)
    pipe = asc.TPipe()
    rows = (32 + 3 * dilation) * 128
    # Queues: inbox holds (32 + 3*dilation)x128 bf16 + 4x128 taps (1024 B); outbox holds 32x128 bf16 (8192 B);
    # VECCALC buf (56320 B) holds fp32 val(5376)/w(512)/acc(4096)/den(4096) = 14080 fp32.
    inbox, outbox = asc.TQue(asc.TPosition.VECIN, 1), asc.TQue(asc.TPosition.VECOUT, 1)
    pipe.init_buffer(que=inbox, num=depth, len=rows * 2 + 1024)
    pipe.init_buffer(que=outbox, num=depth, len=8192)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 56320)
    val = buf.get(asc.float32)
    w, acc, den = val[5376:], val[5888:], val[9984:]
    for index in asc.range(per_block):
        tile = base + index
        if tile < total:
            col = (tile % 64) * 128
            seqs = kept.ceildiv(32)
            row = tile // 64 % seqs * 32
            batch = tile // 64 // seqs
            valid = (kept - row).min(32)
            begin = length - kept + row - 3 * dilation
            skip = (0 - begin).max(0)
            t0 = begin.max(0)
            count = valid + 3 * dilation - skip
            src = inp[(batch * length + t0) * 8192 + col:]
            raw = inbox.alloc_tensor(asc.bfloat16)
            # Zero the left halo before the DMA loads the available rows.
            asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=rows // 2)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            asc.data_copy(raw[skip * 128:], src, asc.DataCopyParams(count.cast(asc.uint16), 8, 504, 0))
            asc.data_copy(raw[rows:], wgt[col:], asc.DataCopyParams(4, 8, 504, 0))
            inbox.enque(raw)
            data = inbox.deque(asc.bfloat16)
            result = outbox.alloc_tensor(asc.bfloat16)
            _conv_tile(data, result, val, w, acc, den, dilation)
            outbox.enque(result)
            inbox.free_tensor(data)
            done = outbox.deque(asc.bfloat16)
            dest = dst[(batch * kept + row) * 8192 + col:]
            asc.data_copy(dest, done, asc.DataCopyParams(valid.cast(asc.uint16), 8, 0, 504))
            outbox.free_tensor(done)


def pack_conv_weights(conv):
    weight = conv.weight
    if (weight.device.type == "npu" and weight.dtype == torch.bfloat16 and conv.bias is None
            and weight.shape == (8192, 1, 4) and conv.groups == 8192 and conv.dilation[0] in (1, 3)):
        packed = weight.detach()[:, 0].T.contiguous()
        conv.register_buffer("pyasc_taps", packed, persistent=False)


def convolve_sequence(x, packed_w, keep, dilation, *, out=None):
    x = x.transpose(1, 2).contiguous()
    b, t, c = x.shape
    if out is None:
        out = x.new_empty((b, keep, c))
    elif out.shape != (b, keep, c) or out.dtype != x.dtype or not out.is_contiguous():
        raise ValueError("Invalid packed convolution output")
    total = b * ((keep + 31) // 32) * 64
    if total <= _ROW_KERNEL_MAX_TILES:
        for first in range(0, total, 65535):
            launch(_conv_rows, min(total - first, 65535), (x, packed_w, out), (dilation, ), dimensions=(t, keep, first))
        return out.transpose(1, 2)
    depth = 2
    for first in range(0, total, 65535):
        count = min(total - first, 65535)
        per_block = max(1, -(-count // 448))
        launch(_conv_rows_g, -(-count // per_block), (x, packed_w, out), (dilation, depth),
               dimensions=(t, keep, first, total, per_block))
    return out.transpose(1, 2)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _ple_window(x: asc.GlobalAddress, history: asc.GlobalAddress, output: asc.GlobalAddress, length: int,
                batch_pitch: int, token_pitch: int, history_pitch: int, cached: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    batch, col = job // 64, job % 64 * 128
    width = 10 if cached else 9
    src, old, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + batch * batch_pitch + col)
    old.set_global_buffer(history + batch * history_pitch + col)
    dst.set_global_buffer(output + batch * width * 8192 + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2560 B = 10 rows x 128 bf16): [0..1152) 9 cached history rows, [1152..1280) new token; gap 504 blocks.
    pipe.init_buffer(buf, 2560)
    raw = buf.get(asc.bfloat16)
    if cached:
        asc.data_copy(raw, old, asc.DataCopyParams(9, 8, 504, 0))
        asc.data_copy(raw[1152:], src, count=128)
    else:
        valid = length.min(9)
        if valid < 9:
            asc.duplicate(raw.reinterpret_cast(asc.int16), 0, count=(9 - valid) * 128)
        asc.data_copy(raw[(9 - valid) * 128:], src[(length - valid) * token_pitch:],
                      asc.DataCopyParams(valid.cast(asc.uint16), 8, ((token_pitch - 128) // 16).cast(asc.uint16), 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, asc.DataCopyParams(width, 8, 0, 504))


def ple_window(x, past=None):
    batch, length = x.shape[:2]
    window = x.new_empty((batch, 10 if past is not None else 9, 8192))
    launch(_ple_window, batch * 64, (x, x if past is None else past, window), (past is not None, ),
           dimensions=(length, x.stride(0), x.stride(1), 0 if past is None else past.stride(0)))
    return window


def ple_short_conv(self, hidden_states, cache, **kwargs):
    batch, length, _ = hidden_states.shape
    if (hidden_states.dtype != torch.bfloat16 or not length
            or batch * (length + self.short_conv_state_len) * 8192 >= 1 << 31):
        return type(self)._short_conv(self, hidden_states, cache, **kwargs)
    values = hidden_states.transpose(1, 2)
    layer = cache.layers[self.layer_idx] if getattr(cache, "pyasc_owned_states", False) else None
    past = cache.get_conv_state(self.layer_idx, 1) if layer is not None else None
    if (layer is not None and not layer.record_past and self.short_conv_state_len == 9 and batch <= 1023
            and hidden_states.stride(-1) == 1 and hidden_states.stride(1) == 8192
            and (past is None or (length == 1 and past.stride()[1:] == (1, 8192)))):
        window = ple_window(hidden_states, past)
        layer.conv_states[1] = window[:, -9:].transpose(1, 2)
        layer.conv_kernel_size[1] = 9
        layer.has_previous_state[1] = layer.is_conv_states_initialized[1] = True
        if past is not None:
            values = window.transpose(1, 2)
    elif (layer is not None and not layer.record_past and past is not None and length > 1
          and self.short_conv_state_len == 9 and past.stride()[1:] == (1, 8192) and hidden_states.stride(-1) == 1):
        from .conv_window import prepend_history
        joined = prepend_history(hidden_states, past)
        layer.conv_states[1] = ple_window(joined).transpose(1, 2)
        values = joined.transpose(1, 2)
    elif cache is not None:
        values = cache.update_conv_state(values, self.layer_idx, state_idx=1,
                                         conv_kernel_size=self.short_conv_state_len)
    return convolve_sequence(values, self.conv1d.pyasc_taps, length, self.conv1d.dilation[0]).transpose(1, 2)
