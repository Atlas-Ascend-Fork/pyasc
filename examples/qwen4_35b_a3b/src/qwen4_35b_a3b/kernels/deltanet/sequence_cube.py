# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four-tap depthwise DeltaNet prefill convolution with BF16 Cube accumulation."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from ..linear.vision_projection import product


def diagonal_taps(weight):
    # A tap occupies its own K block, preserving Cube accumulation across the four products.
    blocks = torch.diag_embed(weight.reshape(128, 64, 4).transpose(1, 2))
    return blocks.permute(0, 2, 1, 3).contiguous().view(128, 64, 256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_taps(x: asc.GlobalAddress, packed: asc.GlobalAddress, batches: int, length: int, keep: int, first: int):
    job = first + asc.get_block_idx()
    group = job % 128
    row = job // 128 % keep.ceildiv(128) * 128
    batch = job // 128 // keep.ceildiv(128)
    valid = (keep - row).min(128)
    begin = length - keep + row - 3
    skip = (0 - begin).max(0)
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + (batch * length + begin.max(0)) * 8192 + group * 64)
    out.set_global_buffer(packed + ((group * batches + batch) * keep + row) * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout ((131+512)*128 = 82304 B): raw (131=128+3 rows x 64 bf16) + operands (128 rows x 4 taps x 64 bf16).
    # DMA block gap 508 = (8192 - 64) // 16.
    pipe.init_buffer(buf, (131 + 512) * 128)
    raw = buf.get(asc.bfloat16)
    operands = raw[131 * 64:]
    if skip:
        asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=skip * 32)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
    asc.data_copy(raw[skip * 64:], src, asc.DataCopyParams((valid + 3 - skip).cast(asc.uint16), 4, 508, 0))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for tap in asc.static_range(4):
        asc.data_copy(operands[tap * 64:], raw[tap * 64:], asc.DataCopyParams(valid.cast(asc.uint16), 4, 0, 12))
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, operands, count=valid * 256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _activate_taps(x: asc.GlobalAddress, y: asc.GlobalAddress, rows: int, first: int):
    job = first + asc.get_block_idx()
    group, row = job % 128, job // 128 * 128
    count = (rows - row).min(128)
    inp, out = asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(x + (group * rows + row) * 64)
    out.set_global_buffer(y + row * 8192 + group * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (81920 B; 128 rows x 64 ch = 8192 elems): fp32 val/den (2x8192 = 65536 B), bf16 raw[32768:] (16384 B).
    pipe.init_buffer(buf, 81920)
    val = buf.get(asc.float32)
    den = val[8192:]
    raw = buf.get(asc.bfloat16)[32768:]
    asc.data_copy(raw, inp, count=count * 64)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(den, val, -1., count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(den, den, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(den, den, 1., count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(val, val, den, count=count * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, val, asc.RoundMode.CAST_RINT, count=count * 64)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, raw, asc.DataCopyParams(count.cast(asc.uint16), 4, 0, 508))


def _project(x, weight, output):
    batch, length = x.shape[:2]
    keep = output.size(1)
    operands = x.new_empty((128, batch * keep, 256))
    jobs = batch * ((keep + 127) // 128) * 128
    for first in range(0, jobs, 65535):
        launch(_pack_taps, min(65535, jobs - first), (x, operands), (), dimensions=(batch, length, keep, first))
    result = product(operands, weight)
    jobs = ((batch * keep + 127) // 128) * 128
    for first in range(0, jobs, 65535):
        launch(_activate_taps, min(65535, jobs - first), (result, output), (), dimensions=(batch * keep, first))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _fused_prefill_conv(x_ptr: asc.GlobalAddress, w_ptr: asc.GlobalAddress, y_ptr: asc.GlobalAddress, batches: int,
                        length: int, keep: int):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (86016 B; 8192 channels = 16 tiles x 512, 8-row sub-tile + 3 history = 11 rows = 5632 bf16/bank):
    #   fp32: w_fp(4x512=2048), acc(8x512=4096), tmp(4096) -> 10240 fp32 (40960 B);
    #   bf16[20480..]: raw_w(2048), ping-pong raw_in(2x5632=11264), ping-pong raw_out(2x4096=8192).
    # DMA block gap 480 = (8192 - 512) // 16 (32B blocks between 512-bf16 channel slices).
    pipe.init_buffer(buf, 86016)
    w_fp = buf.get(asc.float32)
    acc = w_fp[2048:]
    tmp = acc[4096:]
    raw_w = buf.get(asc.bfloat16)[20480:]
    raw_in = raw_w[2048:]
    raw_out = raw_in[11264:]
    src, wt, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    t_blocks = keep.ceildiv(32)
    bt_blocks = batches * t_blocks
    total_jobs = bt_blocks * 16
    base_off = length - keep
    for job in asc.range(asc.get_block_idx(), total_jobs, asc.get_block_num()):
        c_tile = job // bt_blocks
        rem = job % bt_blocks
        batch = rem // t_blocks
        t0 = (rem % t_blocks) * 32
        c0 = c_tile * 512
        for tap in asc.static_range(4):
            wt.set_global_buffer(w_ptr + tap * 8192 + c0)
            asc.data_copy(raw_w[tap * 512:], wt, count=512)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(w_fp, raw_w, asc.RoundMode.CAST_NONE, count=2048)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        rows_job = (keep - t0).min(32)
        sub_iters = rows_job.ceildiv(8)
        for sub in asc.range(sub_iters):
            bank = sub % 2
            in_o = bank * 5632
            out_o = bank * 4096
            r_start = t0 + sub * 8
            n_rows = (rows_job - sub * 8).min(8)
            in_begin = base_off + r_start - 3
            skip = (0 - in_begin).max(0)
            load_rows = n_rows + 3 - skip
            if sub >= 2:
                asc.wait_flag(asc.HardEvent.V_MTE2, bank)
            if skip > 0:
                asc.duplicate(raw_in[in_o:].reinterpret_cast(asc.int32), 0, count=skip * 256)
                asc.set_flag(asc.HardEvent.V_MTE2, 2)
                asc.wait_flag(asc.HardEvent.V_MTE2, 2)
            src.set_global_buffer(x_ptr + (batch * length + in_begin.max(0)) * 8192 + c0)
            asc.data_copy(raw_in[in_o + skip * 512:], src, asc.DataCopyParams(load_rows.cast(asc.uint16), 32, 480, 0))
            asc.set_flag(asc.HardEvent.MTE2_V, bank)
            asc.wait_flag(asc.HardEvent.MTE2_V, bank)
            num = n_rows * 512
            asc.cast(acc, raw_in[in_o:], asc.RoundMode.CAST_NONE, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for cs in asc.static_range(8):
                asc.mul(acc[cs * 64:], acc[cs * 64:], w_fp[cs * 64:], mask=64, repeat_times=n_rows,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for tap in asc.static_range(1, 4):
                asc.cast(tmp, raw_in[in_o + tap * 512:], asc.RoundMode.CAST_NONE, count=num)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                for cs in asc.static_range(8):
                    asc.mul(tmp[cs * 64:], tmp[cs * 64:], w_fp[tap * 512 + cs * 64:], mask=64, repeat_times=n_rows,
                            repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(acc, acc, tmp, count=num)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            if sub + 2 < sub_iters:
                asc.set_flag(asc.HardEvent.V_MTE2, bank)
            if sub >= 2:
                asc.wait_flag(asc.HardEvent.MTE3_V, bank)
            asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(acc, raw_out[out_o:], asc.RoundMode.CAST_NONE, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(tmp, acc, -1.0, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(tmp, tmp, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(tmp, tmp, 1.0, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(acc, acc, tmp, count=num)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
            asc.set_flag(asc.HardEvent.V_MTE3, bank)
            asc.wait_flag(asc.HardEvent.V_MTE3, bank)
            dst.set_global_buffer(y_ptr + (batch * keep + r_start) * 8192 + c0)
            asc.data_copy(dst, raw_out[out_o:], asc.DataCopyParams(n_rows.cast(asc.uint16), 32, 0, 480))
            if sub + 2 < sub_iters:
                asc.set_flag(asc.HardEvent.MTE3_V, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def prefill_conv_rows(x, taps, keep):
    """Run fused four-tap depthwise convolution + SiLU directly on [B, L, 8192] rows."""
    squeezed = x.ndim == 2
    if squeezed:
        x = x.unsqueeze(0)
    if not x.is_contiguous():
        x = x.contiguous()
    if not taps.is_contiguous():
        taps = taps.contiguous()
    batch, length, width = x.shape
    output = x.new_empty((batch, keep, width))
    if batch * length * width < (1 << 31):
        jobs = batch * ((keep + 31) // 32) * 16
        launch(_fused_prefill_conv, min(56, jobs), (x, taps, output), (), dimensions=(batch, length, keep))
    else:
        for b in range(batch):
            for start in range(0, keep, 4096):
                end = min(keep, start + 4096)
                source = length - keep + start
                seg = x[b:b + 1, max(0, source - 3):length - keep + end].contiguous()
                seg_keep = end - start
                jobs = ((seg_keep + 31) // 32) * 16
                launch(_fused_prefill_conv, min(56, jobs), (seg, taps, output[b:b + 1, start:end]), (),
                       dimensions=(1, seg.size(1), seg_keep))
    return output[0] if squeezed else output


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _fused_paged_conv(x_ptr: asc.GlobalAddress, hist_ptr: asc.GlobalAddress, w_ptr: asc.GlobalAddress,
                      y_ptr: asc.GlobalAddress, length: int, row_stride: int, warm: asc.ConstExpr[bool]):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (188416 B = 184 KiB; 16-row sub-tile + 3 history = 19 rows x 512 = 9728 elems/bank):
    #   fp32 (28160 elems = 112640 B): w_fp(2048), x_fp(9728), acc(8192), tmp(8192);
    #   bf16[28160*2..]: raw_w(2048), ping-pong raw_in(2x9728=19456), ping-pong raw_out(2x8192=16384).
    # DMA block gap 480 = (8192 - 512) // 16.
    pipe.init_buffer(buf, 188416)
    w_fp = buf.get(asc.float32)
    x_fp = w_fp[2048:]
    acc = x_fp[9728:]
    tmp = acc[8192:]
    raw_w = buf.get(asc.bfloat16)[28160 * 2:]
    raw_in = raw_w[2048:]
    raw_out = raw_in[19456:]
    src, hist, wt, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x_gap = ((row_stride - 512) // 16).cast(asc.uint16)
    t_subs = length.ceildiv(16)
    total_subs = t_subs * 16
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    per = total_subs // bnum
    rem = total_subs % bnum
    s0 = bid * per + bid.min(rem)
    n_it = per + (1 if bid < rem else 0)
    last_c = bid * 0 - 1

    for it in asc.range(n_it):
        sub_id = s0 + it
        c_tile = sub_id // t_subs
        r_start = (sub_id % t_subs) * 16
        n_rows = (length - r_start).min(16)
        c0 = c_tile * 512
        bank = it % 2
        in_o = bank * 9728
        out_o = bank * 8192

        if c_tile != last_c:
            if it > 0:
                asc.set_flag(asc.HardEvent.V_MTE2, 2)
                asc.wait_flag(asc.HardEvent.V_MTE2, 2)
            for tap in asc.static_range(4):
                wt.set_global_buffer(w_ptr + tap * 8192 + c0)
                asc.data_copy(raw_w[tap * 512:], wt, count=512)
            asc.set_flag(asc.HardEvent.MTE2_V, 2)
            asc.wait_flag(asc.HardEvent.MTE2_V, 2)
            asc.cast(w_fp, raw_w, asc.RoundMode.CAST_NONE, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            last_c = c_tile

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        if r_start == 0:
            if warm:
                hist.set_global_buffer(hist_ptr + c0)
                asc.data_copy(raw_in[in_o:], hist, asc.DataCopyParams(3, 32, 480, 0))
            else:
                asc.duplicate(raw_in[in_o:].reinterpret_cast(asc.int32), 0, count=3 * 256)
                asc.set_flag(asc.HardEvent.V_MTE2, 3)
                asc.wait_flag(asc.HardEvent.V_MTE2, 3)
            src.set_global_buffer(x_ptr + c0)
            asc.data_copy(raw_in[in_o + 3 * 512:], src, asc.DataCopyParams(n_rows.cast(asc.uint16), 32, x_gap, 0))
        else:
            src.set_global_buffer(x_ptr + (r_start - 3) * row_stride + c0)
            asc.data_copy(raw_in[in_o:], src, asc.DataCopyParams((n_rows + 3).cast(asc.uint16), 32, x_gap, 0))
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        num = n_rows * 512
        asc.cast(x_fp, raw_in[in_o:], asc.RoundMode.CAST_NONE, count=(n_rows + 3) * 512)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for cs in asc.static_range(8):
            asc.mul(acc[cs * 64:], x_fp[cs * 64:], w_fp[cs * 64:], mask=64, repeat_times=n_rows,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for tap in asc.static_range(1, 4):
            for cs in asc.static_range(8):
                asc.mul_add_dst(acc[cs * 64:], x_fp[tap * 512 + cs * 64:], w_fp[tap * 512 + cs * 64:], mask=64,
                                repeat_times=n_rows, repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(acc, raw_out[out_o:], asc.RoundMode.CAST_NONE, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(tmp, acc, -1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(tmp, tmp, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(tmp, tmp, 1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(acc, acc, tmp, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        dst.set_global_buffer(y_ptr + r_start * 8192 + c0)
        asc.data_copy(dst, raw_out[out_o:], asc.DataCopyParams(n_rows.cast(asc.uint16), 32, 0, 480))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _update_conv_history(x_ptr: asc.GlobalAddress, hist_ptr: asc.GlobalAddress, length: int, row_stride: int,
                         warm: asc.ConstExpr[bool]):
    c0 = asc.get_block_idx() * 512
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B = 4096 bf16): old[0..1536) (up to 3 retained history rows x 512), new[1536..3072) (tail rows).
    pipe.init_buffer(buf, 8192)
    old = buf.get(asc.bfloat16)
    new = old[1536:]
    valid = length.min(3)
    retain = 3 - valid
    x_gap = ((row_stride - 512) // 16).cast(asc.uint16)
    dst.set_global_buffer(hist_ptr + c0)
    if retain > 0:
        if warm:
            asc.data_copy(old, dst[valid * 8192:], asc.DataCopyParams(retain.cast(asc.uint16), 32, 480, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        else:
            asc.duplicate(old.reinterpret_cast(asc.int32), 0, count=retain * 256)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    src.set_global_buffer(x_ptr + (length - valid) * row_stride + c0)
    asc.data_copy(new, src, asc.DataCopyParams(valid.cast(asc.uint16), 32, x_gap, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 1)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 1)
    if retain > 0:
        asc.data_copy(dst, old, asc.DataCopyParams(retain.cast(asc.uint16), 32, 0, 480))
    asc.data_copy(dst[retain * 8192:], new, asc.DataCopyParams(valid.cast(asc.uint16), 32, 0, 480))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _fused_paged_conv_batch(x_ptr: asc.GlobalAddress, cache_ptr: asc.GlobalAddress, slots_ptr: asc.GlobalAddress,
                            w_ptr: asc.GlobalAddress, y_ptr: asc.GlobalAddress, batches: int, length: int,
                            row_stride: int, page_stride: asc.ConstExpr[int], slot_stride: asc.ConstExpr[int],
                            warm: asc.ConstExpr[bool]):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Same 188416 B (184 KiB) 16-row UB layout as _fused_paged_conv (19x512 = 9728 elems/bank).
    pipe.init_buffer(buf, 188416)
    w_fp = buf.get(asc.float32)
    x_fp = w_fp[2048:]
    acc = x_fp[9728:]
    tmp = acc[8192:]
    raw_w = buf.get(asc.bfloat16)[28160 * 2:]
    raw_in = raw_w[2048:]
    raw_out = raw_in[19456:]
    src, hist, wt, dst, idx_g = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                 asc.GlobalTensor())
    idx_g.set_global_buffer(slots_ptr)
    x_gap = ((row_stride - 512) // 16).cast(asc.uint16)
    t_subs = length.ceildiv(16)
    bt_subs = batches * t_subs
    total_subs = bt_subs * 16
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    per = total_subs // bnum
    rem = total_subs % bnum
    s0 = bid * per + bid.min(rem)
    n_it = per + (1 if bid < rem else 0)
    last_c = bid * 0 - 1

    for it in asc.range(n_it):
        sub_id = s0 + it
        c_tile = sub_id // bt_subs
        rem_s = sub_id % bt_subs
        b = rem_s // t_subs
        r_start = (rem_s % t_subs) * 16
        n_rows = (length - r_start).min(16)
        c0 = c_tile * 512
        bank = it % 2
        in_o = bank * 9728
        out_o = bank * 8192

        if c_tile != last_c:
            if it > 0:
                asc.set_flag(asc.HardEvent.V_MTE2, 2)
                asc.wait_flag(asc.HardEvent.V_MTE2, 2)
            for tap in asc.static_range(4):
                wt.set_global_buffer(w_ptr + tap * 8192 + c0)
                asc.data_copy(raw_w[tap * 512:], wt, count=512)
            asc.set_flag(asc.HardEvent.MTE2_V, 2)
            asc.wait_flag(asc.HardEvent.MTE2_V, 2)
            asc.cast(w_fp, raw_w, asc.RoundMode.CAST_NONE, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            last_c = c_tile

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        if r_start == 0:
            if warm:
                slot = idx_g.get_value(b * slot_stride).cast(asc.int32)
                addr = cache_ptr
                for _ in asc.static_range(16):
                    addr = addr + slot * (page_stride // 16)
                hist.set_global_buffer(addr + slot * (page_stride % 16) + c0)
                asc.data_copy(raw_in[in_o:], hist, asc.DataCopyParams(3, 32, 480, 0))
            else:
                asc.duplicate(raw_in[in_o:].reinterpret_cast(asc.int32), 0, count=3 * 256)
                asc.set_flag(asc.HardEvent.V_MTE2, 3)
                asc.wait_flag(asc.HardEvent.V_MTE2, 3)
            src.set_global_buffer(x_ptr + (b * length) * row_stride + c0)
            asc.data_copy(raw_in[in_o + 3 * 512:], src, asc.DataCopyParams(n_rows.cast(asc.uint16), 32, x_gap, 0))
        else:
            src.set_global_buffer(x_ptr + (b * length + r_start - 3) * row_stride + c0)
            asc.data_copy(raw_in[in_o:], src, asc.DataCopyParams((n_rows + 3).cast(asc.uint16), 32, x_gap, 0))
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        num = n_rows * 512
        asc.cast(x_fp, raw_in[in_o:], asc.RoundMode.CAST_NONE, count=(n_rows + 3) * 512)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for cs in asc.static_range(8):
            asc.mul(acc[cs * 64:], x_fp[cs * 64:], w_fp[cs * 64:], mask=64, repeat_times=n_rows,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for tap in asc.static_range(1, 4):
            for cs in asc.static_range(8):
                asc.mul_add_dst(acc[cs * 64:], x_fp[tap * 512 + cs * 64:], w_fp[tap * 512 + cs * 64:], mask=64,
                                repeat_times=n_rows, repeat_params=asc.BinaryRepeatParams(1, 1, 1, 64, 64, 0))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(acc, raw_out[out_o:], asc.RoundMode.CAST_NONE, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(tmp, acc, -1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(tmp, tmp, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(tmp, tmp, 1.0, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(acc, acc, tmp, count=num)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[out_o:], acc, asc.RoundMode.CAST_RINT, count=num)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        dst.set_global_buffer(y_ptr + (b * length + r_start) * 8192 + c0)
        asc.data_copy(dst, raw_out[out_o:], asc.DataCopyParams(n_rows.cast(asc.uint16), 32, 0, 480))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _update_conv_history_batch(x_ptr: asc.GlobalAddress, cache_ptr: asc.GlobalAddress, slots_ptr: asc.GlobalAddress,
                               batches: int, length: int, row_stride: int, page_stride: asc.ConstExpr[int],
                               slot_stride: asc.ConstExpr[int], warm: asc.ConstExpr[bool]):
    src, dst, idx_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    idx_g.set_global_buffer(slots_ptr)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B = 4096 bf16): old[0..1536) (up to 3 retained history rows x 512), new[1536..3072) (tail rows).
    pipe.init_buffer(buf, 8192)
    old = buf.get(asc.bfloat16)
    new = old[1536:]
    valid = length.min(3)
    retain = 3 - valid
    x_gap = ((row_stride - 512) // 16).cast(asc.uint16)
    total_jobs = batches * 16
    for job in asc.range(asc.get_block_idx(), total_jobs, asc.get_block_num()):
        b = job // 16
        c0 = (job % 16) * 512
        slot = idx_g.get_value(b * slot_stride).cast(asc.int32)
        addr = cache_ptr
        for _ in asc.static_range(16):
            addr = addr + slot * (page_stride // 16)
        dst.set_global_buffer(addr + slot * (page_stride % 16) + c0)
        if retain > 0:
            if warm:
                asc.data_copy(old, dst[valid * 8192:], asc.DataCopyParams(retain.cast(asc.uint16), 32, 480, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            else:
                asc.duplicate(old.reinterpret_cast(asc.int32), 0, count=retain * 256)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        src.set_global_buffer(x_ptr + (b * length + length - valid) * row_stride + c0)
        asc.data_copy(new, src, asc.DataCopyParams(valid.cast(asc.uint16), 32, x_gap, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 1)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 1)
        if retain > 0:
            asc.data_copy(dst, old, asc.DataCopyParams(retain.cast(asc.uint16), 32, 0, 480))
        asc.data_copy(dst[retain * 8192:], new, asc.DataCopyParams(valid.cast(asc.uint16), 32, 0, 480))
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _row_stride_ok(x, rows):
    return (x.stride(-1) == 1 and 8192 <= x.stride(0) <= 65535 * 16 + 512 and x.stride(0) % 16 == 0
            and rows * x.stride(0) < (1 << 31))


def paged_prefill_conv_batch(x, conv_cache, slots, taps, warm, *, update=True, batch_size=None):
    """Run four-tap depthwise conv + SiLU over a batch of equal-length prefill requests."""
    if x.ndim == 2 and batch_size is not None:
        batch = batch_size
        length = x.size(0) // batch
        if _row_stride_ok(x, x.size(0)):
            row_stride = x.stride(0)
        else:
            x = x.contiguous()
            row_stride = 8192
    else:
        if not x.is_contiguous():
            x = x.contiguous()
        batch, length = x.shape[:2]
        row_stride = 8192
    if not taps.is_contiguous():
        taps = taps.contiguous()
    output = x.new_empty((batch, length, 8192))
    constants = (conv_cache.stride(0), slots.stride(0), bool(warm))
    jobs = batch * ((length + 15) // 16) * 16
    launch(_fused_paged_conv_batch, min(56, jobs), (x, conv_cache, slots, taps, output), constants,
           dimensions=(batch, length, row_stride))
    if update:
        launch(_update_conv_history_batch, min(56, batch * 16), (x, conv_cache, slots), constants,
               dimensions=(batch, length, row_stride))
    return output


def paged_prefill_conv(x, history, taps, warm, *, update=True):
    """Run four-tap depthwise conv + SiLU directly on [L, 8192] + [3, 8192] history without copying."""
    length = x.size(0)
    if x.ndim == 2 and _row_stride_ok(x, length):
        row_stride = x.stride(0)
    else:
        x = x.contiguous()
        row_stride = 8192
    if not taps.is_contiguous():
        taps = taps.contiguous()
    past = history if history.is_contiguous() else history.contiguous()
    output = x.new_empty((length, 8192))
    jobs = ((length + 15) // 16) * 16
    launch(_fused_paged_conv, min(56, jobs), (x, past, taps, output), (bool(warm), ), dimensions=(length, row_stride))
    if update:
        launch(_update_conv_history, 16, (x, past), (bool(warm), ), dimensions=(length, row_stride))
        if not history.is_contiguous():
            history.copy_(past)
    return output


def prefill_conv(values, weight, keep):
    x = values.transpose(1, 2).contiguous()
    if weight.shape == (4, 8192) and weight.dtype == torch.bfloat16 and x.dtype == torch.bfloat16:
        return prefill_conv_rows(x, weight, keep).transpose(1, 2)
    batch, length, width = x.shape
    output = x.new_empty((batch, keep, width))
    if batch * keep <= 4096:
        _project(x, weight, output)
    else:
        # Bound the four-tap workspace to 256 MiB while retaining the preceding three inputs.
        for b in range(batch):
            for start in range(0, keep, 4096):
                end = min(keep, start + 4096)
                source = length - keep + start
                _project(x[b:b + 1, max(0, source - 3):length - keep + end], weight, output[b:b + 1, start:end])
    return output.transpose(1, 2)
