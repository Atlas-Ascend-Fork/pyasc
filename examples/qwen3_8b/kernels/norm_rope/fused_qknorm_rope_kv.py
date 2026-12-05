# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3 packed QKV to rotated Q and slot-addressed paged KV in one launch."""

import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prepare_rows(packed: asc.GlobalAddress, output: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress,
                 qw: asc.GlobalAddress, kw: asc.GlobalAddress, table: asc.GlobalAddress, positions: asc.GlobalAddress,
                 slots: asc.GlobalAddress, dense_k: asc.GlobalAddress, dense_v: asc.GlobalAddress,
                 rows_per_request: int, dense: asc.ConstExpr[bool], nz: asc.ConstExpr[bool],
                 query_only: asc.ConstExpr[bool] = False):
    row = asc.get_block_idx()
    src, dst, qs, ks, trig, pos, slot = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                         asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    pos.set_global_buffer(positions)
    slot.set_global_buffer(slots)
    trig.set_global_buffer(table + pos.get_value(row) * 128)
    qs.set_global_buffer(qw)
    ks.set_global_buffer(kw)
    src.set_global_buffer(packed + row * 6144)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 81920)
    raw = buf.get(src.dtype)
    x = buf.get(asc.float32)[3328:]
    prod = x[5120:]
    cross = prod[5120:]
    coeff = cross[5120:]
    w = coeff[128:]
    kw_local = w[128:]
    norms = kw_local[128:]
    broadcast = norms[64:]
    asc.data_copy(raw, src, count=6144)
    asc.data_copy(raw[6144:], qs, count=128)
    asc.data_copy(raw[6272:], ks, count=128)
    asc.data_copy(raw[6400:], trig, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=5120)
    asc.cast(kw_local, raw[6272:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(w, raw[6144:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(coeff, raw[6400:], asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(prod, x, x, count=5120)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    row_params = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16)
    same = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0)
    asc.add(prod, prod, prod[64:], 64, 40, row_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(norms, prod, mask=64, repeat_time=40, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=16)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(norms, norms, 1.0 / 128, count=40)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(norms, norms, 1e-6, count=40)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.rsqrt(norms, norms, count=40)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(broadcast, norms, 40 // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for half in asc.static_range(2):
        asc.mul(x[half * 64:], x[half * 64:], broadcast, 64, 40, asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x[half * 64:], x[half * 64:], w[half * 64:], 64, 32, same)
        asc.mul(x[4096 + half * 64:], x[4096 + half * 64:], kw_local[half * 64:], 64, 8, same)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=5120)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=5120)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(prod, x, coeff, 64, 40, same)
    asc.mul(prod[64:], x[64:], coeff, 64, 40, same)
    asc.mul(cross, x[64:], coeff[64:], 64, 40, same)
    asc.mul(cross[64:], x, coeff[64:], 64, 40, same)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(x, prod, cross, 64, 40, row_params)
    asc.add(x[64:], prod[64:], cross[64:], 64, 40, row_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=5120)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if not dense:
        dst.set_global_buffer(output + row * 4096)
        asc.data_copy(dst, raw, count=4096)
    if slot.get_value(row) >= 0:
        physical = slot.get_value(row)
        if nz:
            # [page, head, channel/16, token, 16]. All 64 channel blocks
            # of a token have the same stride, including across head boundaries.
            offset = physical // 128 * 131072 + physical % 128 * 16
            dst.set_global_buffer(key + offset)
            asc.data_copy(dst, raw[4096:], asc.DataCopyParams(64, 1, 0, 127))
            dst.set_global_buffer(value + offset)
            asc.data_copy(dst, raw[5120:], asc.DataCopyParams(64, 1, 0, 127))
        else:
            dst.set_global_buffer(key + physical * 1024)
            asc.data_copy(dst, raw[4096:], count=1024)
            dst.set_global_buffer(value + physical * 1024)
            asc.data_copy(dst, raw[5120:], count=1024)

    if dense:
        # The cache keeps BF16 values. Pack the same rounded heads in FP16 for
        # the prefill Cube before this row leaves UB.
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        half = raw.reinterpret_cast(asc.float16)
        count = 4096 if query_only else 6144
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(half, x, asc.RoundMode.CAST_RINT, count=count)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        request = row // rows_per_request
        local = row % rows_per_request
        qdst, kdst, vdst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        qdst.set_global_buffer(output + (request * 32 * rows_per_request + local) * 128)
        gap = (rows_per_request - 1) * 8
        asc.data_copy(qdst, half, asc.DataCopyParams(32, 8, 0, gap))
        if not query_only:
            kdst.set_global_buffer(dense_k + (request * 8 * rows_per_request + local) * 128)
            vdst.set_global_buffer(dense_v + (request * 8 * rows_per_request + local) * 128)
            asc.data_copy(kdst, half[4096:], asc.DataCopyParams(8, 8, 0, gap))
            asc.data_copy(vdst, half[5120:], asc.DataCopyParams(8, 8, 0, gap))


def prepare_qkv(packed, q_weight, k_weight, table, positions, slots, key, value, dense_rows=0, *, query_only=False):
    """Write scheduler-owned token-major pages or Cube-native 128-token NZ pages.

    The caller supplies in-range positions and physical slots. Negative slots skip KV writes.
    Each BF16 rotary table row stores 64 cosines followed by 64 sines.
    """
    if packed.ndim != 2 or packed.shape[1] != 6144 or q_weight.shape != (128, ) or k_weight.shape != (128, ):
        raise ValueError("Expected packed Qwen3-8B projections and per-head norm weights")
    nz = key.shape[1:] == (8, 8, 128, 16)
    token_major = key.ndim == 4 and key.shape[-2:] == (8, 128)
    if table.ndim != 2 or table.shape[-1] != 128 or not (nz or token_major) or key.shape != value.shape:
        raise ValueError("Invalid rotary table or KV cache layout")
    rows = packed.shape[0]
    if slots.shape != (rows, ) or positions.shape != slots.shape:
        raise ValueError("Expected one position and one slot per token")
    if any(t.dtype != torch.bfloat16 for t in (packed, q_weight, k_weight, table, key, value)):
        raise ValueError("Expected BF16 activations, weights, table and KV")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (positions, slots)):
        raise ValueError("Expected integer positions and slots")
    if packed.device.type != "npu" or any(t.device != packed.device or not t.is_contiguous()
                                          for t in (packed, q_weight, k_weight, table, positions, slots, key, value)):
        raise ValueError("Expected contiguous tensors on the same NPU")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if dense_rows:
        if rows % dense_rows or dense_rows < 64 or dense_rows % 64 or dense_rows > 8192:
            raise ValueError("Dense prefill needs equal, 64-aligned request lengths up to 8192")
        batch = rows // dense_rows
        qh = packed.new_empty((batch * 32, dense_rows, 128), dtype=torch.float16)
        if not query_only:
            kh = packed.new_empty((batch * 8, dense_rows, 128), dtype=torch.float16)
            vh = torch.empty_like(kh)
        group = 65535 // dense_rows
        for first in range(0, batch, group):
            last = min(batch, first + group)
            chunk = slice(first * dense_rows, last * dense_rows)
            prepare_rows[(last - first) * dense_rows,
                         stream](packed[chunk], qh[first * 32:], key, value, q_weight, k_weight, table,
                                 positions[chunk], slots[chunk], key if query_only else kh[first * 8:],
                                 value if query_only else vh[first * 8:], dense_rows, True, nz, query_only)
        return qh if query_only else (qh, kh, vh)
    output = packed.new_empty((rows, 32, 128))
    for start in range(0, rows, 65535):
        part = packed[start:start + 65535]
        prepare_rows[part.shape[0], stream](part, output[start:], key, value, q_weight, k_weight, table,
                                            positions[start:], slots[start:], key, value, 0, False, nz)
    return output
