# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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

from kernels import p6


@asc.jit
def _rotate(raw, angles, x, prod, cross, coeff, w, kw_local, norms, broadcast, q_heads: asc.ConstExpr[int] = 32):
    # Preserve the intermediate BF16 rounding between normalization and RoPE.
    # head_dim = 128, kv_heads = 8, q_heads = 32 (Qwen3-8B) or 16 (Qwen3-0.6B).
    q_width = q_heads * 128
    norm_heads = q_heads + 8
    qk_width = norm_heads * 128
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=qk_width)
    asc.cast(coeff, angles, asc.RoundMode.CAST_NONE, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(prod, x, x, count=qk_width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Stride in 32 B blocks: 16 blocks = 512 B = 128 fp32 (1 head); src1_rep_stride=0 broadcasts shared half-head.
    row_params = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16)
    same = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0)
    # 64 fp32 lanes = 1 repeat (half head_dim); dst_rep_stride=1 (1 fp32), src_rep_stride=16 blocks (1 head).
    asc.add(prod, prod, prod[64:], 64, norm_heads, row_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(norms, prod, mask=64, repeat_time=norm_heads, dst_rep_stride=1, src_blk_stride=1,
                         src_rep_stride=16)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(norms, norms, 1.0 / 128, count=norm_heads)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Qwen3 RMSNorm epsilon = 1e-6; prod[64:] holds 1.0 numerators separate from sqrt at prod[0:].
    asc.adds(norms, norms, 1e-6, count=norm_heads)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(prod, norms, count=norm_heads)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(prod[64:], 1.0, count=norm_heads)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(norms, prod[64:], prod, count=norm_heads)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Brcb broadcasts 8 fp32 scalars/repeat (norm_heads//8 = 5 for 40 heads, 3 for 24 heads); 1 block/head.
    asc.brcb(broadcast, norms, norm_heads // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for half_index in asc.static_range(2):
        # BinaryRepeatParams(1, 1, 0, 16, 16, 1): repeat 32 B broadcast block across head, step 1 block per head.
        asc.mul(x[half_index * 64:], x[half_index * 64:], broadcast, 64, norm_heads,
                asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(x[half_index * 64:], x[half_index * 64:], w[half_index * 64:], 64, q_heads, same)
        asc.mul(x[q_width + half_index * 64:], x[q_width + half_index * 64:], kw_local[half_index * 64:], 64, 8, same)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=qk_width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=qk_width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # RoPE half-rotation: coeff[0..64) = cos, coeff[64..128) = sin; (x0*cos - x1*sin, x1*cos + x0*sin).
    asc.mul(prod, x, coeff, 64, norm_heads, same)
    asc.mul(prod[64:], x[64:], coeff, 64, norm_heads, same)
    asc.mul(cross, x[64:], coeff[64:], 64, norm_heads, same)
    asc.mul(cross[64:], x, coeff[64:], 64, norm_heads, same)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(x, prod, cross, 64, norm_heads, row_params)
    asc.add(x[64:], prod[64:], cross[64:], 64, norm_heads, row_params)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=qk_width)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prepare_rows(packed: asc.GlobalAddress, output: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress,
                 qw: asc.GlobalAddress, kw: asc.GlobalAddress, table: asc.GlobalAddress, positions: asc.GlobalAddress,
                 slots: asc.GlobalAddress, dense_k: asc.GlobalAddress, dense_v: asc.GlobalAddress,
                 destinations: asc.GlobalAddress, rows_per_request: int, dense: asc.ConstExpr[bool],
                 nz: asc.ConstExpr[bool], query_only: asc.ConstExpr[bool], ragged: asc.ConstExpr[bool] = False,
                 q_heads: asc.ConstExpr[int] = 32):
    # head_dim = 128, kv_heads = 8; V adds 8 * 128 = 1024 elements (max packed_width = 48 * 128 = 6144).
    q_width = q_heads * 128
    norm_heads = q_heads + 8
    qk_width = norm_heads * 128
    packed_width = qk_width + 1024
    row = asc.get_block_idx()
    src, dst, qs, ks, trig, pos, slot = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                         asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    pos.set_global_buffer(positions)
    slot.set_global_buffer(slots)
    trig.set_global_buffer(table + pos.get_value(row) * 128)
    qs.set_global_buffer(qw)
    ks.set_global_buffer(kw)
    src.set_global_buffer(packed + row * packed_width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (81920 B = 80 KiB; 77824 B used, 4096 B headroom):
    # bf16 raw[0..6144) QKV, [6144..6272) qw, [6272..6400) kw, [6400..6528) cos/sin, [6528..6656) pad (= 13312 B);
    # fp32[3328..19456): x/prod/cross (3x5120 = 40*128), coeff/w/kw_local (3x128), norms(64), broadcast(320 = 40*8).
    pipe.init_buffer(buf, 81920)
    # Fixed UB offsets leave room for 32 Q heads. Only live Q/K lanes participate.
    raw = buf.get(src.dtype)
    x = buf.get(asc.float32)[3328:]
    prod = x[5120:]
    cross = prod[5120:]
    coeff = cross[5120:]
    w = coeff[128:]
    kw_local = w[128:]
    norms = kw_local[128:]
    broadcast = norms[64:]
    asc.data_copy(raw, src, count=packed_width)
    asc.data_copy(raw[6144:], qs, count=128)
    asc.data_copy(raw[6272:], ks, count=128)
    asc.data_copy(raw[6400:], trig, count=128)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(kw_local, raw[6272:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(w, raw[6144:], asc.RoundMode.CAST_NONE, count=128)
    _rotate(raw, raw[6400:], x, prod, cross, coeff, w, kw_local, norms, broadcast, q_heads)
    # Sync V -> MTE3 on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if not dense and not ragged:
        dst.set_global_buffer(output + row * q_width)
        asc.data_copy(dst, raw, count=q_width)
    # Negative slot skips KV cache writes (padding sentinel).
    if slot.get_value(row) >= 0:
        physical = slot.get_value(row)
        if nz:
            # [page, head, channel/16, token, 16]. All 64 channel blocks
            # of a token have the same stride, including across head boundaries.
            # page_size = 128, 131072 = 8 * 8 * 128 * 16 bf16/page, 16 bf16/block.
            # DataCopyParams(64 = 8 heads * 8 C0-stripes, 1 block, src_stride=0, dst_stride=127 = 128-1 blocks).
            offset = physical // 128 * 131072 + physical % 128 * 16
            dst.set_global_buffer(key + offset)
            asc.data_copy(dst, raw[q_width:], asc.DataCopyParams(64, 1, 0, 127))
            dst.set_global_buffer(value + offset)
            asc.data_copy(dst, raw[qk_width:], asc.DataCopyParams(64, 1, 0, 127))
        else:
            # Token-major KV stride: 8 kv_heads * 128 head_dim = 1024 bf16/token.
            dst.set_global_buffer(key + physical * 1024)
            asc.data_copy(dst, raw[q_width:], count=1024)
            dst.set_global_buffer(value + physical * 1024)
            asc.data_copy(dst, raw[qk_width:], count=1024)

    if ragged:
        # Ragged descriptor: 4 int32/row [q_tok_off, kv_tok_off, q_head_stride, kv_head_stride]; q_tok_off < 0 skips.
        layout = asc.GlobalTensor()
        layout.set_global_buffer(destinations + row * 4)
        qoffset = layout.get_value(0)
        if qoffset >= 0:
            qdst, kdst, vdst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
            koff = layout.get_value(1) * 128
            qdst.set_global_buffer(output + qoffset * 128)
            kdst.set_global_buffer(dense_k + koff)
            vdst.set_global_buffer(dense_v + koff)
            # 128 bf16 = 8 blocks (32 B) per head; dst_stride = (head_stride_tokens - 1) * 8 blocks.
            asc.data_copy(qdst, raw, asc.DataCopyParams(q_heads, 8, 0, (layout.get_value(2) - 1) * 8))
            kv_params = asc.DataCopyParams(8, 8, 0, (layout.get_value(3) - 1) * 8)
            asc.data_copy(kdst, raw[q_width:], kv_params)
            asc.data_copy(vdst, raw[qk_width:], kv_params)
    if dense:
        request = row // rows_per_request
        local = row % rows_per_request
        qdst, kdst, vdst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        qdst.set_global_buffer(output + (request * q_heads * rows_per_request + local) * 128)
        # 128 bf16 = 8 blocks/head; gap skips remaining rows_per_request - 1 tokens between heads.
        gap = (rows_per_request - 1) * 8
        asc.data_copy(qdst, raw, asc.DataCopyParams(q_heads, 8, 0, gap))
        if not query_only:
            kdst.set_global_buffer(dense_k + (request * 8 * rows_per_request + local) * 128)
            vdst.set_global_buffer(dense_v + (request * 8 * rows_per_request + local) * 128)
            asc.data_copy(kdst, raw[q_width:], asc.DataCopyParams(8, 8, 0, gap))
            asc.data_copy(vdst, raw[qk_width:], asc.DataCopyParams(8, 8, 0, gap))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prepare_group(packed: asc.GlobalAddress, output: asc.GlobalAddress, key: asc.GlobalAddress,
                  value: asc.GlobalAddress, qw: asc.GlobalAddress, kw: asc.GlobalAddress, table: asc.GlobalAddress,
                  positions: asc.GlobalAddress, slots: asc.GlobalAddress, dense_k: asc.GlobalAddress,
                  dense_v: asc.GlobalAddress, length: int, group: asc.ConstExpr[int], dense: asc.ConstExpr[bool],
                  query_only: asc.ConstExpr[bool]):
    first = asc.get_block_idx() * group
    src, dst, qs, ks, trig, pos, slot = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                         asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    src.set_global_buffer(packed + first * 6144)
    pos.set_global_buffer(positions + first)
    slot.set_global_buffer(slots + first)
    qs.set_global_buffer(qw)
    ks.set_global_buffer(kw)
    trig.set_global_buffer(table)
    # Raw rows, two weights, per-token angles, common FP32 scratch, then
    # dense heads and NZ stripes. Peak at group=4 is 180736 bytes.
    # 6144 = (32 Q + 8 K + 8 V) * 128; meta + 256 (qw+kw) + group*128 (angles) bf16 precedes FP32 scratch.
    # 32256 bf16 = 16128 fp32 (64512 B): x/prod/cross (3x5120), coeff/w/kw (3x128), norms(64), broadcast(320).
    # group*8192 bf16 = heads (group*6144) + NZ stripes (group*2048 = K+V); 122880 B at group=2, 180736 B at group=4.
    meta = group * 6144
    offset = meta + 256 + group * 128
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, (offset + 32256 + group * 8192) * 2)
    raw = buf.get(asc.bfloat16)
    x = buf.get(asc.float32)[offset // 2:]
    prod, cross, coeff = x[5120:], x[10240:], x[15360:]
    w, kw_local, norms, broadcast = coeff[128:], coeff[256:], coeff[384:], coeff[448:]
    heads = raw[offset + 32256:]
    stripes = heads[group * 6144:]
    asc.data_copy(raw, src, count=meta)
    asc.data_copy(raw[meta:], qs, count=128)
    asc.data_copy(raw[meta + 128:], ks, count=128)
    for lane in asc.static_range(group):
        asc.data_copy(raw[meta + 256 + lane * 128:], trig[pos.get_value(lane) * 128:], count=128)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(w, raw[meta:], asc.RoundMode.CAST_NONE, count=128)
    asc.cast(kw_local, raw[meta + 128:], asc.RoundMode.CAST_NONE, count=128)
    # Require all `group` slots to be contiguous inside a single 128-token NZ page for coalesced KV stores.
    physical = slot.get_value(0)
    contiguous = first - first + 1
    if physical < 0 or physical % 128 > 128 - group:
        contiguous = first - first
    for lane in asc.static_range(1, group):
        if slot.get_value(lane) != physical + lane:
            contiguous = first - first
    for lane in asc.static_range(group):
        token = raw[lane * 6144:]
        _rotate(token, raw[meta + 256 + lane * 128:], x, prod, cross, coeff, w, kw_local, norms, broadcast)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if dense:
            # Transpose token [heads, 128] -> head-major [heads, group, 128] (8 blocks/head, 32 Q or 48 QKV heads).
            order = asc.CopyRepeatParams(dst_stride=1, src_stride=1, dst_repeat_size=8 * group, src_repeat_size=8)
            asc.copy(heads[lane * 128:].reinterpret_cast(asc.float16), token.reinterpret_cast(asc.float16), 128,
                     32 if query_only else 48, order)
        if contiguous:
            # Transpose K+V at token[4096:] (32*128) -> NZ [128 C0-stripes, group, 16]; 16 repeats = 8 K + 8 V heads.
            order_nz = asc.CopyRepeatParams(dst_stride=group, src_stride=1, dst_repeat_size=8 * group,
                                            src_repeat_size=8)
            asc.copy(stripes[lane * 16:].reinterpret_cast(asc.float16), token[4096:].reinterpret_cast(asc.float16), 128,
                     16, order_nz)
    # Sync V -> MTE3 on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if dense:
        request, local = first // length, first % length
        # Dense head-major stores: Q (32 heads), K at group*4096 (8 heads), V at group*5120 (8 heads); 8 blocks/head.
        dst.set_global_buffer(output + (request * 32 * length + local) * 128)
        gap = (length - group) * 8
        asc.data_copy(dst, heads, asc.DataCopyParams(32, group * 8, 0, gap))
        if not query_only:
            dense_base = (request * 8 * length + local) * 128
            dst.set_global_buffer(dense_k + dense_base)
            asc.data_copy(dst, heads[group * 4096:], asc.DataCopyParams(8, group * 8, 0, gap))
            dst.set_global_buffer(dense_v + dense_base)
            asc.data_copy(dst, heads[group * 5120:], asc.DataCopyParams(8, group * 8, 0, gap))
    else:
        # Non-dense Q store: 4096/16 = 256 blocks Q, src_stride = 2048/16 = 128 blocks to skip K+V.
        dst.set_global_buffer(output + first * 4096)
        asc.data_copy(dst, raw, asc.DataCopyParams(group, 256, 128, 0))
    if contiguous:
        # Coalesced NZ page store: 131072 bf16/page, 64 stripes x group blocks, dst_stride = 128 - group blocks.
        base = physical // 128 * 131072 + physical % 128 * 16
        dst.set_global_buffer(key + base)
        asc.data_copy(dst, stripes, asc.DataCopyParams(64, group, 0, 128 - group))
        dst.set_global_buffer(value + base)
        asc.data_copy(dst, stripes[group * 1024:], asc.DataCopyParams(64, group, 0, 128 - group))
    else:
        for lane in asc.static_range(group):
            loc = slot.get_value(lane)
            if loc >= 0:
                # Per-token NZ page store: K at 4096, V at 5120; 64 stripes x 1 block, dst_stride = 127 blocks.
                single_base = loc // 128 * 131072 + loc % 128 * 16
                dst.set_global_buffer(key + single_base)
                asc.data_copy(dst, raw[lane * 6144 + 4096:], asc.DataCopyParams(64, 1, 0, 127))
                dst.set_global_buffer(value + single_base)
                asc.data_copy(dst, raw[lane * 6144 + 5120:], asc.DataCopyParams(64, 1, 0, 127))


def prepare_qkv(packed, q_weight, k_weight, table, positions, slots, key, value, dense_rows=0, *, query_only=False,
                query_out=None, gqa_ratio=4):
    """Write scheduler-owned token-major pages or Cube-native 128-token NZ pages.

    The caller supplies in-range positions and physical slots. Negative slots skip KV writes.
    Each BF16 rotary table row stores 64 cosines followed by 64 sines.
    """
    # gqa_ratio: 2 (Qwen3-0.6B: 16 Q / 8 KV), 4 (Qwen3-8B: 32 Q / 8 KV); 16 = 8 K + 8 V heads, head_dim = 128.
    if gqa_ratio not in (2, 4):
        raise ValueError("Expected two or four Q heads per KV head")
    q_heads = gqa_ratio * 8
    if packed.ndim != 2 or packed.shape[1] != (q_heads + 16) * 128 or q_weight.shape != (128, ) or k_weight.shape != (
            128, ):
        raise ValueError("Expected packed Qwen3 projections and per-head norm weights")
    # NZ KV page shape: [num_pages, kv_heads=8, head_dim/16=8, page_size=128, C0=16].
    nz = key.shape[1:] == (8, 8, 128, 16)
    token_major = key.ndim == 4 and key.shape[-2:] == (8, 128)
    if table.ndim != 2 or table.shape[-1] != 128 or not (nz or token_major) or key.shape != value.shape:
        raise ValueError("Invalid rotary table or KV cache layout")
    rows = packed.shape[0]
    if query_out is not None and (not dense_rows or not query_only or query_out.device != packed.device
                                  or query_out.dtype != torch.bfloat16 or not query_out.is_contiguous()
                                  or query_out.shape != (rows // dense_rows * q_heads, dense_rows, 128)):
        raise ValueError("Expected a contiguous head-major BF16 query buffer for dense query-only preparation")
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
    grouped = p6.QKV and gqa_ratio == 4 and nz and 64 <= rows <= 8192 and rows % 16 == 0
    if dense_rows:
        if rows % dense_rows or dense_rows < 64 or dense_rows % 64 or dense_rows > 8192:
            raise ValueError("Dense prefill needs equal, 64-aligned request lengths up to 8192")
        batch = rows // dense_rows
        qh = query_out
        if qh is None:
            qh = packed.new_empty((batch * q_heads, dense_rows, 128), dtype=torch.bfloat16)
        if not query_only:
            kh = packed.new_empty((batch * 8, dense_rows, 128), dtype=torch.bfloat16)
            vh = torch.empty_like(kh)
        # Grouped dense path packs 4 rows/block; fallback chunks batches to max grid blockDim (65535).
        if grouped:
            prepare_group[rows // 4, stream](packed, qh, key, value, q_weight, k_weight, table, positions, slots,
                                             key if query_only else kh, value if query_only else vh, dense_rows, 4,
                                             True, query_only)
            return qh if query_only else (qh, kh, vh)
        group = 65535 // dense_rows
        for first in range(0, batch, group):
            last = min(batch, first + group)
            chunk = slice(first * dense_rows, last * dense_rows)
            prepare_rows[(last - first) * dense_rows,
                         stream](packed[chunk], qh[first * q_heads:], key, value, q_weight, k_weight, table,
                                 positions[chunk], slots[chunk], key if query_only else kh[first * 8:],
                                 value if query_only else vh[first * 8:], slots, dense_rows, True, nz, query_only,
                                 False, q_heads)
        return qh if query_only else (qh, kh, vh)
    output = packed.new_empty((rows, q_heads, 128))
    # Grouped non-dense path packs 2 rows/block; fallback chunks rows to max grid blockDim (65535).
    if grouped:
        prepare_group[rows // 2, stream](packed, output, key, value, q_weight, k_weight, table, positions, slots, key,
                                         value, 0, 2, False, False)
        return output
    for start in range(0, rows, 65535):
        part = packed[start:start + 65535]
        prepare_rows[part.shape[0],
                     stream](part, output[start:], key, value, q_weight, k_weight, table, positions[start:],
                             slots[start:], key, value, slots, 0, False, nz, False, False, q_heads)
    return output
