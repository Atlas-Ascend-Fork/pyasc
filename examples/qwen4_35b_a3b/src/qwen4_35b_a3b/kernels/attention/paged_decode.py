# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Zero-copy paged QSA decode kernels using direct Cube L1/L0/MMAD/Fixpipe operations."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from .qsa_softmax import masked_softmax
from .rotary import _rotate_head_math
from .paged_rows import cache_address


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _gather_decode_starts(ends: asc.GlobalAddress, mapping: asc.GlobalAddress, starts_out: asc.GlobalAddress,
                          lengths_out: asc.GlobalAddress, comp_out: asc.GlobalAddress, batch: int):
    first = asc.get_block_idx() * 32
    rows = (batch - first).min(32)
    e_g, m_g, s_g, l_g, c_g = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                               asc.GlobalTensor())
    e_g.set_global_buffer(ends)
    m_g.set_global_buffer(mapping)
    s_g.set_global_buffer(starts_out + first)
    l_g.set_global_buffer(lengths_out + first)
    c_g.set_global_buffer(comp_out + first)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (384 B): three 32-element int32 vectors for starts, lengths, and compressed group counts (ln // 4).
    pipe.init_buffer(buf, 384)
    s_ub = buf.get(asc.int32)
    l_ub = s_ub[32:]
    c_ub = l_ub[32:]
    for i in asc.range(rows):
        slot = m_g.get_value(first + i).cast(asc.int32)
        st = e_g.get_value(slot).cast(asc.int32)
        ln = st + 1
        s_ub.set_value(i, st)
        l_ub.set_value(i, ln)
        c_ub.set_value(i, ln // 4)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    nbytes = rows * 4
    asc.data_copy_pad(s_g, s_ub, asc.DataCopyExtParams(1, nbytes, 0, 0, 0))
    asc.data_copy_pad(l_g, l_ub, asc.DataCopyExtParams(1, nbytes, 0, 0, 0))
    asc.data_copy_pad(c_g, c_ub, asc.DataCopyExtParams(1, nbytes, 0, 0, 0))


def gather_decode_starts(ends, mapping, batch):
    starts_t = ends.new_empty((batch, ), dtype=torch.int32)
    lengths_t = ends.new_empty((batch, ), dtype=torch.int32)
    comp_t = ends.new_empty((batch, ), dtype=torch.int32)
    launch(_gather_decode_starts, (batch + 31) // 32, (ends, mapping, starts_t, lengths_t, comp_t), (),
           dimensions=(batch, ))
    return starts_t, lengths_t, comp_t


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _update_decode_index(
    ring: asc.GlobalAddress,
    pc: asc.GlobalAddress,
    bank: asc.GlobalAddress,
    raw_pages: asc.GlobalAddress,
    comp_pages: asc.GlobalAddress,
    ik: asc.GlobalAddress,
    axes: asc.GlobalAddress,
    freq: asc.GlobalAddress,
    scale: asc.GlobalAddress,
    starts: asc.GlobalAddress,
    start_scalar: int,
    start_pitch: int,
    raw_table_pitch: int,
    comp_table_pitch: int,
    ik_pitch: int,
    axis_pitch: int,
    token_pitch: int,
    ring_rows: asc.ConstExpr[int],
    ring_page_stride: asc.ConstExpr[int],
    ring_row_stride: asc.ConstExpr[int],
    pc_page_stride: asc.ConstExpr[int],
    pc_row_stride: asc.ConstExpr[int],
    bank_page_size: asc.ConstExpr[int],
    bank_page_stride: asc.ConstExpr[int],
    bank_row_stride: asc.ConstExpr[int],
    has_pc: asc.ConstExpr[bool],
    multi: asc.ConstExpr[bool],
    varlen: asc.ConstExpr[bool],
    eps: asc.ConstExpr[float],
):
    req = asc.get_block_idx()
    start = start_scalar
    if varlen:
        st_g = asc.GlobalTensor()
        st_g.set_global_buffer(starts)
        start = st_g.get_value(req * start_pitch).cast(asc.int32)
    pending = start % 4
    # The eight-row speculative ring retains the preceding group on rollback.
    ring_pos = start % ring_rows
    group_base = ring_pos - pending
    rtab_g = asc.GlobalTensor()
    rtab_g.set_global_buffer(raw_pages + req * raw_table_pitch)
    raw_page = rtab_g.get_value(0).cast(asc.int32)
    # Split large page_stride into 16 parts so raw_page * (stride // 16) stays within signed int32 range.
    r_addr = ring
    for _ in asc.static_range(16):
        r_addr = r_addr + raw_page * (ring_page_stride // 16)
    r_addr = r_addr + raw_page * (ring_page_stride % 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16384 B):
    #   [0..12288)     fp32 x_fp32 (3072 fp32 scratch for _rotate_head_math)
    #   [12288..12800) fp32 learned (128-dim index K RMSNorm scale)
    #   [12800..13824) bf16 pool16 (4 x 128 raw index keys in current 4-token group, at 6400 bf16)
    #   [13824..14080) bf16 raw_out (128-dim pooled & rotated output key)
    #   [14080..14976) bf16 cosb/sinb/t1/t2 (64 each) + freq_ub (up to 3 MRoPE axes x 64)
    #   [14976..15040) i64  pos_ub (at 1872 i64: [0..3) write, [4..7) read 3-axis 24B positions)
    pipe.init_buffer(buf, 16384)
    x_fp32 = buf.get(asc.float32)
    learned = x_fp32[3072:]
    pool16 = buf.get(asc.bfloat16)[6400:]
    raw_out = pool16[512:]
    cosb = raw_out[128:]
    sinb = cosb[64:]
    t1 = sinb[64:]
    t2 = t1[64:]
    freq_ub = t2[64:]
    pos_ub = buf.get(asc.int64)[1872:]
    ik_g, ring_g = asc.GlobalTensor(), asc.GlobalTensor()
    ik_g.set_global_buffer(ik + req * ik_pitch)
    ring_g.set_global_buffer(r_addr + ring_pos * ring_row_stride)
    asc.data_copy(pool16[384:], ik_g, count=128)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    if ring_rows == 4 or start >= 0:
        asc.data_copy(ring_g, pool16[384:], count=128)
    pc_addr = pc
    if has_pc:
        for _ in asc.static_range(16):
            pc_addr = pc_addr + raw_page * (pc_page_stride // 16)
        pc_addr = pc_addr + raw_page * (pc_page_stride % 16)
        if pending < 3 and (ring_rows == 4 or start >= 0):
            ax_g, pc_g = asc.GlobalTensor(), asc.GlobalTensor()
            ax_g.set_global_buffer(axes + req * token_pitch)
            if multi:
                for a in asc.static_range(3):
                    pos_ub.set_value(a, ax_g.get_value(a * axis_pitch).cast(asc.int64))
            else:
                v0 = ax_g.get_value(0).cast(asc.int64)
                for a in asc.static_range(3):
                    pos_ub.set_value(a, v0)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            pc_g.set_global_buffer(pc_addr + ring_pos * pc_row_stride)
            asc.data_copy_pad(pc_g, pos_ub, asc.DataCopyExtParams(1, 24, 0, 0, 0))
    if pending == 3 and (ring_rows == 4 or start >= 0):
        r0_g, r1_g, r2_g, sc_g, fr_g = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                        asc.GlobalTensor())
        r_addr = r_addr + group_base * ring_row_stride
        r0_g.set_global_buffer(r_addr)
        r1_g.set_global_buffer(r_addr + ring_row_stride)
        r2_g.set_global_buffer(r_addr + 2 * ring_row_stride)
        sc_g.set_global_buffer(scale)
        fr_g.set_global_buffer(freq)
        asc.data_copy(pool16[0:], r0_g, count=128)
        asc.data_copy(pool16[128:], r1_g, count=128)
        asc.data_copy(pool16[256:], r2_g, count=128)
        asc.data_copy(learned, sc_g, count=128)
        if has_pc:
            pc0_g = asc.GlobalTensor()
            pc0_g.set_global_buffer(pc_addr + group_base * pc_row_stride)
            asc.data_copy_pad(pos_ub[4:], pc0_g, asc.DataCopyExtParams(1, 24, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int64))
            asc.set_flag(asc.HardEvent.MTE2_S, 1)
            asc.wait_flag(asc.HardEvent.MTE2_S, 1)
            for a in asc.static_range(3):
                idx_pos = pos_ub.get_value(4 + a).cast(asc.int32)
                asc.data_copy(freq_ub[a * 64:], fr_g[idx_pos * 64:], count=64)
        else:
            idx_pos = start - 3
            asc.data_copy(freq_ub, fr_g[idx_pos * 64:], count=64)
        asc.set_flag(asc.HardEvent.MTE2_S, 2)
        asc.wait_flag(asc.HardEvent.MTE2_S, 2)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        for lane in asc.range(32):
            sel_ax = lane % 3 if has_pc else 0
            c_val = freq_ub.get_value(sel_ax * 64 + lane)
            s_val = freq_ub.get_value(sel_ax * 64 + 32 + lane)
            for half in asc.static_range(2):
                cosb.set_value(half * 32 + lane, c_val)
                sinb.set_value(half * 32 + lane, s_val)
        asc.set_flag(asc.HardEvent.S_V, 0)
        asc.wait_flag(asc.HardEvent.S_V, 0)
        _rotate_head_math(raw_out, cosb, sinb, pool16, learned, raw_out, t1, t2, x_fp32, True, eps, 128, 1, False,
                          False)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        comp_pos = start // 4
        ctab_g, bank_g = asc.GlobalTensor(), asc.GlobalTensor()
        ctab_g.set_global_buffer(comp_pages + req * comp_table_pitch)
        comp_page = ctab_g.get_value(comp_pos // bank_page_size).cast(asc.int32)
        b_addr = bank
        for _ in asc.static_range(16):
            b_addr = b_addr + comp_page * (bank_page_stride // 16)
        b_addr = b_addr + comp_page * (bank_page_stride % 16)
        bank_g.set_global_buffer(b_addr + (comp_pos % bank_page_size) * bank_row_stride)
        asc.data_copy(bank_g, raw_out, count=128)


def update_decode_index_cache(idx, raw_pages, comp_pages, starts, ik, axes):
    """Fused single-launch decode index cache update for uniform or variable-length batches."""
    ring = idx.raw_key_cache.key_cache
    pc = idx.raw_key_cache.rope_position_cache
    bank = idx.compressed_key_cache.kv_cache
    freq = idx.rotary_emb.pyasc_frequencies
    scale = idx.k_layernorm.pyasc_scale
    batch = len(ik)
    if (ring.size(1) < 4 or ring.dtype != torch.bfloat16 or bank.dtype != torch.bfloat16
            or ring.shape[2:].numel() != 128 or bank.shape[2:].numel() != 128 or not ring[0, 0].is_contiguous()
            or not bank[0, 0].is_contiguous()
            or (pc is not None and (pc.dtype != torch.int64 or pc.shape[2:].numel() != 3))):
        return False
    varlen = isinstance(starts, torch.Tensor)
    starts_t = starts if varlen else raw_pages
    start_s = 0 if varlen else int(starts)
    has_pc = pc is not None
    pc_t = pc if has_pc else ring
    multi = axes.size(0) == 3 and axes.stride(0) != 0
    ik_c = ik if ik.stride(-1) == 1 else ik.contiguous()
    launch(
        _update_decode_index,
        batch,
        (ring, pc_t, bank, raw_pages, comp_pages, ik_c, axes, freq, scale, starts_t),
        (ring.size(1), ring.stride(0), ring.stride(1), pc_t.stride(0) if has_pc else 0, pc_t.stride(1) if has_pc else 0,
         bank.size(1), bank.stride(0), bank.stride(1), has_pc, multi, varlen, idx.k_layernorm.variance_epsilon),
        dimensions=(start_s, starts_t.stride(0), raw_pages.stride(0), comp_pages.stride(0), ik_c.stride(0),
                    axes.stride(0), axes.stride(1)),
    )
    return True


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _append_kv(kc: asc.GlobalAddress, vc: asc.GlobalAddress, pages: asc.GlobalAddress, k: asc.GlobalAddress,
               v: asc.GlobalAddress, starts: asc.GlobalAddress, start_scalar: int, page_rows: asc.ConstExpr[int],
               page_pitch: asc.ConstExpr[int], time_pitch: asc.ConstExpr[int], table_pitch: asc.ConstExpr[int],
               k_pitch: asc.ConstExpr[int], v_pitch: asc.ConstExpr[int], varlen: asc.ConstExpr[bool]):
    job = asc.get_block_idx()
    req, head = job // 2, job % 2
    start = start_scalar
    if varlen:
        st = asc.GlobalTensor()
        st.set_global_buffer(starts)
        start = st.get_value(req)
    table = asc.GlobalTensor()
    table.set_global_buffer(pages + req * table_pitch)
    page = table.get_value(start // page_rows).cast(asc.int32)
    kp, vp = kc, vc
    for _ in asc.static_range(16):
        kp = kp + page * (page_pitch // 16)
        vp = vp + page * (page_pitch // 16)
    off = page * (page_pitch % 16) + (start % page_rows) * time_pitch + head * 256
    ks, vs, kd, vd = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ks.set_global_buffer(k + req * k_pitch + head * 256)
    vs.set_global_buffer(v + req * v_pitch + head * 256)
    kd.set_global_buffer(kp + off)
    vd.set_global_buffer(vp + off)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (1024 B): 256-dim K [0..256) and 256-dim V [256..512) in BF16 (2 KV heads per request).
    pipe.init_buffer(buf, 1024)
    raw = buf.get(asc.bfloat16)
    asc.data_copy(raw, ks, count=256)
    asc.data_copy(raw[256:], vs, count=256)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(kd, raw, count=256)
    asc.data_copy(vd, raw[256:], count=256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _decode_rotate_and_append(
    packed: asc.GlobalAddress,
    cos_ptr: asc.GlobalAddress,
    sin_ptr: asc.GlobalAddress,
    q_scale: asc.GlobalAddress,
    k_scale: asc.GlobalAddress,
    q_out: asc.GlobalAddress,
    kcache: asc.GlobalAddress,
    vcache: asc.GlobalAddress,
    kv_pages: asc.GlobalAddress,
    starts: asc.GlobalAddress,
    batch: int,
    start_scalar: int,
    packed_pitch: int,
    kv_table_pitch: int,
    page_rows: asc.ConstExpr[int],
    page_pitch: asc.ConstExpr[int],
    time_pitch: asc.ConstExpr[int],
    varlen: asc.ConstExpr[bool],
    eps: asc.ConstExpr[float],
):
    """Fused persistent decode Q/K RMSNorm+RoPE + direct paged K/V cache append."""
    # 18 heads per request: 16 Q heads [0..15] + 2 KV heads [16..17].
    total_jobs = batch * 18
    bid, bnum = asc.get_block_idx(), asc.get_block_num()

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (12288 B): x_fp32[0..1536) (6144 B), learned[1536..1792) (256 fp32 scale),
    # raw/vraw at bf16[3584..4096) (2 x 256 bf16), cosb/sinb/t1/t2 at bf16[4096..4352) (4 x 64 bf16 RoPE partial dim).
    pipe.init_buffer(buf, 12288)
    x_fp32 = buf.get(asc.float32)
    learned = x_fp32[1536:]
    raw = buf.get(asc.bfloat16)[3584:]
    vraw = raw[256:]
    cosb = vraw[256:]
    sinb = cosb[64:]
    t1 = sinb[64:]
    t2 = t1[64:]

    sg, cg, sng, scg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    og, vg, kd, vd = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    stg, table = asc.GlobalTensor(), asc.GlobalTensor()
    if varlen:
        stg.set_global_buffer(starts)

    for job in asc.range(bid, total_jobs, bnum):
        req = job // 18
        head = job % 18
        if job > bid:
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        cg.set_global_buffer(cos_ptr + req * 64)
        sng.set_global_buffer(sin_ptr + req * 64)
        asc.data_copy(cosb, cg, count=64)
        asc.data_copy(sinb, sng, count=64)

        if head < 16:
            sg.set_global_buffer(packed + req * packed_pitch + head * 512)
            scg.set_global_buffer(q_scale)
            asc.data_copy(raw, sg, count=256)
            asc.data_copy(learned, scg, count=256)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            _rotate_head_math(raw, cosb, sinb, raw, learned, raw, t1, t2, x_fp32, True, eps, 256, 0, False, False)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            og.set_global_buffer(q_out + (req * 16 + head) * 256)
            asc.data_copy(og, raw, count=256)
        else:
            # Packed QKV row layout: Q+gate (16 * 512 = 8192), K (2 * 256 at 8192), V (2 * 256 at 8704).
            kh = head - 16
            sg.set_global_buffer(packed + req * packed_pitch + 8192 + kh * 256)
            vg.set_global_buffer(packed + req * packed_pitch + 8704 + kh * 256)
            scg.set_global_buffer(k_scale)
            asc.data_copy(raw, sg, count=256)
            asc.data_copy(vraw, vg, count=256)
            asc.data_copy(learned, scg, count=256)
            asc.set_flag(asc.HardEvent.MTE2_V, 0)
            asc.wait_flag(asc.HardEvent.MTE2_V, 0)
            _rotate_head_math(raw, cosb, sinb, raw, learned, raw, t1, t2, x_fp32, True, eps, 256, 0, False, False)
            pos = stg.get_value(req).cast(asc.int32) if varlen else start_scalar
            start = pos.max(0) if varlen else pos
            table.set_global_buffer(kv_pages + req * kv_table_pitch)
            k_addr = cache_address(kcache, table, start, kh, 256, time_pitch, page_pitch, page_rows)
            v_addr = cache_address(vcache, table, start, kh, 256, time_pitch, page_pitch, page_rows)
            kd.set_global_buffer(k_addr)
            vd.set_global_buffer(v_addr)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            if not varlen or pos >= 0:
                asc.data_copy(kd, raw, count=256)
                asc.data_copy(vd, vraw, count=256)
        if job + bnum < total_jobs:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def decode_rotate_and_append(packed, cos, sin, scales, kcache, vcache, pages, start, eps):
    """Fused decode Q/K RMSNorm+RoPE and paged K/V append returning rotated Q [B, 16, 1, 256]."""
    batch = packed.size(0)
    varlen = isinstance(start, torch.Tensor)
    starts_t = start if varlen else pages
    start_s = 0 if varlen else int(start)
    packed_c = packed if packed.stride(-1) == 1 else packed.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    q_out = packed_c.new_empty((batch, 16, 1, 256))
    launch(
        _decode_rotate_and_append,
        min(56, batch * 18),
        (packed_c, cos_c, sin_c, scales[0], scales[1], q_out, kcache, vcache, pages, starts_t),
        (kcache.size(1), kcache.stride(0), kcache.stride(1), varlen, eps),
        dimensions=(batch, start_s, packed_c.stride(0), pages.stride(0)),
    )
    return q_out


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _paged_decode_qk(q: asc.GlobalAddress, kcache: asc.GlobalAddress, pages: asc.GlobalAddress, dst: asc.GlobalAddress,
                     lengths: asc.GlobalAddress, batch: int, max_length: int, pitch: int, table_pitch: int,
                     page_size: asc.ConstExpr[int], page_stride: asc.ConstExpr[int], row_pitch: asc.ConstExpr[int],
                     tile: asc.ConstExpr[int], varlen: asc.ConstExpr[bool]):
    # GQA 8 Q heads per KV head (2 KV heads, head_dim=256), padded to M=16 fractal height.
    # Cube SRAM: A1 [0..8192 B) = 16x256 bf16 Q; B1 [8192 B..) = 2 ping-pong tile x 256 bf16 K;
    # A2/B2 mirror L1 into L0; CO1 ping-pong acc0/acc1 = 16 x tile fp32 (64 * tile B each).
    tiles = max_length.ceildiv(tile)
    total_jobs = batch * 2 * tiles
    b_tile = tile * 256
    b2_banks = 2 if tile <= 64 else 1
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4096)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8192, 2 * b_tile)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4096)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, b2_banks * b_tile)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * tile)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 64 * tile, 16 * tile)
    a, b, c, table, lens = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                            asc.GlobalTensor())
    if varlen:
        lens.set_global_buffer(lengths)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    per = total_jobs // bnum
    rem = total_jobs % bnum
    j_start = bid * per + bid.min(rem)
    j_end = j_start + per + (1 if bid < rem else 0)

    n_valid = bid * 0
    for job0 in asc.range(j_start, j_end):
        req0 = job0 // (2 * tiles)
        col0 = (job0 % tiles) * tile
        len0 = lens.get_value(req0) if varlen else max_length
        if col0 < len0:
            n_valid = n_valid + 1

    loaded_rh = bid * 0 - 1
    vi = bid * 0
    for job in asc.range(j_start, j_end):
        req = job // (2 * tiles)
        head = (job // tiles) % 2
        col = (job % tiles) * tile
        length = lens.get_value(req) if varlen else max_length
        if col < length:
            rh = req * 2 + head
            n = (length - col).min(tile)
            n_pad = n.ceildiv(16) * 16
            bank = vi % 2
            bo = bank * b_tile

            if vi >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            table.set_global_buffer(pages + req * table_pitch)
            b.set_global_buffer(cache_address(kcache, table, col, head, 256, row_pitch, page_stride, page_size))
            asc.data_copy(b1[bo:], b, asc.Nd2NzParams(1, n, 256, 0, row_pitch, n_pad, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)

            if rh != loaded_rh:
                if loaded_rh >= 0:
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                a.set_global_buffer(q + (req * 16 + head * 8) * 256)
                asc.data_copy(a1, a, asc.Nd2NzParams(1, 8, 256, 0, 256, 16, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.load_data(a2, a1, asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 2)
                asc.wait_flag(asc.HardEvent.MTE1_M, 2)
                loaded_rh = rh

            b2_b = bank if b2_banks == 2 else 0
            b2_off = b2_b * b_tile
            if vi >= b2_banks:
                asc.wait_flag(asc.HardEvent.M_MTE1, b2_b + 4)
            asc.load_data(b2[b2_off:], b1[bo:], asc.LoadData2DParams(0, n_pad, 1, 0, 0, False, 0))
            if vi + 2 < n_valid:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, b2_b)
            asc.wait_flag(asc.HardEvent.MTE1_M, b2_b)

            if vi >= 2:
                asc.wait_flag(asc.HardEvent.FIX_M, bank)
            if bank == 0:
                asc.mmad(acc0, a2, b2[b2_off:],
                         asc.MmadParams(m=16, n=n_pad, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            else:
                asc.mmad(acc1, a2, b2[b2_off:],
                         asc.MmadParams(m=16, n=n_pad, k=256, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            if vi + b2_banks < n_valid:
                asc.set_flag(asc.HardEvent.M_MTE1, b2_b + 4)
            asc.set_flag(asc.HardEvent.M_FIX, bank)
            asc.wait_flag(asc.HardEvent.M_FIX, bank)
            c.set_global_buffer(dst + (req * 16 + head * 8) * pitch + col)
            if bank == 0:
                asc.fixpipe(
                    c, acc0,
                    asc.FixpipeParamsV220(n_size=n, m_size=8, src_stride=16, dst_stride=pitch,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            else:
                asc.fixpipe(
                    c, acc1,
                    asc.FixpipeParamsV220(n_size=n, m_size=8, src_stride=16, dst_stride=pitch,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            if vi + 2 < n_valid:
                asc.set_flag(asc.HardEvent.FIX_M, bank)
            vi = vi + 1
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _paged_decode_pv(w: asc.GlobalAddress, vcache: asc.GlobalAddress, pages: asc.GlobalAddress, dst: asc.GlobalAddress,
                     lengths: asc.GlobalAddress, batch: int, max_length: int, pitch: int, table_pitch: int,
                     page_size: asc.ConstExpr[int], page_stride: asc.ConstExpr[int], row_pitch: asc.ConstExpr[int],
                     tile: asc.ConstExpr[int], n_tile: asc.ConstExpr[int], varlen: asc.ConstExpr[bool]):
    # Cube SRAM for P @ V (M=8 padded to 16, K=tile, N=n_tile dividing head_dim=256):
    # A1 [0..4*a_slab B) = 2 ping-pong 16x tile bf16 P; B1 [4*a_slab B..) = 2 ping-pong tile x n_tile bf16 V;
    # A2/B2 double-buffer k_step K-subtiles; CO1 ping-pong acc0/acc1 = 16 x n_tile fp32 (16*n_tile*4 B each).
    k_step = 64 if (n_tile == 256 and tile >= 128) else tile
    n_cols = 256 // n_tile
    total_jobs = batch * 2 * n_cols
    a_slab, b_slab = 16 * tile, n_tile * tile
    a_step, b_step = 16 * k_step, n_tile * k_step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_step)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * n_tile)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 16 * n_tile * 4, 16 * n_tile)
    a, b, c, table, lens = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                            asc.GlobalTensor())
    if varlen:
        lens.set_global_buffer(lengths)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total_jobs - bid).ceildiv(bnum) if total_jobs > bid else bid * 0
    g_slab = bid * 0
    g_sub = bid * 0
    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        acc_b = ji % 2
        req = job // (2 * n_cols)
        head = (job // n_cols) % 2
        col = (job % n_cols) * n_tile
        length = lens.get_value(req) if varlen else max_length
        parts = length.ceildiv(tile)
        table.set_global_buffer(pages + req * table_pitch)
        a.set_global_buffer(w + (req * 16 + head * 8) * pitch)
        c.set_global_buffer(dst + (req * 16 + head * 8) * 256 + col)
        for part in asc.range(parts):
            bank = g_slab % 2
            ao, bo = bank * a_slab, bank * b_slab
            t0 = part * tile
            depth = (length - t0).min(tile)
            depth_pad = depth.ceildiv(16) * 16
            if g_slab >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], a[t0:], asc.Nd2NzParams(1, 8, depth_pad, 0, pitch, 16, 1, 0))
            b.set_global_buffer(cache_address(vcache, table, t0, head, 256, row_pitch, page_stride, page_size) + col)
            asc.data_copy(b1[bo:], b, asc.Nd2NzParams(1, depth, n_tile, 0, row_pitch, depth_pad, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            n_sub = depth_pad.ceildiv(k_step)
            for ks in asc.range(n_sub):
                sb = g_sub % 2
                k0 = ks * k_step
                k_cur = (depth_pad - k0).min(k_step)
                if g_sub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sb + 4)
                asc.load_data(a2[sb * a_step:], a1[ao + k0 * 16:],
                              asc.LoadData2DParams(0, k_cur // 16, 1, 0, 0, False, 0))
                k_blks = k_cur // 16
                k0_blk = k0 // 16
                for kb in asc.range(k_blks):
                    asc.load_data(b2[sb * b_step + kb * n_tile * 16:], b1[bo + (k0_blk + kb) * 256:],
                                  asc.LoadData2DParams(0, n_tile // 16, depth_pad // 16, 0, 0, True, 0))
                if ks + 1 == n_sub:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, sb)
                asc.wait_flag(asc.HardEvent.MTE1_M, sb)
                if (part == 0 and ks == 0) and ji >= 2:
                    asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[sb * a_step:], b2[sb * b_step:],
                        asc.MmadParams(m=16, n=n_tile, k=k_cur, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(part == 0 and ks == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sb * a_step:], b2[sb * b_step:],
                        asc.MmadParams(m=16, n=n_tile, k=k_cur, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(part == 0 and ks == 0)))
                asc.set_flag(asc.HardEvent.M_MTE1, sb + 4)
                g_sub = g_sub + 1
            g_slab = g_slab + 1
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                c, acc0,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=8, src_stride=16, dst_stride=256,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                c, acc1,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=8, src_stride=16, dst_stride=256,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    if g_slab >= 2:
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 1)
    elif g_slab == 1:
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
    if g_sub >= 2:
        asc.wait_flag(asc.HardEvent.M_MTE1, 4)
        asc.wait_flag(asc.HardEvent.M_MTE1, 5)
    elif g_sub == 1:
        asc.wait_flag(asc.HardEvent.M_MTE1, 4)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def append_decode_kv(kcache, vcache, pages, new_k, new_v, start):
    batch = len(new_k)
    varlen = isinstance(start, torch.Tensor)
    starts_t = start if varlen else pages
    start_s = 0 if varlen else int(start)
    launch(
        _append_kv, batch * 2, (kcache, vcache, pages, new_k, new_v, starts_t),
        (kcache.size(1), kcache.stride(0), kcache.stride(1), pages.stride(0), new_k.stride(0), new_v.stride(0), varlen),
        dimensions=(start_s, ))


def paged_qsa_decode(q, kcache, vcache, pages, mask, length, scaling=1 / 16, *, max_length=None):
    """Compute single-token batched QSA directly from paged KV caches without copying K/V."""
    # Default scaling 1/16 = 1/sqrt(256) matches QSA head_dim=256; launches cap at 28 AIC cores on Ascend 950PR.
    batch = q.size(0)
    page_size = kcache.size(1)
    tile = next(t for t in (128, 64, 32, 16) if page_size % t == 0)
    varlen = isinstance(length, torch.Tensor)
    max_len = int(max_length) if varlen else int(length)
    lengths_t = length if varlen else pages
    pitch = (max_len + 15) // 16 * 16
    q_contig = q if q.is_contiguous() else q.contiguous()
    scores = q_contig.new_empty((batch, 16, 1, pitch))
    tiles = (max_len + tile - 1) // tile
    launch(_paged_decode_qk, min(28, batch * 2 * tiles), (q_contig, kcache, pages, scores, lengths_t),
           (page_size, kcache.stride(0), kcache.stride(1), tile, varlen),
           dimensions=(batch, max_len, pitch, pages.stride(0)))
    weights = masked_softmax(scores, mask, scaling, valid_keys=length, max_keys=max_len if varlen else None)
    out = q_contig.new_empty((batch, 1, 16, 256))
    n_tile = 64 if batch <= 3 else (128 if batch <= 20 else 256)
    launch(_paged_decode_pv, min(28, batch * 2 * (256 // n_tile)), (weights, vcache, pages, out, lengths_t),
           (page_size, vcache.stride(0), vcache.stride(1), tile, n_tile, varlen),
           dimensions=(batch, max_len, pitch, pages.stride(0)))
    return out
