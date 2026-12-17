# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure low-level BF16-Cube + UB-resident FP32-state DeltaNet chunk prefill."""

import asc
from asc.runtime import config
import torch

from ..runtime.launch import launch, launch_mix as _launch_mix, stream_id
from .chunk_layout import pack_gates, transpose_indices
from .chunk_operands import _rows_mul, chunk_rates
from .delta_prefill import chunk_forward as _chunk_forward_fp32
from .relative_decay import _causal_bits
from .triangular import _eye64

_WS_CACHE = {}


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_and_scale_bf16(
    q_in: asc.GlobalAddress,
    k_in: asc.GlobalAddress,
    v_in: asc.GlobalAddress,
    beta: asc.GlobalAddress,
    token_decay: asc.GlobalAddress,
    tail_decay: asc.GlobalAddress,
    q_b: asc.GlobalAddress,
    k_b: asc.GlobalAddress,
    wk_b: asc.GlobalAddress,
    wv_b: asc.GlobalAddress,
    dk_b: asc.GlobalAddress,
    sq_b: asc.GlobalAddress,
    sk_b: asc.GlobalAddress,
    tiles_qk: int,
    length: int,
    padded: int,
    q_bstride: int,
    q_tstride: int,
    k_bstride: int,
    k_tstride: int,
    v_bstride: int,
    v_tstride: int,
    v_hstride: int,
    normalize: asc.ConstExpr[bool],
):
    """Fused L2-norm + 16-head Q/K packing + contiguous 32-head BF16 operand scaling."""
    qi, ki, vi = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bi, ti, ei = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    qo, ko, wk, wv, dk, sq, sk = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (131072 B = 128 KiB, 16-token tiles x 128 head_dim = 2048 elems):
    #   [0..43520 B)     10880 fp32: Q/K/V/work/tmp (5 x 2048), wide (384), rates (2 sub_h x 64), red (128)
    #   [43520..68096 B) raw_q/raw_k/raw_v (3 x 2 ping-pong 2048-bf16 tiles)
    #   [68096..84480 B) qk_b (2 ping-pong 4096-bf16 Q+K outputs)
    #   [84480..125440 B) out_b (2 sub_h x 5 scaled BF16 outputs WKB/WVB/DKB/SQB/SKB x 2048)
    pipe.init_buffer(buf, 131072)
    Q_fp = buf.get(asc.float32)
    K_fp = Q_fp[2048:]
    V_fp = K_fp[2048:]
    work = V_fp[2048:]
    tmp = work[2048:]
    wide = tmp[2048:]
    rates = wide[384:]
    red = rates[128:]
    raw_q = buf.get(asc.bfloat16)[10880 * 2:]
    raw_k = raw_q[4096:]
    raw_v = raw_k[4096:]
    qk_b = raw_v[4096:]
    out_b = qk_b[8192:]

    t_per_h = padded // 16
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (tiles_qk - bid).ceildiv(bnum) if tiles_qk > bid else bid * 0

    if n_it > 0:
        t0_idx = bid % t_per_h
        h0_qk = (bid // t_per_h) % 16
        b0_idx = bid // (t_per_h * 16)
        tok0 = t0_idx * 16
        val0 = (length - tok0).max(0).min(16)
        if val0 > 0:
            qi.set_global_buffer(q_in + b0_idx * q_bstride + tok0 * q_tstride + h0_qk * 128)
            ki.set_global_buffer(k_in + b0_idx * k_bstride + tok0 * k_tstride + h0_qk * 128)
            asc.data_copy(
                raw_q,
                qi,
                asc.DataCopyParams(val0.cast(asc.uint16), 8, ((q_tstride - 128) // 16).cast(asc.uint16), 0),
            )
            asc.data_copy(
                raw_k,
                ki,
                asc.DataCopyParams(val0.cast(asc.uint16), 8, ((k_tstride - 128) // 16).cast(asc.uint16), 0),
            )
        asc.set_flag(asc.HardEvent.MTE2_V, 2)

    for it in asc.range(n_it):
        tile = bid + it * bnum
        t_idx = tile % t_per_h
        h_qk = (tile // t_per_h) % 16
        b_idx = tile // (t_per_h * 16)
        token = t_idx * 16
        valid = (length - token).max(0).min(16)
        bank = it % 2
        qko = bank * 2048

        asc.wait_flag(asc.HardEvent.MTE2_V, 2 + bank)
        for sub_h in asc.static_range(2):
            hv = h_qk * 2 + sub_h
            tile_v = (b_idx * 32 + hv) * t_per_h + t_idx
            bi.set_global_buffer(beta + tile_v * 16)
            ti.set_global_buffer(token_decay + tile_v * 16)
            ei.set_global_buffer(tail_decay + tile_v * 16)
            vi.set_global_buffer(v_in + b_idx * v_bstride + token * v_tstride + hv * v_hstride)
            if it > 0:
                asc.wait_flag(asc.HardEvent.V_MTE2, sub_h)
            if valid > 0:
                asc.data_copy(
                    raw_v[sub_h * 2048:],
                    vi,
                    asc.DataCopyParams(valid.cast(asc.uint16), 8, ((v_tstride - 128) // 16).cast(asc.uint16), 0),
                )
            asc.data_copy(rates[sub_h * 64:], bi, count=16)
            asc.data_copy(rates[sub_h * 64 + 16:], ti, count=16)
            asc.data_copy(rates[sub_h * 64 + 32:], ei, count=16)
            asc.set_flag(asc.HardEvent.MTE2_V, sub_h)

        if it + 1 < n_it:
            nb = 1 - bank
            ntile = tile + bnum
            nt_idx = ntile % t_per_h
            nh_qk = (ntile // t_per_h) % 16
            nb_idx = ntile // (t_per_h * 16)
            ntok = nt_idx * 16
            nval = (length - ntok).max(0).min(16)
            if it >= 1:
                asc.wait_flag(asc.HardEvent.V_MTE2, 2 + nb)
            if nval > 0:
                qi.set_global_buffer(q_in + nb_idx * q_bstride + ntok * q_tstride + nh_qk * 128)
                ki.set_global_buffer(k_in + nb_idx * k_bstride + ntok * k_tstride + nh_qk * 128)
                asc.data_copy(
                    raw_q[nb * 2048:],
                    qi,
                    asc.DataCopyParams(nval.cast(asc.uint16), 8, ((q_tstride - 128) // 16).cast(asc.uint16), 0),
                )
                asc.data_copy(
                    raw_k[nb * 2048:],
                    ki,
                    asc.DataCopyParams(nval.cast(asc.uint16), 8, ((k_tstride - 128) // 16).cast(asc.uint16), 0),
                )
            asc.set_flag(asc.HardEvent.MTE2_V, 2 + nb)

        if valid > 0:
            asc.cast(Q_fp, raw_q[qko:], asc.RoundMode.CAST_NONE, count=valid * 128)
            asc.cast(K_fp, raw_k[qko:], asc.RoundMode.CAST_NONE, count=valid * 128)
            if it + 2 < n_it:
                asc.set_flag(asc.HardEvent.V_MTE2, 2 + bank)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if normalize:
                asc.duplicate(red, 0.0, count=32)
                asc.mul(work, Q_fp, Q_fp, count=valid * 128)
                asc.mul(tmp, K_fp, K_fp, count=valid * 128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(work, work, work[64:], mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
                asc.add(tmp, tmp, tmp[64:], mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 16))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(red, work, mask=64, repeat_time=valid, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=16)
                asc.whole_reduce_sum(red[16:], tmp, mask=64, repeat_time=valid, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=16)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                # L2-norm eps=1e-6; scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
                asc.adds(red, red, 1.0e-6, count=32)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.rsqrt(red, red, count=32)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(red, red, 0.08838834764831845, count=16)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.brcb(wide, red, repeat_times=4, repeat_params=asc.BrcbRepeatParams(1, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(Q_fp, Q_fp, wide, mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(Q_fp[64:], Q_fp[64:], wide, mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(K_fp, K_fp, wide[128:], mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
                asc.mul(K_fp[64:], K_fp[64:], wide[128:], mask=64, repeat_times=valid,
                        repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))
            else:
                # Scale Q by 1 / sqrt(128) = 0.08838834764831845 (head_dim=128).
                asc.muls(Q_fp, Q_fp, 0.08838834764831845, count=valid * 128)
        else:
            if it + 2 < n_it:
                asc.set_flag(asc.HardEvent.V_MTE2, 2 + bank)
        if valid < 16:
            asc.duplicate(Q_fp[valid * 128:], 0.0, count=(16 - valid) * 128)
            asc.duplicate(K_fp[valid * 128:], 0.0, count=(16 - valid) * 128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, 2 + bank)
        qkb_o = bank * 4096
        asc.cast(qk_b[qkb_o:], Q_fp, asc.RoundMode.CAST_RINT, count=2048)
        asc.cast(qk_b[qkb_o + 2048:], K_fp, asc.RoundMode.CAST_RINT, count=2048)
        asc.set_flag(asc.HardEvent.V_MTE3, 2 + bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, 2 + bank)
        qo.set_global_buffer(q_b + tile * 2048)
        ko.set_global_buffer(k_b + tile * 2048)
        asc.data_copy(qo, qk_b[qkb_o:], count=2048)
        asc.data_copy(ko, qk_b[qkb_o + 2048:], count=2048)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, 2 + bank)

        for sub_h in asc.static_range(2):
            hv = h_qk * 2 + sub_h
            tile_v = (b_idx * 32 + hv) * t_per_h + t_idx
            off_v = tile_v * 2048
            bo = sub_h * 10240
            WKB = out_b[bo:]
            WVB = WKB[2048:]
            DKB = WVB[2048:]
            SQB = DKB[2048:]
            SKB = SQB[2048:]

            asc.wait_flag(asc.HardEvent.MTE2_V, sub_h)
            if valid > 0:
                asc.cast(V_fp, raw_v[sub_h * 2048:], asc.RoundMode.CAST_NONE, count=valid * 128)
            if valid < 16:
                asc.duplicate(V_fp[valid * 128:], 0.0, count=(16 - valid) * 128)
            asc.brcb(wide, rates[sub_h * 64:], repeat_times=6, repeat_params=asc.BrcbRepeatParams(1, 8))
            if it + 1 < n_it:
                asc.set_flag(asc.HardEvent.V_MTE2, sub_h)
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            if it > 0:
                asc.wait_flag(asc.HardEvent.MTE3_V, sub_h)
            _rows_mul(work, K_fp, wide)
            _rows_mul(tmp, Q_fp, wide[128:])
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(WKB, work, asc.RoundMode.CAST_RINT, count=2048)
            asc.cast(SQB, tmp, asc.RoundMode.CAST_RINT, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _rows_mul(work, work, wide[128:])
            _rows_mul(tmp, V_fp, wide)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(DKB, work, asc.RoundMode.CAST_RINT, count=2048)
            asc.cast(WVB, tmp, asc.RoundMode.CAST_RINT, count=2048)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            _rows_mul(work, K_fp, wide[256:])
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(SKB, work, asc.RoundMode.CAST_RINT, count=2048)

            asc.set_flag(asc.HardEvent.V_MTE3, sub_h)
            asc.wait_flag(asc.HardEvent.V_MTE3, sub_h)
            wk.set_global_buffer(wk_b + off_v)
            wv.set_global_buffer(wv_b + off_v)
            dk.set_global_buffer(dk_b + off_v)
            sq.set_global_buffer(sq_b + off_v)
            sk.set_global_buffer(sk_b + off_v)
            asc.data_copy(wk, WKB, count=2048)
            asc.data_copy(wv, WVB, count=2048)
            asc.data_copy(dk, DKB, count=2048)
            asc.data_copy(sq, SQB, count=2048)
            asc.data_copy(sk, SKB, count=2048)
            if it + 1 < n_it:
                asc.set_flag(asc.HardEvent.MTE3_V, sub_h)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _gram_products_bf16_gqa(
    q_b: asc.GlobalAddress,
    k_b: asc.GlobalAddress,
    kb_b: asc.GlobalAddress,
    sys_f: asc.GlobalAddress,
    attn_f: asc.GlobalAddress,
    total: int,
    chunks: int,
):
    """Paired 64x64 Gram products (kb@k^T and q@k^T) sharing 16-head K in L0B."""
    # Cube SRAM (chunk=64, head_dim=128 -> a_sz=b_sz=8192 bf16):
    #   A1 [0..8*a_sz B): 2 ping-pong banks x {kb, q} = 4*a_sz bf16; B1 [8*a_sz B..): 2 ping-pong k tiles;
    #   A2/B2 mirror L1 (64 and 32 16x16 fractal blocks); CO1 acc0/acc1 = 64x64 fp32 (16384 B each).
    a_sz = 64 * 128
    b_sz = 64 * 128
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 4 * a_sz)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 8 * a_sz, 2 * b_sz)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 4 * a_sz)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_sz)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 4096)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 16384, 4096)
    qg, kg, kbg, sg, ag = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    for it in asc.range(n_it):
        row = bid + it * bnum
        g = row // chunks
        c = row % chunks
        row_qk = (g // 2) * chunks + c
        bank = it % 2
        ao = bank * 2 * a_sz
        bo = bank * b_sz
        qg.set_global_buffer(q_b + row_qk * 8192)
        kg.set_global_buffer(k_b + row_qk * 8192)
        kbg.set_global_buffer(kb_b + row * 8192)
        sg.set_global_buffer(sys_f + row * 4096)
        ag.set_global_buffer(attn_f + row * 4096)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], kbg, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
        asc.data_copy(a1[ao + a_sz:], qg, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
        asc.data_copy(b1[bo:], kg, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        if it > 0:
            asc.wait_flag(asc.HardEvent.FIX_M, 0)
        asc.mmad(acc0, a2[ao:], b2[bo:],
                 asc.MmadParams(m=64, n=64, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        if it > 0:
            asc.wait_flag(asc.HardEvent.FIX_M, 1)
        asc.mmad(acc1, a2[ao + a_sz:], b2[bo:],
                 asc.MmadParams(m=64, n=64, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.set_flag(asc.HardEvent.M_FIX, 1)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(sg, acc0, asc.FixpipeParamsV220(n_size=64, m_size=64, src_stride=64, dst_stride=64),
                    asc.FixpipeConfig.cfg_row_major())
        if it + 1 < n_it:
            asc.set_flag(asc.HardEvent.FIX_M, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 1)
        asc.fixpipe(ag, acc1, asc.FixpipeParamsV220(n_size=64, m_size=64, src_stride=64, dst_stride=64),
                    asc.FixpipeConfig.cfg_row_major())
        if it + 1 < n_it:
            asc.set_flag(asc.HardEvent.FIX_M, 1)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scale_and_invert_bf16(
    system: asc.GlobalAddress,
    attention: asc.GlobalAddress,
    attn_b: asc.GlobalAddress,
    inv_b: asc.GlobalAddress,
    decay: asc.GlobalAddress,
    mask: asc.GlobalAddress,
    permutation: asc.GlobalAddress,
    eye_ptr: asc.GlobalAddress,
    count: int,
):
    """Fused causal decay scaling, BF16 attention cast, and exact FP32 unit-lower-triangular inversion."""
    s, a, ab, ib, g, bits, order, eg = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    bits.set_global_buffer(mask)
    order.set_global_buffer(permutation)
    eg.set_global_buffer(eye_ptr)

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (217088 B = 212 KiB, 64x64 chunk matrices = 4096 elems):
    #   [0..180736 B)      45184 4-byte words: offsets(4096 u32), eye/factor/a_inv/x_inv(4x4096 fp32),
    #                      wide(8192 fp32), ping-pong lhs/rhs(2x8192 fp32), ping-pong cols(128 fp32)
    #   [180736..213504 B) out_ab/out_invb (2 x 2 ping-pong 4096-bf16 outputs at bf16[45184*2..])
    #   [213504..214016 B) visible (512 u8 = 4096-bit causal lower-triangular mask)
    pipe.init_buffer(buf, 217088)
    offsets = buf.get(asc.uint32)
    eye = buf.get(asc.float32)[4096:]
    factor = eye[4096:]
    a_inv = factor[4096:]
    x_inv = a_inv[4096:]
    wide = x_inv[4096:]
    lhs = wide[8192:]
    rhs = lhs[8192:]
    cols = rhs[8192:]
    out_ab = buf.get(asc.bfloat16)[45184 * 2:]
    out_invb = out_ab[8192:]
    visible = buf.get(asc.uint8)[213504:]

    asc.data_copy(offsets, order, count=4096)
    asc.data_copy(eye, eg, count=4096)
    asc.data_copy(visible, bits, count=512)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (count - bid).ceildiv(bnum) if count > bid else bid * 0

    if n_it > 0:
        s.set_global_buffer(system + bid * 4096)
        a.set_global_buffer(attention + bid * 4096)
        g.set_global_buffer(decay + bid * 64)
        asc.data_copy(lhs, s, count=4096)
        asc.data_copy(rhs, a, count=4096)
        asc.data_copy(cols, g, count=64)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)

    for it in asc.range(n_it):
        matrix = bid + it * bnum
        bank = it % 2
        mo = bank * 4096
        co = bank * 64
        ab.set_global_buffer(attn_b + matrix * 4096)
        ib.set_global_buffer(inv_b + matrix * 4096)

        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        if it + 1 < n_it:
            nb = 1 - bank
            nmat = matrix + bnum
            if it >= 1:
                asc.wait_flag(asc.HardEvent.V_MTE2, nb)
            s.set_global_buffer(system + nmat * 4096)
            a.set_global_buffer(attention + nmat * 4096)
            g.set_global_buffer(decay + nmat * 64)
            asc.data_copy(lhs[nb * 4096:], s, count=4096)
            asc.data_copy(rhs[nb * 4096:], a, count=4096)
            asc.data_copy(cols[nb * 64:], g, count=64)
            asc.set_flag(asc.HardEvent.MTE2_V, nb)

        asc.brcb(wide, cols[co:], repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
        asc.duplicate(x_inv, float("-inf"), count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(factor, wide, cols[co:], mask=64, repeat_times=64,
                repeat_params=asc.BinaryRepeatParams(1, 0, 1, 8, 1, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(factor, visible, factor, x_inv, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(factor, factor, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        asc.mul(lhs[mo:], lhs[mo:], factor, count=4096)
        asc.mul(rhs[mo:], rhs[mo:], factor, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.cast(out_ab[mo:], rhs[mo:], asc.RoundMode.CAST_RINT, count=4096)
        asc.gather(a_inv, lhs[mo:], offsets, 0, count=4096)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(ab, out_ab[mo:], count=4096)

        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(a_inv, a_inv, -1.0, count=4096)
        asc.adds(x_inv, eye, 0.0, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for first in asc.static_range(0, 63, 16):
            n_cols = min(16, 63 - first)
            asc.brcb(wide, a_inv[first * 64:], repeat_times=8 * n_cols, repeat_params=asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for off in asc.static_range(n_cols):
                col = first + off
                asc.mul_add_dst(
                    x_inv[(col + 1) * 64:],
                    x_inv[col * 64:],
                    wide[off * 512 + (col + 1) * 8:],
                    mask=64,
                    repeat_times=63 - col,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 0, 8, 0, 1),
                )
                asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(out_invb[mo:], x_inv, asc.RoundMode.CAST_RINT, count=4096)
        asc.set_flag(asc.HardEvent.V_MTE3, bank + 2)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank + 2)
        asc.data_copy(ib, out_invb[mo:], count=4096)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _apply_inverse_bf16(
    inv_b: asc.GlobalAddress,
    v_b: asc.GlobalAddress,
    dk_b: asc.GlobalAddress,
    vo_f: asc.GlobalAddress,
    ko_b: asc.GlobalAddress,
    count: int,
):
    """Apply unit-lower inverse to V (FP32 output) and decayed K (BF16 output) sharing inv_b in L0A."""
    # Cube SRAM (64x64 inv_b -> a_sz=4096; 64x128 V/dK -> b_sz=8192):
    #   A1 [0..4*a_sz B): 2 ping-pong inv_b; B1 [4*a_sz B..): 2 ping-pong {V, dK} pairs (4*b_sz bf16);
    #   CO1 acc0/acc1 = 64x128 fp32 (32768 B each). LoadData2D(0,8,4,True) transposes 4 K-stripes into L0B.
    a_sz = 64 * 64
    b_sz = 64 * 128
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_sz)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_sz, 4 * b_sz)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_sz)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 4 * b_sz)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 8192)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 32768, 8192)
    ig, vg, dkg, vog, kog = (
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
        asc.GlobalTensor(),
    )
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (count - bid).ceildiv(bnum) if count > bid else bid * 0
    for it in asc.range(n_it):
        row = bid + it * bnum
        bank = it % 2
        ao = bank * a_sz
        bo = bank * 2 * b_sz
        ig.set_global_buffer(inv_b + row * 4096)
        vg.set_global_buffer(v_b + row * 8192)
        dkg.set_global_buffer(dk_b + row * 8192)
        vog.set_global_buffer(vo_f + row * 8192)
        kog.set_global_buffer(ko_b + row * 8192)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], ig, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
        asc.data_copy(b1[bo:], vg, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
        asc.data_copy(b1[bo + b_sz:], dkg, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
        for kb in asc.static_range(4):
            asc.load_data(b2[bo + kb * 2048:], b1[bo + kb * 256:], asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
            asc.load_data(b2[bo + b_sz + kb * 2048:], b1[bo + b_sz + kb * 256:],
                          asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        if it > 0:
            asc.wait_flag(asc.HardEvent.FIX_M, 0)
        asc.mmad(acc0, a2[ao:], b2[bo:],
                 asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        if it > 0:
            asc.wait_flag(asc.HardEvent.FIX_M, 1)
        asc.mmad(acc1, a2[ao:], b2[bo + b_sz:],
                 asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.set_flag(asc.HardEvent.M_FIX, 1)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(vog, acc0, asc.FixpipeParamsV220(n_size=128, m_size=64, src_stride=64, dst_stride=128),
                    asc.FixpipeConfig.cfg_row_major())
        if it + 1 < n_it:
            asc.set_flag(asc.HardEvent.FIX_M, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 1)
        asc.fixpipe(
            kog,
            acc1,
            asc.FixpipeParamsV220(n_size=128, m_size=64, src_stride=64, dst_stride=128,
                                  quant_pre=asc.QuantModes.F322BF16),
            asc.FixpipeConfig.cfg_row_major(),
        )
        if it + 1 < n_it:
            asc.set_flag(asc.HardEvent.FIX_M, 1)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2)
def _mix_scan_and_out_bf16(
    dk_b: asc.GlobalAddress,
    sq_b: asc.GlobalAddress,
    attn_b: asc.GlobalAddress,
    kt_b: asc.GlobalAddress,
    v_f: asc.GlobalAddress,
    decay_f: asc.GlobalAddress,
    init_st_f: asc.GlobalAddress,
    final_st_f: asc.GlobalAddress,
    out_b: asc.GlobalAddress,
    ws_pred: asc.GlobalAddress,
    ws_corr: asc.GlobalAddress,
    ws_delta: asc.GlobalAddress,
    ws_st_b: asc.GlobalAddress,
    groups: int,
    chunks: int,
    length: int,
    n_cores: int,
    has_init: asc.ConstExpr[bool],
):
    """Dual-head ping-pong MIX_AIC_1_2 scan+output keeping FP32 states permanently in AIV UB."""
    core = asc.get_block_idx() // asc.get_task_ratio()
    n_g = (groups - core).ceildiv(n_cores) if groups > core else core * 0
    n_pairs = n_g // 2
    has_tail = n_g % 2

    if asc.ascend_is_aiv():
        sub = asc.get_sub_block_idx()
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (163840 B = 160 KiB; each AIV sub-core owns half of 128x128 state = 8192 fp32):
        #   state_f0/f1 (2x8192 fp32), tmp0/tmp1 (2x8192 fp32; [0..4096) v_f, [4096..8192) ws_pred),
        #   out_ub0/out_ub1 at bf16[65536..] (2x8192 bf16).
        # Cross-core flags: head g0 uses 0(pred)/1(corr)/2(delta)/3(state); head g1 uses 4/5/6/7.
        pipe.init_buffer(buf, 163840)
        state_f0 = buf.get(asc.float32)
        state_f1 = state_f0[8192:]
        tmp0 = state_f1[8192:]
        tmp0_pred = tmp0[4096:]
        tmp1 = tmp0[8192:]
        tmp1_pred = tmp1[4096:]
        out_ub0 = buf.get(asc.bfloat16)[65536:]
        out_ub1 = out_ub0[8192:]

        gv, gdec, gini, gfin0, gfin1 = (
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
        )
        gwp0, gwc0, gwd0, gws0 = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        gwp1, gwc1, gwd1, gws1 = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        gdec.set_global_buffer(decay_f)
        gwp0.set_global_buffer(ws_pred + (core * 2) * 8192 + sub * 4096)
        gwc0.set_global_buffer(ws_corr + (core * 2) * 8192 + sub * 4096)
        gwd0.set_global_buffer(ws_delta + (core * 2) * 16384 + sub * 8192)
        gws0.set_global_buffer(ws_st_b + (core * 2) * 16384 + sub * 8192)
        gwp1.set_global_buffer(ws_pred + (core * 2 + 1) * 8192 + sub * 4096)
        gwc1.set_global_buffer(ws_corr + (core * 2 + 1) * 8192 + sub * 4096)
        gwd1.set_global_buffer(ws_delta + (core * 2 + 1) * 16384 + sub * 8192)
        gws1.set_global_buffer(ws_st_b + (core * 2 + 1) * 16384 + sub * 8192)

        for p in asc.range(n_pairs):
            g0 = core + (p * 2) * n_cores
            g1 = g0 + n_cores
            gfin0.set_global_buffer(final_st_f + g0 * 16384 + sub * 8192)
            gfin1.set_global_buffer(final_st_f + g1 * 16384 + sub * 8192)
            if has_init:
                gini.set_global_buffer(init_st_f + g0 * 16384 + sub * 8192)
                asc.data_copy(state_f0, gini, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)

                gini.set_global_buffer(init_st_f + g1 * 16384 + sub * 8192)
                asc.data_copy(state_f1, gini, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                asc.cast(out_ub1, state_f1, asc.RoundMode.CAST_RINT, count=8192)
                asc.set_flag(asc.HardEvent.V_MTE3, 1)
                asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                asc.data_copy(gws1, out_ub1, count=8192)
                asc.cross_core_set_flag(7, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                c_start = 0
            else:
                gv.set_global_buffer(v_f + (g0 * chunks) * 8192 + sub * 4096)
                asc.data_copy(tmp0, gv, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                gv.set_global_buffer(v_f + (g1 * chunks) * 8192 + sub * 4096)
                asc.data_copy(tmp1, gv, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)

                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.cast(out_ub0, tmp0, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gwc0, out_ub0, count=4096)
                asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)

                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                asc.cast(out_ub1, tmp1, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE3, 1)
                asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                asc.data_copy(gwc1, out_ub1, count=4096)
                asc.cross_core_set_flag(5, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)

                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(state_f0, gwd0, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                if chunks == 1:
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gfin0, state_f0, count=8192)
                else:
                    asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)

                asc.cross_core_wait_flag(6, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(state_f1, gwd1, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                if chunks == 1:
                    asc.set_flag(asc.HardEvent.V_MTE3, 1)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                    asc.data_copy(gfin1, state_f1, count=8192)
                else:
                    asc.cast(out_ub1, state_f1, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 1)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                    asc.data_copy(gws1, out_ub1, count=8192)
                asc.cross_core_set_flag(7, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                c_start = 1

            for c in asc.range(c_start, chunks):
                row0 = g0 * chunks + c
                row1 = g1 * chunks + c
                gv.set_global_buffer(v_f + row0 * 8192 + sub * 4096)
                asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.V_MTE2, 0)
                    asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.data_copy(tmp0, gv, count=4096)
                asc.data_copy(tmp0_pred, gwp0, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.sub(tmp0, tmp0, tmp0_pred, count=4096)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(out_ub0, tmp0, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE2, 0)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gwc0, out_ub0, count=4096)
                asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)

                gv.set_global_buffer(v_f + row1 * 8192 + sub * 4096)
                asc.cross_core_wait_flag(4, mode_id=0, pipe=asc.PipeID.PIPE_S)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.V_MTE2, 1)
                    asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                asc.data_copy(tmp1, gv, count=4096)
                asc.data_copy(tmp1_pred, gwp1, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                asc.sub(tmp1, tmp1, tmp1_pred, count=4096)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(out_ub1, tmp1, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE2, 1)
                asc.set_flag(asc.HardEvent.V_MTE3, 1)
                asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                asc.data_copy(gwc1, out_ub1, count=4096)
                asc.cross_core_set_flag(5, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)

                r0 = gdec.get_value(row0)
                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.wait_flag(asc.HardEvent.V_MTE2, 0)
                asc.data_copy(tmp0, gwd0, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.muls(state_f0, state_f0, r0, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(state_f0, state_f0, tmp0, count=8192)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.V_MTE2, 0)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                if c + 1 == chunks:
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gfin0, state_f0, count=8192)
                else:
                    asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)

                r1 = gdec.get_value(row1)
                asc.cross_core_wait_flag(6, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.wait_flag(asc.HardEvent.V_MTE2, 1)
                asc.data_copy(tmp1, gwd1, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 1)
                asc.wait_flag(asc.HardEvent.MTE2_V, 1)
                asc.muls(state_f1, state_f1, r1, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(state_f1, state_f1, tmp1, count=8192)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.V_MTE2, 1)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
                if c + 1 == chunks:
                    asc.set_flag(asc.HardEvent.V_MTE3, 1)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                    asc.data_copy(gfin1, state_f1, count=8192)
                else:
                    asc.cast(out_ub1, state_f1, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 1)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 1)
                    asc.data_copy(gws1, out_ub1, count=8192)
                asc.cross_core_set_flag(7, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 1)
            if chunks > c_start:
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 1)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)

        if has_tail > 0:
            g_t = core + (n_pairs * 2) * n_cores
            gfin0.set_global_buffer(final_st_f + g_t * 16384 + sub * 8192)
            if has_init:
                gini.set_global_buffer(init_st_f + g_t * 16384 + sub * 8192)
                asc.data_copy(state_f0, gini, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                c_start_t = 0
            else:
                gv.set_global_buffer(v_f + (g_t * chunks) * 8192 + sub * 4096)
                asc.data_copy(tmp0, gv, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.cast(out_ub0, tmp0, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gwc0, out_ub0, count=4096)
                asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(state_f0, gwd0, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                if chunks == 1:
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gfin0, state_f0, count=8192)
                else:
                    asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                c_start_t = 1

            for ct in asc.range(c_start_t, chunks):
                row_t = g_t * chunks + ct
                gv.set_global_buffer(v_f + row_t * 8192 + sub * 4096)
                asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(tmp0, gv, count=4096)
                asc.data_copy(tmp0_pred, gwp0, count=4096)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.sub(tmp0, tmp0, tmp0_pred, count=4096)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(out_ub0, tmp0, asc.RoundMode.CAST_RINT, count=4096)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(gwc0, out_ub0, count=4096)
                asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)

                r_t = gdec.get_value(row_t)
                asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(tmp0, gwd0, count=8192)
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.muls(state_f0, state_f0, r_t, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(state_f0, state_f0, tmp0, count=8192)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                if ct + 1 == chunks:
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gfin0, state_f0, count=8192)
                else:
                    asc.cast(out_ub0, state_f0, asc.RoundMode.CAST_RINT, count=8192)
                    asc.set_flag(asc.HardEvent.V_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                    asc.data_copy(gws0, out_ub0, count=8192)
                asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
                asc.set_flag(asc.HardEvent.MTE3_V, 0)
                asc.wait_flag(asc.HardEvent.MTE3_V, 0)
                asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
                asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)

    if asc.ascend_is_aic():
        # Cube SRAM for dual-head ping-pong (g0/g1, chunk=64, head_dim=128):
        #   A1 [0..114688 B): 57344 bf16 = 2 heads x 28672 (dk[0..8192), sq[8192..16384), attn[16384..20480),
        #                     kt[20480..28672); head 1 starts at 28672 -> attn 45056, kt 49152)
        #   B1 [114688..212992 B): 49152 bf16 = 2 heads x 24576 (state[0..16384), corr[16384..24576);
        #                          head 1 state at 24576, corr at 40960)
        #   A2/B2: 32768 bf16 each (2 heads x 16384); CO1: acc_g0/g1 (0/32768 B, 64x128),
        #          acc_p0/p1 (65536/98304 B, 64x128), acc_d0/d1 (131072/196608 B, 128x128).
        a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 57344)
        b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 114688, 49152)
        a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
        b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
        acc_g0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 8192)
        acc_g1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 32768, 8192)
        acc_p0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 65536, 8192)
        acc_p1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 98304, 8192)
        acc_d0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 131072, 16384)
        acc_d1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 196608, 16384)

        gdk, gsq, gat, gkt, gout0, gout1 = (
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
            asc.GlobalTensor(),
        )
        gwp0, gwc0, gwd0, gws0 = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        gwp1, gwc1, gwd1, gws1 = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        gwp0.set_global_buffer(ws_pred + (core * 2) * 8192)
        gwc0.set_global_buffer(ws_corr + (core * 2) * 8192)
        gwd0.set_global_buffer(ws_delta + (core * 2) * 16384)
        gws0.set_global_buffer(ws_st_b + (core * 2) * 16384)
        gwp1.set_global_buffer(ws_pred + (core * 2 + 1) * 8192)
        gwc1.set_global_buffer(ws_corr + (core * 2 + 1) * 8192)
        gwd1.set_global_buffer(ws_delta + (core * 2 + 1) * 16384)
        gws1.set_global_buffer(ws_st_b + (core * 2 + 1) * 16384)

        for p in asc.range(n_pairs):
            g0 = core + (p * 2) * n_cores
            g1 = g0 + n_cores
            b0, h0 = g0 // 32, g0 % 32
            b1_idx, h1 = g1 // 32, g1 % 32
            if has_init:
                c_start = 0
            else:
                r0_0 = g0 * chunks
                r1_0 = g1 * chunks
                mv0 = length.min(64)
                gat.set_global_buffer(attn_b + r0_0 * 4096)
                gkt.set_global_buffer(kt_b + r0_0 * 8192)
                gout0.set_global_buffer(out_b + b0 * length * 4096 + h0 * 128)
                asc.data_copy(a1[16384:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[20480:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
                gat.set_global_buffer(attn_b + r1_0 * 4096)
                gkt.set_global_buffer(kt_b + r1_0 * 8192)
                gout1.set_global_buffer(out_b + b1_idx * length * 4096 + h1 * 128)
                asc.data_copy(a1[45056:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[49152:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 1)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.load_data(a2, a1[16384:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[4096 + kb_a * 2048:], a1[20480 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[16384:], gwc0, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                for kb in asc.static_range(4):
                    asc.load_data(b2[kb * 2048:], b1[16384 + kb * 256:], asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)
                asc.mmad(acc_g0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 0)
                asc.mmad(acc_d0, a2[4096:], b2,
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 1)
                asc.wait_flag(asc.HardEvent.M_FIX, 0)
                asc.fixpipe(
                    gout0,
                    acc_g0,
                    asc.FixpipeParamsV220(n_size=128, m_size=mv0, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                asc.wait_flag(asc.HardEvent.M_FIX, 1)
                asc.fixpipe(gwd0, acc_d0, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 1)
                asc.load_data(a2[16384:], a1[45056:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[20480 + kb_a * 2048:], a1[49152 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.cross_core_wait_flag(5, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[40960:], gwc1, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
                for kb in asc.static_range(4):
                    asc.load_data(b2[16384 + kb * 2048:], b1[40960 + kb * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 1)
                asc.wait_flag(asc.HardEvent.MTE1_M, 1)
                asc.mmad(acc_g1, a2[16384:], b2[16384:],
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 2)
                asc.mmad(acc_d1, a2[20480:], b2[16384:],
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 3)
                asc.wait_flag(asc.HardEvent.M_FIX, 2)
                asc.fixpipe(
                    gout1,
                    acc_g1,
                    asc.FixpipeParamsV220(n_size=128, m_size=mv0, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                asc.wait_flag(asc.HardEvent.M_FIX, 3)
                asc.fixpipe(gwd1, acc_d1, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(6, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                c_start = 1

            for c in asc.range(c_start, chunks):
                row0 = g0 * chunks + c
                row1 = g1 * chunks + c
                m_valid = (length - c * 64).min(64)
                gout0.set_global_buffer(out_b + (b0 * length + c * 64) * 4096 + h0 * 128)
                gout1.set_global_buffer(out_b + (b1_idx * length + c * 64) * 4096 + h1 * 128)

                if c > c_start:
                    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
                gdk.set_global_buffer(dk_b + row0 * 8192)
                gsq.set_global_buffer(sq_b + row0 * 8192)
                gat.set_global_buffer(attn_b + row0 * 4096)
                gkt.set_global_buffer(kt_b + row0 * 8192)
                asc.data_copy(a1, gdk, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.data_copy(a1[8192:], gsq, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.data_copy(a1[16384:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[20480:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 1)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.M_MTE1, 0)
                asc.load_data(a2, a1, asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))

                asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1, gws0, asc.Nd2NzParams(1, 128, 128, 0, 128, 128, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                for kb in asc.static_range(8):
                    asc.load_data(b2[kb * 2048:], b1[kb * 256:], asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)

                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 0)
                asc.mmad(acc_p0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 0)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 2)
                asc.mmad(acc_g0, a2[8192:], b2,
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_MTE1, 0)
                asc.wait_flag(asc.HardEvent.M_FIX, 0)
                asc.fixpipe(gwp0, acc_p0, asc.FixpipeParamsV220(n_size=128, m_size=64, src_stride=64, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 0)

                if c > c_start:
                    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 1)
                gdk.set_global_buffer(dk_b + row1 * 8192)
                gsq.set_global_buffer(sq_b + row1 * 8192)
                gat.set_global_buffer(attn_b + row1 * 4096)
                gkt.set_global_buffer(kt_b + row1 * 8192)
                asc.data_copy(a1[28672:], gdk, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.data_copy(a1[36864:], gsq, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 4)
                asc.data_copy(a1[45056:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[49152:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 5)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 4)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.M_MTE1, 1)
                asc.load_data(a2[16384:], a1[28672:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))

                asc.cross_core_wait_flag(7, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[24576:], gws1, asc.Nd2NzParams(1, 128, 128, 0, 128, 128, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 6)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 6)
                for kb in asc.static_range(8):
                    asc.load_data(b2[16384 + kb * 2048:], b1[24576 + kb * 256:],
                                  asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 1)
                asc.wait_flag(asc.HardEvent.MTE1_M, 1)

                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 1)
                asc.mmad(acc_p1, a2[16384:], b2[16384:],
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 1)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 3)
                asc.mmad(acc_g1, a2[24576:], b2[16384:],
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_MTE1, 1)
                asc.wait_flag(asc.HardEvent.M_FIX, 1)
                asc.fixpipe(gwp1, acc_p1, asc.FixpipeParamsV220(n_size=128, m_size=64, src_stride=64, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(4, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 1)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 1)
                asc.wait_flag(asc.HardEvent.M_MTE1, 0)
                asc.load_data(a2, a1[16384:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[4096 + kb_a * 2048:], a1[20480 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))

                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[16384:], gwc0, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                for kb in asc.static_range(4):
                    asc.load_data(b2[kb * 2048:], b1[16384 + kb * 256:], asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 0)
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)

                asc.mmad(acc_g0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=False))
                asc.set_flag(asc.HardEvent.M_FIX, 2)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 4)
                asc.mmad(acc_d0, a2[4096:], b2,
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.M_MTE1, 0)
                asc.set_flag(asc.HardEvent.M_FIX, 4)
                asc.wait_flag(asc.HardEvent.M_FIX, 2)
                asc.fixpipe(
                    gout0,
                    acc_g0,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_valid, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 2)
                asc.wait_flag(asc.HardEvent.M_FIX, 4)
                asc.fixpipe(gwd0, acc_d0, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 4)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 5)
                asc.wait_flag(asc.HardEvent.M_MTE1, 1)
                asc.load_data(a2[16384:], a1[45056:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[20480 + kb_a * 2048:], a1[49152 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))

                asc.cross_core_wait_flag(5, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[40960:], gwc1, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 6)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 6)
                for kb in asc.static_range(4):
                    asc.load_data(b2[16384 + kb * 2048:], b1[40960 + kb * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 1)
                asc.set_flag(asc.HardEvent.MTE1_M, 1)
                asc.wait_flag(asc.HardEvent.MTE1_M, 1)

                asc.mmad(acc_g1, a2[16384:], b2[16384:],
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=False))
                asc.set_flag(asc.HardEvent.M_FIX, 3)
                if c > c_start:
                    asc.wait_flag(asc.HardEvent.FIX_M, 5)
                asc.mmad(acc_d1, a2[20480:], b2[16384:],
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.M_MTE1, 1)
                asc.set_flag(asc.HardEvent.M_FIX, 5)
                asc.wait_flag(asc.HardEvent.M_FIX, 3)
                asc.fixpipe(
                    gout1,
                    acc_g1,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_valid, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 3)
                asc.wait_flag(asc.HardEvent.M_FIX, 5)
                asc.fixpipe(gwd1, acc_d1, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(6, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if c + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 5)

            asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
            asc.cross_core_wait_flag(7, mode_id=0, pipe=asc.PipeID.PIPE_S)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)

        if has_tail > 0:
            g_a = core + (n_pairs * 2) * n_cores
            b_idx, h_idx = g_a // 32, g_a % 32
            if has_init:
                c_start_a = 0
            else:
                row0_a = g_a * chunks
                m_valid0 = length.min(64)
                gat.set_global_buffer(attn_b + row0_a * 4096)
                gkt.set_global_buffer(kt_b + row0_a * 8192)
                gout0.set_global_buffer(out_b + b_idx * length * 4096 + h_idx * 128)
                asc.data_copy(a1[16384:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[20480:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.load_data(a2, a1[16384:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[4096 + kb_a * 2048:], a1[20480 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[16384:], gwc0, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 1)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 1)
                for kb in asc.static_range(4):
                    asc.load_data(b2[kb * 2048:], b1[16384 + kb * 256:], asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)
                asc.mmad(acc_g0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 0)
                asc.mmad(acc_d0, a2[4096:], b2,
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 1)
                asc.wait_flag(asc.HardEvent.M_FIX, 0)
                asc.fixpipe(
                    gout0,
                    acc_g0,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_valid0, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                asc.wait_flag(asc.HardEvent.M_FIX, 1)
                asc.fixpipe(gwd0, acc_d0, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                c_start_a = 1

            for ca in asc.range(c_start_a, chunks):
                row_a = g_a * chunks + ca
                m_valid_a = (length - ca * 64).min(64)
                gdk.set_global_buffer(dk_b + row_a * 8192)
                gsq.set_global_buffer(sq_b + row_a * 8192)
                gat.set_global_buffer(attn_b + row_a * 4096)
                gkt.set_global_buffer(kt_b + row_a * 8192)
                gout0.set_global_buffer(out_b + (b_idx * length + ca * 64) * 4096 + h_idx * 128)
                if ca > c_start_a:
                    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
                asc.data_copy(a1, gdk, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.data_copy(a1[8192:], gsq, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.data_copy(a1[16384:], gat, asc.Nd2NzParams(1, 64, 64, 0, 64, 64, 1, 0))
                asc.data_copy(a1[20480:], gkt, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 1)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
                if ca > c_start_a:
                    asc.wait_flag(asc.HardEvent.M_MTE1, 0)
                asc.load_data(a2, a1, asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))

                asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1, gws0, asc.Nd2NzParams(1, 128, 128, 0, 128, 128, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                for kb in asc.static_range(8):
                    asc.load_data(b2[kb * 2048:], b1[kb * 256:], asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0))
                asc.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.wait_flag(asc.HardEvent.MTE1_M, 0)

                if ca > c_start_a:
                    asc.wait_flag(asc.HardEvent.FIX_M, 0)
                asc.mmad(acc_p0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_FIX, 0)
                if ca > c_start_a:
                    asc.wait_flag(asc.HardEvent.FIX_M, 2)
                asc.mmad(acc_g0, a2[8192:], b2,
                         asc.MmadParams(m=64, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                asc.set_flag(asc.HardEvent.M_MTE1, 0)
                asc.wait_flag(asc.HardEvent.M_FIX, 0)
                asc.fixpipe(gwp0, acc_p0, asc.FixpipeParamsV220(n_size=128, m_size=64, src_stride=64, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if ca + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 0)

                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 1)
                asc.wait_flag(asc.HardEvent.M_MTE1, 0)
                asc.load_data(a2, a1[16384:], asc.LoadData2DParams(0, 16, 1, 0, 0, False, 0))
                for kb_a in asc.static_range(4):
                    asc.load_data(a2[4096 + kb_a * 2048:], a1[20480 + kb_a * 256:],
                                  asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))

                asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                asc.data_copy(b1[16384:], gwc0, asc.Nd2NzParams(1, 64, 128, 0, 128, 64, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
                for kb in asc.static_range(4):
                    asc.load_data(b2[kb * 2048:], b1[16384 + kb * 256:], asc.LoadData2DParams(0, 8, 4, 0, 0, True, 0))
                if ca + 1 < chunks:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, 0)
                asc.set_flag(asc.HardEvent.MTE1_M, 1)
                asc.wait_flag(asc.HardEvent.MTE1_M, 1)

                asc.mmad(acc_g0, a2, b2,
                         asc.MmadParams(m=64, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=False))
                asc.set_flag(asc.HardEvent.M_FIX, 2)
                if ca > c_start_a:
                    asc.wait_flag(asc.HardEvent.FIX_M, 4)
                asc.mmad(acc_d0, a2[4096:], b2,
                         asc.MmadParams(m=128, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
                if ca + 1 < chunks:
                    asc.set_flag(asc.HardEvent.M_MTE1, 0)
                asc.set_flag(asc.HardEvent.M_FIX, 4)
                asc.wait_flag(asc.HardEvent.M_FIX, 2)
                asc.fixpipe(
                    gout0,
                    acc_g0,
                    asc.FixpipeParamsV220(n_size=128, m_size=m_valid_a, src_stride=64, dst_stride=4096,
                                          quant_pre=asc.QuantModes.F322BF16),
                    asc.FixpipeConfig.cfg_row_major(),
                )
                if ca + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 2)
                asc.wait_flag(asc.HardEvent.M_FIX, 4)
                asc.fixpipe(gwd0, acc_d0, asc.FixpipeParamsV220(n_size=128, m_size=128, src_stride=128, dst_stride=128),
                            asc.FixpipeConfig.cfg_row_major())
                asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
                if ca + 1 < chunks:
                    asc.set_flag(asc.HardEvent.FIX_M, 4)

            asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _get_ws(dev, sid):
    # Per-stream workspace for 28 AIC cores x 2 ping-pong heads: pred/corr (64x128), delta/state (128x128).
    key = (dev, sid)
    ws = _WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.empty((28, 2, 64, 128), dtype=torch.float32, device=dev),
            torch.empty((28, 2, 64, 128), dtype=torch.bfloat16, device=dev),
            torch.empty((28, 2, 128, 128), dtype=torch.float32, device=dev),
            torch.empty((28, 2, 128, 128), dtype=torch.bfloat16, device=dev),
        )
        _WS_CACHE[key] = ws
    return ws


def chunk_forward_bf16(
    self,
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    pyasc_out=None,
    **kwargs,
):
    """BF16-Cube + UB-resident FP32-state DeltaNet prefill with clean fallback."""
    batch, length = query.shape[:2]
    chunks = (length + 63) // 64
    groups = batch * 32
    total = groups * chunks
    # 16 Q/K heads (2048 cols) and 32 V heads (4096 cols) with head_dim=128; (1<<31) guards int32 offsets.
    if (chunk_size != 64 or not 0 < batch <= 511 or not length or total > (1 << 31) // 8192
            or batch * length * 4096 >= (1 << 31) or query.device.type != "npu" or query.dtype != torch.bfloat16
            or key.device != query.device or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
            or beta.dtype != torch.bfloat16 or g.dtype != torch.float32 or query.shape != key.shape
            or query.shape[2:] != (16, 128) or value.shape != (batch, length, 32, 128) or g.shape != beta.shape
            or g.shape != value.shape[:-1] or kwargs.get("cu_seqlens") is not None):
        return _chunk_forward_fp32(
            self,
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            pyasc_out=pyasc_out,
            **kwargs,
        )

    dev = query.device
    cur = stream_id(dev)
    padded = chunks * 64
    if (query.stride(-1) != 1 or query.stride(2) != 128 or query.stride(1) < 128 or query.stride(1) % 16
            or query.stride(1) > 65535 * 16 + 128 or (batch > 1 and query.stride(0) * batch >= (1 << 31))):
        query = query.contiguous()
    if (key.stride(-1) != 1 or key.stride(2) != 128 or key.stride(1) < 128 or key.stride(1) % 16
            or key.stride(1) > 65535 * 16 + 128 or (batch > 1 and key.stride(0) * batch >= (1 << 31))):
        key = key.contiguous()
    if (value.stride(-1) != 1 or value.stride(1) < 128 or value.stride(1) % 16 or value.stride(1) > 65535 * 16 + 128
            or (batch > 1 and value.stride(0) * batch >= (1 << 31))):
        value = value.contiguous()

    beta_p, decay = pack_gates(beta, g)
    cumulative, token_decay, tail_decay, chunk_decay = chunk_rates(decay)

    q_b = torch.empty((batch, 16, chunks, 64, 128), dtype=torch.bfloat16, device=dev)
    k_b = torch.empty_like(q_b)
    wk_b, wv_b, dk_in_b, sq_b, kt_b = (torch.empty((batch, 32, chunks, 64, 128), dtype=torch.bfloat16, device=dev)
                                       for _ in range(5))
    tiles_qk = batch * 16 * (padded // 16)
    q_tstride = 2048 if batch * length == 1 else query.stride(1)
    k_tstride = 2048 if batch * length == 1 else key.stride(1)
    v_tstride = 4096 if batch * length == 1 else value.stride(1)
    launch(
        _pack_and_scale_bf16,
        min(56, tiles_qk),
        (query, key, value, beta_p, token_decay, tail_decay, q_b, k_b, wk_b, wv_b, dk_in_b, sq_b, kt_b),
        (bool(use_qk_l2norm_in_kernel), ),
        dimensions=(tiles_qk, length, padded, query.stride(0), q_tstride, key.stride(0), k_tstride, value.stride(0),
                    v_tstride, value.stride(2)),
    )

    sys_f = torch.empty((batch, 32, chunks, 64, 64), dtype=torch.float32, device=dev)
    attn_f = torch.empty_like(sys_f)
    launch(_gram_products_bf16_gqa, min(28, total), (q_b, k_b, wk_b, sys_f, attn_f), (), dimensions=(total, chunks))

    attn_b = torch.empty((batch, 32, chunks, 64, 64), dtype=torch.bfloat16, device=dev)
    inv_b = torch.empty_like(attn_b)
    launch(
        _scale_and_invert_bf16,
        min(56, total),
        (sys_f, attn_f, attn_b, inv_b, cumulative, _causal_bits(dev), transpose_indices(dev, 64, 64), _eye64(dev, cur)),
        (),
        dimensions=(total, ),
    )

    v_f = torch.empty((batch, 32, chunks, 64, 128), dtype=torch.float32, device=dev)
    dk_b = torch.empty_like(wk_b)
    launch(_apply_inverse_bf16, min(28, total), (inv_b, wv_b, dk_in_b, v_f, dk_b), (), dimensions=(total, ))

    has_init = initial_state is not None
    init_f = initial_state.to(torch.float32, memory_format=torch.contiguous_format) if has_init else v_f
    inplace = bool(kwargs.get("pyasc_inplace_state", False))
    if inplace and has_init and init_f.data_ptr() == initial_state.data_ptr():
        final_st = initial_state
    else:
        final_st = torch.empty((batch, 32, 128, 128), dtype=torch.float32, device=dev)

    direct_out = (pyasc_out is not None and pyasc_out.is_contiguous() and pyasc_out.dtype == torch.bfloat16
                  and pyasc_out.shape == (batch, length, 32, 128))
    out = pyasc_out if direct_out else value.new_empty((batch, length, 32, 128))

    ws_pred, ws_corr, ws_delta, ws_st_b = _get_ws(dev, cur)
    decay_c = chunk_decay.contiguous()
    cores = min(28, groups)
    tensors = (dk_b, sq_b, attn_b, kt_b, v_f, decay_c, init_f, final_st, out, ws_pred, ws_corr, ws_delta, ws_st_b)
    _launch_mix(_mix_scan_and_out_bf16, cores, tensors, (has_init, ), dimensions=(groups, chunks, length, cores))

    if pyasc_out is not None and not direct_out:
        pyasc_out.copy_(out)
        out = pyasc_out
    return out, final_st if output_final_state else None
