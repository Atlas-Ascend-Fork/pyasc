# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Scale the five DeltaNet FP32 chunk operands with one vector launch."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config
from .chunk_layout import transpose_indices
from ..runtime.launch import launch


@lru_cache(maxsize=4)
def _prefix_offsets(device):
    # Each stage broadcasts the prefix from the left half of a power-of-two group.
    lanes = torch.arange(512, dtype=torch.int32)
    stages = []
    for shift in (1, 2, 4, 8, 16, 32):
        local = lanes % (2 * shift)
        stages.append(torch.where(local >= shift, lanes - local + shift - 1, 512))
    last = lanes - lanes % 64 + 63
    return (torch.cat((*stages, last, last[::64])) * 4).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _chunk_rates(src: asc.GlobalAddress, gather_indices: asc.GlobalAddress, cumulative: asc.GlobalAddress,
                 tokens: asc.GlobalAddress, tails: asc.GlobalAddress, last: asc.GlobalAddress):
    block = asc.get_block_idx()
    inp, indices, sums = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    exp_sum, exp_tail, final = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(src + block * 512)
    indices.set_global_buffer(gather_indices)
    sums.set_global_buffer(cumulative + block * 512)
    exp_sum.set_global_buffer(tokens + block * 512)
    exp_tail.set_global_buffer(tails + block * 512)
    final.set_global_buffer(last + block * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (22528 B; 8 chunks x 64 tokens = 512 elems, 6-stage Hillis-Steele prefix sum):
    #   fp32 prefix(512+16 zero pad), tmp(512), token(512), ends(16); i32 offsets[1568:] (3592 gather indices).
    pipe.init_buffer(buf, 22528)
    prefix = buf.get(asc.float32)
    tmp, token, ends = prefix[528:], prefix[1040:], prefix[1552:]
    offsets = buf.get(asc.int32)[1568:]
    asc.data_copy(prefix, inp, count=512)
    asc.data_copy(offsets, indices, count=3592)
    asc.duplicate(prefix[512:], 0.0, count=8)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    for stage in asc.static_range(6):
        asc.gather(tmp, prefix, offsets[stage * 512:].reinterpret_cast(asc.uint32), 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(prefix, prefix, tmp, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(tmp, prefix, offsets[3072:].reinterpret_cast(asc.uint32), 0, count=512)
    asc.exp(token, prefix, count=512)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(tmp, tmp, prefix, count=512)
    asc.gather(ends, token, offsets[3584:].reinterpret_cast(asc.uint32), 0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(tmp, tmp, count=512)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(sums, prefix, count=512)
    asc.data_copy(exp_sum, token, count=512)
    asc.data_copy(exp_tail, tmp, count=512)
    asc.data_copy(final, ends, count=8)


def chunk_rates(decay):
    # A head-major view can retain the token-major strides of the FP32 gate projection.
    decay = decay.contiguous()
    cumulative, token, tail = (torch.empty_like(decay) for _ in range(3))
    last = decay.new_empty((*decay.shape[:-1], 1, 1))
    rows = decay.reshape(-1, 64)
    for start in range(0, len(rows), 8 * 65535):
        count = min(len(rows) - start, 8 * 65535)
        outputs = [t.view(-1, 64)[start:] for t in (cumulative, token, tail)]
        launch(_chunk_rates, count // 8, (rows[start:], _prefix_offsets(decay.device), *outputs, last.view(-1)[start:]),
               ())
    return cumulative, token, tail, last


@asc.jit
def _rows_mul(out, src, broadcast):
    for half in asc.static_range(2):
        asc.mul(out[half * 64:], src[half * 64:], broadcast, mask=64, repeat_times=16,
                repeat_params=asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scale_chunk_rows(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, beta: asc.GlobalAddress,
                      token_decay: asc.GlobalAddress, tail_decay: asc.GlobalAddress, weighted_k: asc.GlobalAddress,
                      weighted_v: asc.GlobalAddress, decayed_k: asc.GlobalAddress, scan_q: asc.GlobalAddress,
                      scan_k: asc.GlobalAddress, permutation: asc.GlobalAddress, first: int, length: int, padded: int,
                      batch_stride: int, token_stride: int, head_stride: int, strided_values: asc.ConstExpr[bool]):
    tile = first + asc.get_block_idx()
    offset = tile * 2048
    qi, ki, vi = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bi, ti, ei = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    wk, wv, dk, sq, sk = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    qi.set_global_buffer(q + offset)
    ki.set_global_buffer(k + offset)
    if strided_values:
        token = tile % (padded // 16) * 16
        head = tile // (padded // 16) % 32
        batch = tile // (padded * 2)
        valid = (length - token).max(0).min(16)
        vi.set_global_buffer(v + batch * batch_stride + token * token_stride + head * head_stride)
    else:
        vi.set_global_buffer(v + offset)
    bi.set_global_buffer(beta + tile * 16)
    ti.set_global_buffer(token_decay + tile * 16)
    ei.set_global_buffer(tail_decay + tile * 16)
    wk.set_global_buffer(weighted_k + offset)
    wv.set_global_buffer(weighted_v + offset)
    dk.set_global_buffer(decayed_k + offset)
    sq.set_global_buffer(scan_q + offset)
    sk.set_global_buffer(scan_k + tile // 4 * 8192 + tile % 4 * 16)
    order = asc.GlobalTensor()
    order.set_global_buffer(permutation)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (79552 B; 16-tok x 128 dim = 2048 elems): fp32 Q/K/V/WK/WV/DK/SQ/SK (8x2048), rates(48),
    # wide(384), optional raw bf16 at [33632..] (2048 bf16), u32 offsets[17840:] (2048 transpose indices).
    pipe.init_buffer(buf, 79552)
    Q = buf.get(asc.float32)
    K, V = Q[2048:], Q[4096:]
    WK, WV, DK, SQ, SK = Q[6144:], Q[8192:], Q[10240:], Q[12288:], Q[14336:]
    rates = Q[16384:]
    wide = rates[48:]
    offsets = buf.get(asc.uint32)[17840:]
    asc.data_copy(offsets, order, count=2048)
    asc.data_copy(Q, qi, count=2048)
    asc.data_copy(K, ki, count=2048)
    if strided_values:
        raw = buf.get(asc.bfloat16)[33632:]
        if valid:
            asc.data_copy(
                raw, vi, asc.DataCopyParams(valid.cast(asc.uint16), 8, ((token_stride - 128) // 16).cast(asc.uint16),
                                            0))
        if valid < 16:
            asc.duplicate(V[valid * 128:], 0.0, count=(16 - valid) * 128)
    else:
        asc.data_copy(V, vi, count=2048)
    asc.data_copy(rates, bi, count=16)
    asc.data_copy(rates[16:], ti, count=16)
    asc.data_copy(rates[32:], ei, count=16)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if strided_values:
        if valid:
            asc.cast(V, raw, asc.RoundMode.CAST_NONE, count=valid * 128)
    asc.brcb(wide, rates, repeat_times=6, repeat_params=asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _rows_mul(WK, K, wide)
    _rows_mul(WV, V, wide)
    _rows_mul(SQ, Q, wide[128:])
    _rows_mul(SK, K, wide[256:])
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    _rows_mul(DK, WK, wide[128:])
    # Pack sixteen adjacent token columns for each of the 128 key components.
    asc.gather(Q, SK, offsets, 0, count=2048)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(wk, WK, count=2048)
    asc.data_copy(wv, WV, count=2048)
    asc.data_copy(dk, DK, count=2048)
    asc.data_copy(sq, SQ, count=2048)
    asc.data_copy(sk, Q, asc.DataCopyParams(128, 2, 0, 6))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scale_chunk_rows_persistent(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress,
                                 beta: asc.GlobalAddress, token_decay: asc.GlobalAddress, tail_decay: asc.GlobalAddress,
                                 weighted_k: asc.GlobalAddress, weighted_v: asc.GlobalAddress,
                                 decayed_k: asc.GlobalAddress, scan_q: asc.GlobalAddress, scan_k: asc.GlobalAddress,
                                 permutation: asc.GlobalAddress, blocks: int, length: int, padded: int,
                                 batch_stride: int, token_stride: int, head_stride: int,
                                 strided_values: asc.ConstExpr[bool]):
    qi, ki, vi = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bi, ti, ei = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    wk, wv, dk, sq, sk = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                          asc.GlobalTensor())
    order = asc.GlobalTensor()
    order.set_global_buffer(permutation)

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (151552 B = 148 KiB; 16-token tiles x 128 head_dim = 2048 elems):
    #   [0..58880 B)  u32/fp32: offsets(2048 u32), wide(384 fp32), sk_tmp(2048), ping-pong Q/K/V(3x4096),
    #                           ping-pong rates(2x64=128)
    #   [58880..140800 B) fp32 out_all (2 ping-pong banks x 5 scaled outputs = 2x10240 fp32)
    #   bf16[(12672+2048)*2..]: ping-pong raw_v (2x2048 bf16) when strided_values=True.
    pipe.init_buffer(buf, 151552)
    offsets = buf.get(asc.uint32)
    wide = buf.get(asc.float32)[2048:]
    sk_tmp = wide[384:]
    Q_in = sk_tmp[2048:]
    K_in = Q_in[4096:]
    V_in = K_in[4096:]
    rates = V_in[4096:]
    out_all = rates[128:]
    raw_v = buf.get(asc.bfloat16)[(12672 + 2048) * 2:]

    asc.data_copy(offsets, order, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (blocks - bid).ceildiv(bnum) if blocks > bid else bid * 0
    for it in asc.range(n_it):
        tile = bid + it * bnum
        bank = it % 2
        in_o = bank * 2048
        r_o = bank * 64
        out_o = bank * 10240
        offset = tile * 2048

        qi.set_global_buffer(q + offset)
        ki.set_global_buffer(k + offset)
        bi.set_global_buffer(beta + tile * 16)
        ti.set_global_buffer(token_decay + tile * 16)
        ei.set_global_buffer(tail_decay + tile * 16)
        wk.set_global_buffer(weighted_k + offset)
        wv.set_global_buffer(weighted_v + offset)
        dk.set_global_buffer(decayed_k + offset)
        sq.set_global_buffer(scan_q + offset)
        sk.set_global_buffer(scan_k + (tile // 4) * 8192 + (tile % 4) * 16)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        asc.data_copy(Q_in[in_o:], qi, count=2048)
        asc.data_copy(K_in[in_o:], ki, count=2048)
        valid = tile * 0
        if strided_values:
            token = (tile % (padded // 16)) * 16
            head = (tile // (padded // 16)) % 32
            batch = tile // (padded * 2)
            valid = (length - token).max(0).min(16)
            vi.set_global_buffer(v + batch * batch_stride + token * token_stride + head * head_stride)
            if valid > 0:
                asc.data_copy(
                    raw_v[in_o:], vi,
                    asc.DataCopyParams(valid.cast(asc.uint16), 8, ((token_stride - 128) // 16).cast(asc.uint16), 0))
        else:
            vi.set_global_buffer(v + offset)
            asc.data_copy(V_in[in_o:], vi, count=2048)
        asc.data_copy(rates[r_o:], bi, count=16)
        asc.data_copy(rates[r_o + 16:], ti, count=16)
        asc.data_copy(rates[r_o + 32:], ei, count=16)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        if strided_values:
            if valid > 0:
                asc.cast(V_in, raw_v[in_o:], asc.RoundMode.CAST_NONE, count=valid * 128)
            if valid < 16:
                asc.duplicate(V_in[valid * 128:], 0.0, count=(16 - valid) * 128)
        asc.brcb(wide, rates[r_o:], repeat_times=6, repeat_params=asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        WK = out_all[out_o:]
        WV = WK[2048:]
        DK = WV[2048:]
        SQ = DK[2048:]
        SK_out = SQ[2048:]

        _rows_mul(WK, K_in[in_o:], wide)
        if strided_values:
            _rows_mul(WV, V_in, wide)
        else:
            _rows_mul(WV, V_in[in_o:], wide)
        _rows_mul(SQ, Q_in[in_o:], wide[128:])
        _rows_mul(sk_tmp, K_in[in_o:], wide[256:])
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _rows_mul(DK, WK, wide[128:])
        asc.gather(SK_out, sk_tmp, offsets, 0, count=2048)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(wk, WK, count=2048)
        asc.data_copy(wv, WV, count=2048)
        asc.data_copy(dk, DK, count=2048)
        asc.data_copy(sq, SQ, count=2048)
        asc.data_copy(sk, SK_out, asc.DataCopyParams(128, 2, 0, 6))
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def scale_operands(q, k, v, beta, token_decay, tail_decay):
    outputs = tuple(torch.empty_like(q) for _ in range(5))
    blocks = q.numel() // 2048
    strided = v.ndim == 4
    if strided:
        if v.stride(-1) != 1 or v.stride(1) < 128 or v.stride(1) % 16 or v.stride(1) > 65535 * 16 + 128:
            v = v.contiguous()
        layout = (v.size(1), q.size(2) * 64, *v.stride()[:3])
    else:
        layout = (0, 0, 0, 0, 0)
    if blocks >= 512 and q.numel() < (1 << 31):
        launch(_scale_chunk_rows_persistent, min(56, blocks),
               (q, k, v, beta, token_decay, tail_decay, *outputs, transpose_indices(q.device, 16, 128)), (strided, ),
               dimensions=(blocks, *layout))
    else:
        for first in range(0, blocks, 65535):
            launch(_scale_chunk_rows, min(65535, blocks - first),
                   (q, k, v, beta, token_decay, tail_decay, *outputs, transpose_indices(q.device, 16, 128)),
                   (strided, ), dimensions=(first, *layout))
    scan_key = outputs[-1].view(*q.shape[:-2], 128, 64).transpose(-1, -2)
    return (*outputs[:-1], scan_key)
