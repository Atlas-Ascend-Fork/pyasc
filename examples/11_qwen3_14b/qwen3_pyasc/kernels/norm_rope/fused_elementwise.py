# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Scale QKV, normalize Q/K heads and apply RoPE in one AIV launch.

FP32 intermediate values and the native reduction/rounding order are kept.
Every row completes its DMA reads/writes before another row reuses its UB.
"""
import torch
import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.norm_rope.native_norm import _rmsnorm_native_kernel, _check
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _offsets, _workspace
from qwen3_pyasc.kernels.gemm.grouped_linear import project_group


@asc.jit
def norm_rope_head(x: asc.GlobalAddress, gamma: asc.GlobalAddress, inv: asc.GlobalAddress, cos: asc.GlobalAddress,
                   sin: asc.GlobalAddress, pos: asc.GlobalAddress, y: asc.GlobalAddress, token: int, offset: int,
                   eps: asc.ConstExpr[float], first: asc.ConstExpr[bool]):
    a, g, iv, c, s, p, out = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                              asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    a.set_global_buffer(x)
    g.set_global_buffer(gamma)
    iv.set_global_buffer(inv)
    c.set_global_buffer(cos)
    s.set_global_buffer(sin)
    p.set_global_buffer(pos)
    out.set_global_buffer(y)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, iv)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, p)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)
    factor = iv.get_value(token * 8)
    position = p.get_value(token)
    asc.set_flag(asc.HardEvent.S_MTE2)
    asc.wait_flag(asc.HardEvent.S_MTE2)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 128)
    gamma_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 512, 128)
    weighted = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, 128)
    squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1536, 128)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, 128)
    variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2560, 8)
    inverse = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2592, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2624, 8)
    cosine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2656, 128)
    sine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3168, 128)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 3680, 128)
    half_tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4192, 64)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 4448, 128)
    asc.data_copy(source, a[offset:], count=128)
    asc.data_copy(gamma_local, g, count=128)
    asc.data_copy(cosine, c[position * 128:], count=128)
    asc.data_copy(sine, s[position * 128:], count=128)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    asc.muls(source, source, factor, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(squares, source, source, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(scratch, squares, squares[64:], count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                         src_rep_stride=8)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    total = token.cast(asc.float32) * 0.0 + variance.get_value(0)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    asc.duplicate(variance, total, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(variance, variance, 1.0 / 128, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(variance, variance, eps, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sqrt(variance, variance, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(ones, 1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(inverse, ones, variance, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    norm = inverse.get_value(0)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    if first:
        asc.mul(weighted, source, gamma_local, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(weighted, weighted, norm, count=128)
    else:
        asc.muls(weighted, source, norm, count=128)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(weighted, weighted, gamma_local, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(result, weighted, cosine, count=64)
    asc.mul(half_tmp, weighted[64:], sine, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(result, result, half_tmp, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(result[64:], weighted[64:], cosine[64:], count=64)
    asc.mul(half_tmp, weighted, sine[64:], count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(result[64:], result[64:], half_tmp, count=64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(rounded, result, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(out[offset:], rounded, count=128)
    # Local storage is shared by Q, K and V helpers across row iterations.
    # PIPE_ALL alone does not establish these cross-pipeline dependencies.
    asc.set_flag(asc.HardEvent.MTE3_V)
    asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.set_flag(asc.HardEvent.MTE3_MTE2)
    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def scale_v_head(v: asc.GlobalAddress, inv: asc.GlobalAddress, out: asc.GlobalAddress, token: int, offset: int):
    a, iv, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(v)
    iv.set_global_buffer(inv)
    y.set_global_buffer(out)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, iv)
    asc.set_flag(asc.HardEvent.MTE2_S)
    asc.wait_flag(asc.HardEvent.MTE2_S)
    factor = iv.get_value(token * 8)
    asc.set_flag(asc.HardEvent.S_MTE2)
    asc.wait_flag(asc.HardEvent.S_MTE2)
    local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 128)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 512, 128)
    asc.data_copy(local, a[offset:], count=128)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    asc.muls(local, local, factor, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(rounded, local, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(y[offset:], rounded, count=128)
    # Local storage is shared by Q, K and V helpers across row iterations.
    # PIPE_ALL alone does not establish these cross-pipeline dependencies.
    asc.set_flag(asc.HardEvent.MTE3_V)
    asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.set_flag(asc.HardEvent.MTE3_MTE2)
    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _qkv_post_kernel(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, qg: asc.GlobalAddress,
                     kg: asc.GlobalAddress, inv: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
                     pos: asc.GlobalAddress, qo: asc.GlobalAddress, ko: asc.GlobalAddress, vo: asc.GlobalAddress,
                     tokens: int, qh: asc.ConstExpr[int], kh: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                     first: asc.ConstExpr[bool]):
    for row in asc.range(asc.get_block_idx(), tokens * (qh + 2 * kh), asc.get_block_num()):
        token = row // (qh + 2 * kh)
        head = row % (qh + 2 * kh)
        if head < qh:
            norm_rope_head(q, qg, inv, cos, sin, pos, qo, token, (token * qh + head) * 128, eps, first)
        elif head < qh + kh:
            norm_rope_head(k, kg, inv, cos, sin, pos, ko, token, (token * kh + head - qh) * 128, eps, first)
        else:
            scale_v_head(v, inv, vo, token, (token * kh + head - qh - kh) * 128)


def post_qkv(q, k, v, inverse, qgamma, kgamma, cos, sin, pos, cfg, mode):
    if cfg.head_dim != 128:
        raise ValueError('fused QKV postprocessing requires head_dim=128')
    rows = q.shape[0]
    qo = torch.empty((rows, cfg.num_attention_heads, 128), dtype=torch.bfloat16, device=q.device)
    ko = torch.empty((rows, cfg.num_key_value_heads, 128), dtype=torch.bfloat16, device=q.device)
    vo = torch.empty_like(ko)
    launch(_qkv_post_kernel, min(32, rows * (cfg.num_attention_heads + 2 * cfg.num_key_value_heads)), q.device, q, k, v,
           qgamma, kgamma, inverse, cos, sin, pos, qo, ko, vo, rows, cfg.num_attention_heads, cfg.num_key_value_heads,
           cfg.rms_norm_eps, mode == 'decode')
    return qo, ko, vo


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _norm_pad_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, y: asc.GlobalAddress, inv: asc.GlobalAddress,
                     rows: int, padded: int, hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int],
                     eps: asc.ConstExpr[float]):
    _rmsnorm_native_kernel(x, gamma, y, inv, rows, hidden, chunk, eps, True, False, False)
    out = asc.GlobalTensor()
    out.set_global_buffer(y)
    zero = asc.LocalTensor(y.dtype, asc.TPosition.VECCALC, 0, 4096)
    for row in asc.range(rows + asc.get_block_idx(), padded, asc.get_block_num()):
        for col in asc.range(0, hidden, 4096):
            count = (hidden - col).min(4096)
            asc.duplicate(zero, 0.0, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(out[row * hidden + col:], zero, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True)
def _tail_o_kernel(x: asc.GlobalAddress, w: asc.GlobalAddress, out: asc.GlobalAddress, scratch: asc.GlobalAddress,
                   t: asc.adv.TCubeTiling, actual: int):
    if asc.ascend_is_aic():
        a, b, c = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        a.set_global_buffer(x)
        b.set_global_buffer(w)
        c.set_global_buffer(out)
        pipe = asc.TPipe()
        mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
                            b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, b.dtype, False),
                            c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                 c.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                                   asc.float32))
        asc.adv.register_matmul(pipe, scratch, mm, t)
        mb = t.m.ceildiv(t.single_core_m)
        for tile in asc.range(asc.get_block_idx(), mb * t.n.ceildiv(t.single_core_n), t.used_core_num):
            ao, bo, co, unused, tm, tn = _offsets(t, tile, False)
            remain = actual - (tile % mb) * t.single_core_m
            if remain > 0:
                mm.set_org_shape(t.m, t.n, t.k_a, t.k_b)
                mm.set_tensor_a(a[ao:], False)
                mm.set_tensor_b(b[bo:], False)
                mm.set_tail(tm.min(remain), tn)
                mm.iterate_all(c[co:])
        mm.end()
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def norm_pad(x, gamma, eps=1e-6):
    rows, hidden, chunk = _check(x, gamma, eps, 256)
    padded = (rows + 15) // 16 * 16
    out = torch.empty((padded, hidden), dtype=torch.bfloat16, device=x.device)
    inv = torch.empty((rows, 8), dtype=torch.float32, device=x.device)
    launch(_norm_pad_kernel, min(32, padded), x.device, x, gamma, out, inv, rows, padded, hidden, chunk, eps)
    logical = out[:rows]
    logical._qwen_padded_input = out
    return logical, inv


def prepared_projections(x, weights):
    prepared = getattr(x, '_qwen_padded_input', None)
    if prepared is None:
        return project_group(x, weights)
    expected = ((x.shape[0] + 15) // 16 * 16, x.shape[1])
    if prepared.shape != expected or prepared.data_ptr() != x.data_ptr():
        raise ValueError('invalid prepared projection input')
    return tuple(y[:x.shape[0]] for y in project_group(prepared, weights))


def linear_o(x, weight):
    rows, k = x.shape
    n = weight.shape[1]
    m = (rows + 15) // 16 * 16
    t = _build_tiling(m, n, k, False, False, torch.float32)
    readonly_launch_argument(t)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    launch(_tail_o_kernel, t.used_core_num, x.device, x, weight, out, _workspace(x.device), t, rows)
    return out[:rows]
