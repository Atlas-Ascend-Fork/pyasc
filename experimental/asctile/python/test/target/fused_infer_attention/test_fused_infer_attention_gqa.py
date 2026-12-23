# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
Fused Infer Grouped Query Attention
"""

from asc.experimental import asctile
import pytest
import torch

from .reference import flash_attention_reference


@asctile.jit
def bmm1(q_part, k_part):
    s1_batch, D = q_part.shape
    step2, _ = k_part.shape
    l0q = asctile.copy(q_part, [0, 0], [s1_batch, D], location=asctile.TensorLocation.L0A)
    l0k = asctile.copy(k_part, [0, 0], [D, step2], location=asctile.TensorLocation.L0B)
    return asctile.matmul(l0q, l0k)


@asctile.jit
def online_softmax(attn_weight, softmax_max, softmax_d, scale_factor: asctile.ConstExpr, dtype: asctile.ConstExpr):
    s1_batch, step2 = attn_weight.shape
    scaled_weight = attn_weight * scale_factor
    max_tmp = asctile.reduce_max(scaled_weight, 1)
    x_max = asctile.maximum(softmax_max, max_tmp)
    exp_max = asctile.exp(softmax_max - x_max)
    x_exp = asctile.exp(scaled_weight - x_max.reshape(s1_batch, 1).broadcast_to(s1_batch, step2))
    softmax_d = exp_max * softmax_d + asctile.reduce_sum(x_exp, 1)
    p16 = x_exp.to(dtype)
    l1p = asctile.copy(p16, location=asctile.TensorLocation.L1)
    return exp_max, x_max, softmax_d, l1p


@asctile.jit
def bmm2(l1p, l1v):
    s1_batch, step2 = l1p.shape
    _, D = l1v.shape
    l0p = asctile.copy(l1p, [0, 0], [s1_batch, step2], location=asctile.TensorLocation.L0A)
    l0v = asctile.copy(l1v, [0, 0], [step2, D], location=asctile.TensorLocation.L0B)
    return asctile.matmul(l0p, l0v)


@asctile.jit(cv_ratio=2, reuse_alloc=True, vf_fusion=True)
def fused_infer_attention_gqa(q_ptr: asctile.GlobalAddress, k_ptr: asctile.GlobalAddress, v_ptr: asctile.GlobalAddress,
                              o_ptr: asctile.GlobalAddress, bt_ptr: asctile.GlobalAddress,
                              actual_seq_kv_ptr: asctile.GlobalAddress, lse_ptr: asctile.GlobalAddress,
                              B: asctile.ConstExpr, S1: asctile.ConstExpr, S2: asctile.ConstExpr, N: asctile.ConstExpr,
                              N_kv: asctile.ConstExpr, D: asctile.ConstExpr, dtype: asctile.ConstExpr,
                              scale_factor: asctile.ConstExpr, step1: asctile.ConstExpr, step2: asctile.ConstExpr,
                              g_group: asctile.ConstExpr, s2_unroll: asctile.ConstExpr, kv_cache: asctile.ConstExpr,
                              block_size: asctile.ConstExpr, pages_per_batch: asctile.ConstExpr,
                              is_pa: asctile.ConstExpr, use_actual_len: asctile.ConstExpr,
                              kv_left_pad: asctile.ConstExpr, write_lse: asctile.ConstExpr):
    q_gm = asctile.global_tensor(q_ptr, [B * N * S1, D], l2_cache=False)
    if is_pa:
        # Paged KV cache, BBH layout: [B*pages_per_batch, block_size, N_kv*D] flattened to rows.
        k_gm = asctile.global_tensor(k_ptr, [B * pages_per_batch * block_size, N_kv * D], l2_cache=kv_cache)
        v_gm = asctile.global_tensor(v_ptr, [B * pages_per_batch * block_size, N_kv * D], l2_cache=kv_cache)
        bt_gm = asctile.global_tensor(bt_ptr, [B * pages_per_batch])
    else:
        k_gm = asctile.global_tensor(k_ptr, [B * N_kv * S2, D], l2_cache=kv_cache)
        v_gm = asctile.global_tensor(v_ptr, [B * N_kv * S2, D], l2_cache=kv_cache)
    if use_actual_len:
        aseq_gm = asctile.global_tensor(actual_seq_kv_ptr, [B])
    o_gm = asctile.global_tensor(o_ptr, [B * N * S1, D])
    if write_lse:
        # softmax_lse is [B, N, S1] fp32, laid out exactly like the [B*N*S1, D] row axis.
        lse_gm = asctile.global_tensor(lse_ptr, [B * N * S1])

    # O accumulator is zero-initialized in UB; the first S2 step has exp_max == 0, so
    # o = o * exp_max + P@V reduces to o = P@V (same as CANN's first-step copy).
    N_repeats = N // N_kv
    g_chunks = N_repeats // g_group
    s1_batch = g_group * step1

    start = asctile.block_idx() / asctile.sub_block_num()
    total_tasks = asctile.ceildiv(B * N, g_group)
    step = asctile.block_num()

    for task in asctile.range(start, total_tasks, step, unroll_factor=1):
        g_chunk = task % g_chunks
        kv_task = task // g_chunks
        n_kv_local = kv_task % N_kv
        b_idx = kv_task // N_kv
        n_kv = b_idx * N_kv + n_kv_local
        g_start = g_chunk * g_group
        q_row = (b_idx * N + n_kv_local * N_repeats + g_start) * S1

        # Q tile: L1-resident for the whole task, reused by every S2 step.
        q_part = asctile.copy_in(q_gm, [q_row, 0], [s1_batch, D], location=asctile.TensorLocation.L1)

        # Online-softmax row statistics for this sub-block's half of the rows and
        # the O accumulator, all UB-resident for the whole task.
        with asctile.cv_strategy(asctile.DistribMode.SplitByM):
            softmax_max = asctile.full([s1_batch], -1e10, dtype=asctile.float32)
            softmax_d = asctile.zeros([s1_batch], dtype=asctile.float32)
            o = asctile.zeros([s1_batch, D], dtype=asctile.float32)

        # Main K/V tiles (per-batch length when use_actual_len).
        if use_actual_len:
            kv_len = asctile.copy_in(aseq_gm, [b_idx])
            s2_tiles = (kv_len + (step2 - 1)) // step2
        else:
            s2_tiles = asctile.ceildiv(S2, step2)
        for j in asctile.range(s2_tiles, unroll_factor=s2_unroll):
            if is_pa:
                # step2 == block_size: one logical S2 tile maps to exactly one physical page.
                page = asctile.copy_in(bt_gm, [b_idx * pages_per_batch + kv_left_pad // block_size + j])
                row = page * block_size
                col = n_kv_local * D
                k_part = asctile.copy_in(k_gm, [row, col], [step2, D], location=asctile.TensorLocation.L1).transpose()
                l1v = asctile.copy_in(v_gm, [row, col], [step2, D], location=asctile.TensorLocation.L1)
            else:
                s2 = n_kv * S2 + kv_left_pad + j * step2
                k_part = asctile.copy_in(k_gm, [s2, 0], [step2, D], location=asctile.TensorLocation.L1).transpose()
                l1v = asctile.copy_in(v_gm, [s2, 0], [step2, D], location=asctile.TensorLocation.L1)
            qk = bmm1(q_part, k_part)
            with asctile.cv_strategy(asctile.DistribMode.SplitByM):
                attn_weight = asctile.copy(qk, location=asctile.TensorLocation.UB)
                exp_max, softmax_max, softmax_d, l1p = online_softmax(attn_weight, softmax_max, softmax_d, scale_factor,
                                                                      dtype)
            pv = bmm2(l1p, l1v)
            with asctile.cv_strategy(asctile.DistribMode.SplitByM):
                mm_res = asctile.copy(pv, location=asctile.TensorLocation.UB)
                o = o * exp_max.reshape(s1_batch, 1).broadcast_to(s1_batch, D) + mm_res

        # Final normalize: each sub-block owns the rows [q_row + s1_batch * sb, q_row + s1_batch * (sb + 1) // 2];
        # The fp16 cast is done after the fixpipe copies, on the UB tensor.
        with asctile.cv_strategy(asctile.DistribMode.SplitByM):
            update = o / softmax_d.reshape(s1_batch, 1).broadcast_to(s1_batch, D)
            asctile.copy_out(update.to(dtype), o_gm, [q_row, 0])
            if write_lse:
                # lse = log(sum) + max (logsumexp of the scaled logits); invalid rows -> +inf.
                lse = asctile.log(softmax_d) + softmax_max
                lse = asctile.where(softmax_d > 0, lse, 3e99)
                asctile.copy_out(lse, lse_gm, [q_row])


# Q: [B, S1, N, D]
# V,K: [B, S2, N_k, D]
# yapf: disable
test_cases = [
    pytest.param(36, ([128, 8, 1, 128], [128, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B128-N8-S1-1-S2-4096-D128"),
    pytest.param(36, ([192, 8, 1, 128], [192, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B192-N8-S1-1-S2-4096-D128"),
    pytest.param(36, ([256, 8, 1, 128], [256, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B256-N8-S1-1-S2-4096-D128"),
    pytest.param(36, ([64, 8, 1, 128], [64, 1, 8192, 128], "BNSD"), torch.bfloat16, id="B64-N8-S1-1-S2-8192-D128"),
    pytest.param(36, ([64, 8, 1, 128], [64, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B64-N8-S1-1-S2-4096-D128"),
    pytest.param(36, ([384, 8, 1, 128], [384, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B384-N8-S1-1-S2-4096-D128"),
    pytest.param(36, ([192, 16, 1, 128], [192, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B192-N16-S1-1-S2-4096-D128"),
    pytest.param(36, ([256, 16, 1, 128], [256, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B256-N16-S1-1-S2-4096-D128"),
    pytest.param(36, ([320, 16, 1, 128], [320, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B320-N16-S1-1-S2-4096-D128"),
    pytest.param(36, ([384, 16, 1, 128], [384, 1, 4096, 128], "BNSD"), torch.bfloat16, id="B384-N16-S1-1-S2-4096-D128"),
]
# yapf: enable


@pytest.mark.parametrize("block_num, input_shapes, torch_dtype", test_cases)
def test_fused_infer_attention_gqa(profiler, runs, block_num, input_shapes, torch_dtype, compile_only):
    q_shape, v_shape, layout = input_shapes
    if layout == "BNSD":
        B, N, S1, D = q_shape
        N_kv, S2 = v_shape[1:3]
    elif layout == "BSND":
        B, S1, N, D = q_shape
        S2, N_kv = v_shape[1:3]
    else:
        raise RuntimeError("Wrong layout: " + layout)
    assert v_shape[0] == B and v_shape[3] == D
    block_size = 128
    s2_unroll = 2
    g_group = N * S1
    assert S2 % block_size == 0
    pages_per_batch = S2 // block_size
    assert torch_dtype in (torch.float16, torch.bfloat16)
    asctile_dtype = asctile.bfloat16 if torch_dtype == torch.bfloat16 else asctile.float16
    # ttk Group A testcases use scale = 1/sqrt(D).
    scale_factor = 0.08838834764831843
    step1, step2 = S1, block_size

    q = torch.randn(B, N, S1, D, dtype=torch_dtype)
    num_pages = B * pages_per_batch
    k_cache = torch.randn(num_pages, block_size, N_kv * D, dtype=torch_dtype)
    v_cache = torch.randn(num_pages, block_size, N_kv * D, dtype=torch_dtype)

    # random per-batch page permutation; the block table stores physical page ids
    base = torch.arange(B, dtype=torch.int32).view(B, 1) * pages_per_batch
    perm = torch.argsort(torch.rand(B, pages_per_batch), dim=1).to(torch.int32)
    bt = (base + perm).contiguous()

    def gather(cache):
        d = cache[bt.long()]  # [B, P, bs, N_kv*D]
        d = d.view(B, pages_per_batch, block_size, N_kv, D)
        d = d.permute(0, 3, 1, 2, 4).reshape(B, N_kv, S2, D)  # [B, N_kv, S2, D]
        return d.contiguous()

    k_dense = gather(k_cache)
    v_dense = gather(v_cache)
    k_flat = k_cache.reshape(num_pages * block_size, N_kv * D)
    v_flat = v_cache.reshape(num_pages * block_size, N_kv * D)

    o = torch.zeros(B, N, S1, D, dtype=torch_dtype)
    aseq_kv = torch.full((B, ), S2, dtype=torch.int64)
    lse_dummy = torch.zeros(1, dtype=torch.float32)

    with profiler.profile():
        for _ in range(runs):
            fused_infer_attention_gqa[block_num](q, k_flat, v_flat, o, bt, aseq_kv, lse_dummy, B, S1, S2, N, N_kv, D,
                                                 asctile_dtype, scale_factor, step1, step2, g_group, s2_unroll, False,
                                                 block_size, pages_per_batch, True, True, 0, False)
    if compile_only:
        return
    o_ref = flash_attention_reference(q, k_dense, v_dense, scale_factor).to(torch_dtype)
    torch.testing.assert_close(o, o_ref, atol=5e-3, rtol=5e-3)
