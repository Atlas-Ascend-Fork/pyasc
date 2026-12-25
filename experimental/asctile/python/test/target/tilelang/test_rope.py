# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""RoPE, two-launch structure (one launch per tensor, as in tilelang), pure asctile, DIRECT layout.

* x:        one contiguous [heads_per_tile, rot_dim] GM -> UB load of the whole rotary block,
            then two UB -> UB copies (AscendC::DataCopy) split it into the x0/x1 halves
* cos-sin:  one GM -> UB load of the whole mixed cos|sin row, then two UB -> UB copies for cos/sin
* tail:     block at columns [rot_dim:head_size); an unaligned tail_len (e.g. head_size 108,
            rot_dim 32 -> 76 bf16 elements = 152 B) goes through a 32B-padded tile with real_shape

Supported only neox mode: rotate((x[i], x[i + half_d]), (x[i + 1], x[i + 1 + half_d]), ...)
Interleave mode doesn't support: rotate((x[0], x[1]), (x[2], x[3]), ...)
"""

# Reference implementation: https://gitcode.com/cann/ops-tilelang/blob/master/src/cann_ops_tilelang/attention/rope_kernel.py

from asc.experimental import asctile
import pytest
import torch

# per-task UB live-set budget (C310 UB is 248 KiB)
# Reduce the value if the UB would overflow when the vf_fusion flag is enabled
UB_BUDGET_BYTES = 248 * 1024
FP32_BYTES = 4
CS_FP32_ROWS = 2
HALF_D_PF32_TENSORS = 6
UB_ALIGN_BYTES = 32


@asctile.jit(reuse_alloc=True)
def rope_kernel(x_ptr: asctile.GlobalAddress, y_ptr: asctile.GlobalAddress, cs_ptr: asctile.GlobalAddress,
                positions_ptr: asctile.GlobalAddress, seqlen, cache_rows, nheads: asctile.ConstExpr,
                head_tiles: asctile.ConstExpr, heads_per_tile: asctile.ConstExpr, head_size: asctile.ConstExpr,
                rot_dim: asctile.ConstExpr, tail_pad: asctile.ConstExpr, conjugate: asctile.ConstExpr,
                uf_task: asctile.ConstExpr):
    half_d = rot_dim // 2
    tail_len = head_size - rot_dim
    aligned_tail = tail_len == tail_pad
    x_gm = asctile.global_tensor(x_ptr, [seqlen * nheads, head_size])
    y_gm = asctile.global_tensor(y_ptr, [seqlen * nheads, head_size])
    cs_gm = asctile.global_tensor(cs_ptr, [cache_rows, rot_dim])
    pos_gm = asctile.global_tensor(positions_ptr, [seqlen])
    for task in asctile.range(asctile.block_idx(), seqlen * head_tiles, asctile.block_num(), unroll_factor=uf_task):
        token = task // head_tiles
        row = token * nheads + task % head_tiles * heads_per_tile
        position = asctile.copy_in(pos_gm, [token])
        x = asctile.copy_in(x_gm, [row, 0], [heads_per_tile, rot_dim])
        x0 = asctile.copy(x, [0, 0], [heads_per_tile, half_d])
        x1 = asctile.copy(x, [0, half_d], [heads_per_tile, half_d])
        cs = asctile.copy_in(cs_gm, [position, 0], [rot_dim])
        cos = asctile.copy(cs, [0], [half_d])
        sin = asctile.copy(cs, [half_d], [half_d])
        cosb = asctile.broadcast_to(cos, heads_per_tile, half_d)
        sinb = asctile.broadcast_to(sin, heads_per_tile, half_d)
        x0f = x0.to(asctile.float32)
        x1f = x1.to(asctile.float32)
        if conjugate:
            r0 = x0f * cosb + x1f * sinb
            r1 = x1f * cosb - x0f * sinb
        else:
            r0 = x0f * cosb - x1f * sinb
            r1 = x0f * sinb + x1f * cosb
        asctile.copy_out(r0.to(x0.dtype), y_gm, [row, 0])
        asctile.copy_out(r1.to(x1.dtype), y_gm, [row, half_d])
        if tail_len > 0:
            if aligned_tail:
                tail = asctile.copy_in(x_gm, [row, rot_dim], [heads_per_tile, tail_len])
                asctile.copy_out(tail, y_gm, [row, rot_dim])
            else:
                tail = asctile.copy_in(x_gm, [row, rot_dim], [heads_per_tile, tail_pad],
                                       real_shape=[heads_per_tile, tail_len], pad_value=0)
                asctile.copy_out(tail, y_gm, [row, rot_dim], real_shape=[heads_per_tile, tail_len])


def choose_tiling(nheads, head_size, rot_dim, itemsize):
    half_d = rot_dim // 2
    io_bytes = (head_size + rot_dim) * itemsize
    cs_bytes = CS_FP32_ROWS * rot_dim * FP32_BYTES
    fp32_bytes = HALF_D_PF32_TENSORS * half_d * FP32_BYTES
    row_bytes = io_bytes + cs_bytes + fp32_bytes
    max_rows = max(1, UB_BUDGET_BYTES // row_bytes)
    heads_per_tile = min(nheads, max_rows)
    while nheads % heads_per_tile != 0:
        heads_per_tile -= 1
    return heads_per_tile, nheads // heads_per_tile


def rope_one(core_num, positions, x, x_out, nheads, head_size, rot_dim, cos_sin_cache, conjugate, uf_task):
    seqlen = positions.shape[0]
    cache_rows = cos_sin_cache.shape[0]
    heads_per_tile, head_tiles = choose_tiling(nheads, head_size, rot_dim, x.element_size())

    tail_len = head_size - rot_dim
    if tail_len > 0:
        align_items = UB_ALIGN_BYTES // x.element_size()
        tail_pad = asctile.ceildiv(tail_len, align_items) * align_items
    else:
        tail_pad = 1

    y = x if x_out is None else x_out
    rope_kernel[core_num](x, y, cos_sin_cache, positions, seqlen, cache_rows, nheads, head_tiles, heads_per_tile,
                          head_size, rot_dim, tail_pad, conjugate, uf_task)


def rotary_embedding_ref(x, cos, sin, positions, conjugate=False):
    cos_full = cos[positions].unsqueeze(1)
    sin_full = sin[positions].unsqueeze(1)
    if conjugate:
        sin_full = -sin_full
    rot_dim = cos.shape[-1] * 2
    out = torch.empty_like(x)
    out[:, :, rot_dim:] = x[:, :, rot_dim:]
    x_rot = x[:, :, :rot_dim].clone()
    x0 = x_rot[:, :, :rot_dim // 2]
    x1 = x_rot[:, :, rot_dim // 2:]
    x0_res = x0 * cos_full - x1 * sin_full
    x1_res = x0 * sin_full + x1 * cos_full
    x_rot[:, :, :rot_dim // 2] = x0_res
    x_rot[:, :, rot_dim // 2:] = x1_res
    out[:, :, :rot_dim] = x_rot
    return out


def make_inputs(seqlen, heads, head_size, rotary_dim, cache_rows, dtype, positions_dtype):
    data = torch.randn(seqlen, heads, head_size, dtype=dtype)
    cs = torch.randn(cache_rows, rotary_dim, dtype=torch.float32)
    positions = torch.randint(0, cache_rows, (seqlen, ), dtype=positions_dtype)
    return data, cs, positions


def run_case(profiler, runs, core_num, seqlen, nheads, nkvheads, head_size, rotary_dim, dtype, positions_dtype,
             conjugate, out_of_place, cache_rows, uf_task, use_key=True):
    query, cos_sin, positions = make_inputs(seqlen, nheads, head_size, rotary_dim, cache_rows, dtype, positions_dtype)
    key = None
    if use_key:
        key, _, _ = make_inputs(seqlen, nkvheads, head_size, rotary_dim, cache_rows, dtype, positions_dtype)
    cos, sin = cos_sin[:, :rotary_dim // 2], cos_sin[:, rotary_dim // 2:]
    query_out = torch.empty_like(query) if out_of_place else None
    key_out = torch.empty_like(key) if out_of_place and key is not None else None
    query_before = query.clone()
    key_before = None if key is None else key.clone()
    _, rot_dim = cos_sin.shape

    assert positions.ndim == 1 and positions.is_contiguous()
    assert positions.dtype in (torch.int32, torch.int64)
    assert query.ndim == 3 or (query.ndim == 2 and query.shape[1] % head_size == 0)
    assert cos_sin.ndim == 2 and cos_sin.is_contiguous()
    assert cos_sin.dtype == torch.float32
    assert query.dtype in (torch.bfloat16, torch.float32)
    assert rot_dim > 0 and rot_dim % 2 == 0 and rot_dim <= head_size
    align = 32 if query.dtype == torch.bfloat16 else 16
    assert rot_dim % align == 0, f'rot_dim must be a multiple of {align} on the SIMD path'

    def as_3d(t):
        if t.ndim == 2:
            return t.view(seqlen, -1, head_size)
        assert t.shape[2] == head_size
        return t

    def profile_block(src, dst, before):
        if src is None:
            return
        with profiler.profile():
            for _ in range(runs):
                if not out_of_place:
                    src.copy_(before)
                s = as_3d(src)
                d = None if dst is None else as_3d(dst)
                assert s.shape[0] == seqlen and s.is_contiguous()
                if d is not None:
                    assert d.is_contiguous()
                rope_one(core_num, positions, s, d, s.shape[1], head_size, rot_dim, cos_sin, conjugate, uf_task)

    profile_block(query, query_out, query_before)
    profile_block(key, key_out, key_before)

    tolerances = {'atol': 3e-2, 'rtol': 1e-2} if dtype == torch.bfloat16 else {}
    for _, before, source, output in (('query', query_before, query, query_out), ('key', key_before, key, key_out)):
        if source is None:
            continue
        actual = (source if output is None else output)
        expected = rotary_embedding_ref(before, cos, sin, positions, conjugate=conjugate)
        torch.testing.assert_close(actual, expected, **tolerances)
        assert torch.equal(actual[..., rotary_dim:], before[..., rotary_dim:])
        if out_of_place:
            assert torch.equal(source, before)


# yapf: disable
@pytest.mark.parametrize(
    "core_num, seqlen, nheads, nkvheads, head_size, rotary_dim, dtype, positions_dtype, conjugate, out_of_place, cache_rows, use_key, uf_task",
    [
        # Benchmark test cases
        pytest.param(72, 6144, 128, 128, 128, 128, torch.bfloat16, torch.int32, False, True, 24 * 1024, True, 4, id="benchmark"),
        pytest.param(72, 4096, 32, 32, 128, 128, torch.bfloat16, torch.int32, False, True, 32 * 1024, True, 4, id="prefill-llama7b"),
        pytest.param(72, 4096, 64, 8, 128, 128, torch.bfloat16, torch.int32, False, True, 32 * 1024, True, 4, id="prefill-llama70b"),
        pytest.param(72, 4096, 128, 8, 128, 128, torch.bfloat16, torch.int32, False, True, 32 * 1024, True, 4, id="prefill-llama405b"),
        pytest.param(72, 4096, 128, 128, 192, 64, torch.bfloat16, torch.int32, False, True, 32 * 1024, True, 4, id="prefill-deepseek"),
        pytest.param(72, 256, 32, 8, 128, 128, torch.bfloat16, torch.int32, False, True, 32 * 1024, True, 4, id="decode-batch256"),
    ])
# yapf: enable
def test_rope(profiler, runs, core_num, seqlen, nheads, nkvheads, head_size, rotary_dim, dtype, positions_dtype,
              conjugate, out_of_place, cache_rows, use_key, uf_task):
    run_case(profiler, runs, core_num, seqlen, nheads, nkvheads, head_size, rotary_dim, dtype, positions_dtype,
             conjugate, out_of_place, cache_rows, uf_task, use_key=use_key)
