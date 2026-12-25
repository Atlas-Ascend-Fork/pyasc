# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
Port of ``TileKernels/tile_kernels/quant/per_token_cast_asc.py`` -- the Ascend (TileLang) kernel of
the TileKernels repo. The operator reads a (num_tokens, hidden) fp32/bf16 tensor, computes
per-token scaling factors (SF) over groups of 32 channels and writes the quantized e4m3 tensor
plus the SF tensor. Reference semantics (tile_kernels/torch/cast.py, non-rounded path):
    amax = max(|x|) over each 32-channel group, clamped to 1e-4
    sf   = amax / 448.0        (448.0 is the float8_e4m3fn max normal)
    out  = clamp(x * (448.0 / amax), -448.0, 448.0) cast to float8_e4m3fn

Algorithm and tiling replicated 1:1 from the TileKernels Ascend kernel (fp32-value path).
"""

# Reference implementation: https://github.com/deepseek-ai/TileKernels/blob/c1cf914a82e6901c679445f872051ce44ac2cc63/tile_kernels/quant/per_token_cast_asc.py

import math
import os

from asc.experimental import asctile
import pytest
import torch

from ..helpers import CORE_NUM, parametrize_is_static

QUANT_MAX = 448.0  # float8_e4m3fn max normal value
AMAX_CLAMP_MIN = 1e-4  # tile_kernels.config._DEFAULT_CLAMP_MIN_VALUES[('e4m3', False)]
GROUP_SIZE = 32  # TileKernels Ascend: num_per_channels == 32 only. Can also be 16, 64, 128 (TileKernel)
UNROLL_FACTOR = 2  # TileKernels num_stages


def device_core_num():
    override = os.environ.get('ASCTILE_PTC_BLOCK_NUM')
    if override:
        return int(override)
    try:
        from asc.runtime.launcher import Launcher
        core_num = int(Launcher.get_core_num())
        if core_num > 0:
            return core_num
    except Exception:
        pass
    return CORE_NUM


@asctile.jit(reuse_alloc=True)
def per_token_cast_tk(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress, out_sf_ptr: asctile.GlobalAddress,
                      num_tokens, hidden, tile_shape: asctile.ConstExpr, sf_only: asctile.ConstExpr,
                      use_col_major_sf: asctile.ConstExpr, unroll_factor: asctile.ConstExpr):
    x_gm = asctile.global_tensor(x_ptr, [num_tokens, hidden])
    out_gm = asctile.global_tensor(out_ptr, [num_tokens, hidden])
    num_groups = asctile.ceildiv(hidden, GROUP_SIZE)
    if use_col_major_sf:
        out_sf_gm = asctile.global_tensor(out_sf_ptr, [num_groups, num_tokens])
    else:
        out_sf_gm = asctile.global_tensor(out_sf_ptr, [num_tokens, num_groups])
    tile_m = tile_shape[0]
    tile_k = tile_shape[1]
    groups_per_tile = tile_k // GROUP_SIZE
    num_token_tiles = asctile.ceildiv(num_tokens, tile_m)
    num_hidden_tiles = asctile.ceildiv(hidden, tile_k)
    total_tiles = num_token_tiles * num_hidden_tiles

    # Persistent traversal, 1:1 with TileKernels' T.Persistent(group_size=num_hidden_tiles):
    # the linear tile index is strided by the core count (pid = iter * block_num + core_id)
    # and decoded row-major (token outer, hidden inner). Striding by token blocks instead
    # underutilizes the grid whenever there are fewer token blocks than cores.
    for pid in asctile.range(asctile.block_idx(), total_tiles, asctile.block_num(), unroll_factor=unroll_factor):
        pid_token = pid // num_hidden_tiles
        pid_hidden = pid - pid_token * num_hidden_tiles
        row_base = pid_token * tile_m
        col_base = pid_hidden * tile_k
        group_base = pid_hidden * groups_per_tile
        valid_rows = min(tile_m, num_tokens - row_base)
        x = asctile.copy_in(x_gm, [row_base, col_base], [tile_m, tile_k], real_shape=[valid_rows, tile_k],
                            pad_value=0.0)
        grouped = asctile.reshape(x.to(asctile.float32), [tile_m * groups_per_tile, GROUP_SIZE])
        amax = asctile.maximum(asctile.reduce_max(asctile.abs(grouped), 1), AMAX_CLAMP_MIN)
        scale = asctile.reshape(asctile.div(amax, QUANT_MAX), [tile_m, groups_per_tile])
        if use_col_major_sf:
            asctile.copy_out(asctile.transpose(scale), out_sf_gm, [group_base, row_base],
                             real_shape=[groups_per_tile, valid_rows])
        else:
            asctile.copy_out(scale, out_sf_gm, [row_base, group_base], real_shape=[valid_rows, groups_per_tile])
        if not sf_only:
            inv = asctile.reshape(asctile.div(QUANT_MAX, amax), [tile_m * groups_per_tile, 1])
            scaled = asctile.mul(grouped, inv)
            scaled = asctile.minimum(asctile.maximum(scaled, -QUANT_MAX), QUANT_MAX)
            out = scaled.reshape([tile_m, tile_k]).to(asctile.float8_e4m3fn)
            asctile.copy_out(out, out_gm, [row_base, col_base], real_shape=[valid_rows, tile_k])


@asctile.jit(reuse_alloc=True)
def per_token_cast_tk_cast_only(x_ptr: asctile.GlobalAddress, sf_ptr: asctile.GlobalAddress,
                                out_ptr: asctile.GlobalAddress, num_tokens, hidden, tile_shape: asctile.ConstExpr,
                                unroll_factor: asctile.ConstExpr):
    # TileKernels per_token_cast_with_precomputed_sf: quantize with a given row-major fp32 SF
    # (the TileKernels kernel computes inv = 1 / sf and skips the amax pass entirely).
    x_gm = asctile.global_tensor(x_ptr, [num_tokens, hidden])
    sf_gm = asctile.global_tensor(sf_ptr, [num_tokens, asctile.ceildiv(hidden, GROUP_SIZE)])
    out_gm = asctile.global_tensor(out_ptr, [num_tokens, hidden])
    tile_m = tile_shape[0]
    tile_k = tile_shape[1]
    groups_per_tile = tile_k // GROUP_SIZE
    num_token_tiles = asctile.ceildiv(num_tokens, tile_m)
    num_hidden_tiles = asctile.ceildiv(hidden, tile_k)
    total_tiles = num_token_tiles * num_hidden_tiles

    for pid in asctile.range(asctile.block_idx(), total_tiles, asctile.block_num(), unroll_factor=unroll_factor):
        pid_token = pid // num_hidden_tiles
        pid_hidden = pid - pid_token * num_hidden_tiles
        row_base = pid_token * tile_m
        col_base = pid_hidden * tile_k
        group_base = pid_hidden * groups_per_tile
        valid_rows = min(tile_m, num_tokens - row_base)
        x = asctile.copy_in(x_gm, [row_base, col_base], [tile_m, tile_k], real_shape=[valid_rows, tile_k],
                            pad_value=0.0)
        sf = asctile.copy_in(sf_gm, [row_base, group_base], [tile_m, groups_per_tile],
                             real_shape=[valid_rows, groups_per_tile], pad_value=1.0)
        grouped = asctile.reshape(x.to(asctile.float32), [tile_m * groups_per_tile, GROUP_SIZE])
        inv = asctile.reshape(asctile.div(1.0, sf), [tile_m * groups_per_tile, 1])
        scaled = asctile.mul(grouped, inv)
        scaled = asctile.minimum(asctile.maximum(scaled, -QUANT_MAX), QUANT_MAX)
        out = scaled.reshape([tile_m, tile_k]).to(asctile.float8_e4m3fn)
        asctile.copy_out(out, out_gm, [row_base, col_base], real_shape=[valid_rows, tile_k])


@asctile.jit(reuse_alloc=True)
def per_token_cast_tk_prequant(x_ptr: asctile.GlobalAddress, x_sf_ptr: asctile.GlobalAddress,
                               out_ptr: asctile.GlobalAddress, out_sf_ptr: asctile.GlobalAddress, num_tokens, hidden,
                               tile_shape: asctile.ConstExpr, in_sf_token_block: asctile.ConstExpr,
                               use_col_major_sf: asctile.ConstExpr, unroll_factor: asctile.ConstExpr):
    # TileKernels prequant path: dequantize the e4m3 input by its own (in_sf_token_block, 32)
    # fp32 row-major SF, then run a fresh per-(1, 32) cast of the dequantized values.
    x_gm = asctile.global_tensor(x_ptr, [num_tokens, hidden])
    num_groups = asctile.ceildiv(hidden, GROUP_SIZE)
    x_sf_gm = asctile.global_tensor(x_sf_ptr, [asctile.ceildiv(num_tokens, in_sf_token_block), num_groups])
    out_gm = asctile.global_tensor(out_ptr, [num_tokens, hidden])
    if use_col_major_sf:
        out_sf_gm = asctile.global_tensor(out_sf_ptr, [num_groups, num_tokens])
    else:
        out_sf_gm = asctile.global_tensor(out_sf_ptr, [num_tokens, num_groups])
    tile_m = tile_shape[0]
    tile_k = tile_shape[1]
    groups_per_tile = tile_k // GROUP_SIZE
    num_token_tiles = asctile.ceildiv(num_tokens, tile_m)
    num_hidden_tiles = asctile.ceildiv(hidden, tile_k)
    total_tiles = num_token_tiles * num_hidden_tiles

    for pid in asctile.range(asctile.block_idx(), total_tiles, asctile.block_num(), unroll_factor=unroll_factor):
        pid_token = pid // num_hidden_tiles
        pid_hidden = pid - pid_token * num_hidden_tiles
        row_base = pid_token * tile_m
        col_base = pid_hidden * tile_k
        group_base = pid_hidden * groups_per_tile
        valid_rows = min(tile_m, num_tokens - row_base)
        # The x tile never straddles an input-SF row (in_sf_token_block % tile_m == 0).
        sf_row = row_base // in_sf_token_block
        x = asctile.copy_in(x_gm, [row_base, col_base], [tile_m, tile_k], real_shape=[valid_rows, tile_k],
                            pad_value=0.0)
        sf_in = asctile.copy_in(x_sf_gm, [sf_row, group_base], [1, groups_per_tile])
        grouped = asctile.reshape(x.to(asctile.float32), [tile_m * groups_per_tile, GROUP_SIZE])
        # Dequantize: x * input SF, broadcast over the tile rows and the group channels.
        sf_rows = asctile.reshape(asctile.broadcast_to(sf_in, tile_m, groups_per_tile), [tile_m * groups_per_tile, 1])
        values = asctile.mul(grouped, sf_rows)
        amax = asctile.maximum(asctile.reduce_max(asctile.abs(values), 1), AMAX_CLAMP_MIN)
        scale = asctile.reshape(asctile.div(amax, QUANT_MAX), [tile_m, groups_per_tile])
        if use_col_major_sf:
            asctile.copy_out(asctile.transpose(scale), out_sf_gm, [group_base, row_base],
                             real_shape=[groups_per_tile, valid_rows])
        else:
            asctile.copy_out(scale, out_sf_gm, [row_base, group_base], real_shape=[valid_rows, groups_per_tile])
        inv = asctile.reshape(asctile.div(QUANT_MAX, amax), [tile_m * groups_per_tile, 1])
        scaled = asctile.minimum(asctile.maximum(asctile.mul(values, inv), -QUANT_MAX), QUANT_MAX)
        out = scaled.reshape([tile_m, tile_k]).to(asctile.float8_e4m3fn)
        asctile.copy_out(out, out_gm, [row_base, col_base], real_shape=[valid_rows, tile_k])


def tilekernels_tiling(hidden):
    """Tile shape and pipeline depth picked by the TileKernels Ascend kernel, fp32-value path.

    1:1 port of per_token_cast_asc.py: block_m = 32, block_k = gcd(block_k_limit = 512, hidden)
    (the bf16-value path needs round_sf + packed UE8M0 and is not portable), num_stages = 2.
    ASCTILE_PTC_TILE_M shrinks block_m if [block_m, block_k] tiles exceed the physical UB.
    """
    block_m = min(32, max(1, int(os.environ.get('ASCTILE_PTC_TILE_M') or 32)))
    return [block_m, math.gcd(512, hidden)], UNROLL_FACTOR


def torch_per_token_cast(x, group_size=GROUP_SIZE):
    # tile_kernels.torch.cast semantics for fmt='e4m3', block (1, group), non-rounded:
    # amax clamped to 1e-4, sf = amax / 448, out = clamp(x * (448 / amax)) -> e4m3.
    num_tokens, hidden = x.shape
    num_groups = -(-hidden // group_size)
    xf = x.float()
    amax = xf.abs().view(num_tokens, num_groups, group_size).amax(-1).clamp_min(AMAX_CLAMP_MIN)
    scale = amax / QUANT_MAX
    quantized = xf.view(num_tokens, num_groups, group_size) * (QUANT_MAX / amax)[:, :, None]
    quantized = quantized.view(num_tokens, hidden).clamp(-QUANT_MAX, QUANT_MAX).to(torch.float8_e4m3fn)
    return quantized, scale


def torch_cast_with_sf(x, sf, group_size=GROUP_SIZE):
    # tile_kernels.torch.cast(..., sf=...) semantics: quant = x * (1 / sf) -> clamp -> e4m3.
    num_tokens, hidden = x.shape
    num_groups = sf.shape[1]
    inv = sf.float().reciprocal()
    quantized = x.float().view(num_tokens, num_groups, group_size) * inv[:, :, None]
    quantized = quantized.view(num_tokens, hidden).clamp(-QUANT_MAX, QUANT_MAX).to(torch.float8_e4m3fn)
    return quantized


def torch_quantize_2d_blocked(x, t_blk, group_size=GROUP_SIZE):
    # (t_blk, group)-blocked amax quantization (tile_kernels.torch.cast with
    # block_size=(t_blk, group)), non-rounded, fp32 SF: the prequant test input.
    num_tokens, hidden = x.shape
    num_groups = hidden // group_size
    padded = torch.nn.functional.pad(x.float(), (0, 0, 0, (-num_tokens) % t_blk))
    blocks = padded.view(-1, t_blk, num_groups, group_size)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(AMAX_CLAMP_MIN)
    sf = amax / QUANT_MAX
    inv = (QUANT_MAX / amax).repeat_interleave(t_blk, dim=0)
    quantized = blocks.reshape(-1, num_groups, group_size) * inv[:, :, None]
    quantized = quantized.view(-1, hidden)[:num_tokens]
    quantized = quantized.clamp(-QUANT_MAX, QUANT_MAX).to(torch.float8_e4m3fn)
    return quantized, sf


def torch_requant(x_fp8, sf_in, t_blk, group_size=GROUP_SIZE):
    # TileKernels prequant semantics: dequant = x_fp8 * input SF (per (t_blk, group) block),
    # then a fresh per-(1, group) cast of the dequantized values.
    num_tokens, hidden = x_fp8.shape
    num_groups = hidden // group_size
    sf_rows = sf_in.repeat_interleave(t_blk, dim=0)[:num_tokens]
    dequant = x_fp8.to(torch.float32).view(num_tokens, num_groups, group_size) * sf_rows[:, :, None]
    amax = dequant.abs().amax(-1).clamp_min(AMAX_CLAMP_MIN)
    scale = amax / QUANT_MAX
    quantized = (dequant * (QUANT_MAX / amax)[:, :, None]).view(num_tokens, hidden)
    quantized = quantized.clamp(-QUANT_MAX, QUANT_MAX).to(torch.float8_e4m3fn)
    return quantized, scale


def make_input(num_tokens, hidden, dtype):
    # Match the TileKernels test data: normal-distributed inputs.
    return torch.randn(num_tokens, hidden, dtype=dtype)


def run_kernel(profiler, runs, is_static, kernel, block_num, tensors, num_tokens, hidden, tile_shape, *constexpr_tail):
    params = list(tensors)
    if is_static:
        params.extend([asctile.ConstExpr(num_tokens), asctile.ConstExpr(hidden)])
    else:
        params.extend([num_tokens, hidden])
    params.append(tile_shape)
    params.extend(constexpr_tail)

    if num_tokens > 0:  # TileKernels skips the launch for empty inputs
        with profiler.profile():
            for _ in range(runs):
                kernel[block_num](*params)


def check_cast(out_tensor, sf_tensor, in_tensor, use_col_major_sf, sf_only):
    expected, expected_sf = torch_per_token_cast(in_tensor)
    torch.testing.assert_close(sf_tensor, expected_sf.t() if use_col_major_sf else expected_sf)
    if not sf_only:
        # Tolerate one fp8 code step: a 1-ulp fp32 difference in `x * (448 / amax)` between the
        # NPU and the CPU reference flips the cast at ties between adjacent e4m3 codes (rtol
        # covers one code in the normal range, atol covers one code in the subnormal range).
        torch.testing.assert_close(out_tensor.to(torch.float32), expected.to(torch.float32), rtol=2**-3, atol=2**-9)


def check_hidden(hidden):
    # TileKernels requires hidden % 128 == 0; the extra factor of 2 keeps the 2-D SF tile last
    # dimension 32-byte aligned (>= 8 fp32 groups per tile).
    if hidden % 256:
        pytest.skip("hidden must be a multiple of 256 so the 2-D SF tile stays 32-byte aligned")


def run_main_case(profiler, runs, is_static, num_tokens, hidden, dtype, use_col_major_sf=False, sf_only=False):
    check_hidden(hidden)
    tile_shape, num_stages = tilekernels_tiling(hidden)
    num_groups = hidden // GROUP_SIZE
    block_num = device_core_num()
    vector_block_num = block_num * 2

    in_tensor = make_input(num_tokens, hidden, dtype)
    out_tensor = torch.zeros(num_tokens, hidden, dtype=torch.float8_e4m3fn)
    sf_tensor = torch.zeros((num_groups, num_tokens) if use_col_major_sf else (num_tokens, num_groups),
                            dtype=torch.float32)

    run_kernel(profiler, runs, is_static, per_token_cast_tk, vector_block_num, [in_tensor, out_tensor, sf_tensor],
               num_tokens, hidden, tile_shape, sf_only, use_col_major_sf, num_stages)
    check_cast(out_tensor, sf_tensor, in_tensor, use_col_major_sf, sf_only)


def run_cast_only_case(profiler, runs, is_static, num_tokens, hidden, dtype):
    check_hidden(hidden)
    tile_shape, num_stages = tilekernels_tiling(hidden)
    block_num = device_core_num()
    vector_block_num = block_num * 2

    in_tensor = make_input(num_tokens, hidden, dtype)
    sf_tensor = torch_per_token_cast(in_tensor)[1]  # precomputed row-major fp32 SF
    out_tensor = torch.zeros(num_tokens, hidden, dtype=torch.float8_e4m3fn)

    run_kernel(profiler, runs, is_static, per_token_cast_tk_cast_only, vector_block_num,
               [in_tensor, sf_tensor, out_tensor], num_tokens, hidden, tile_shape, num_stages)
    expected = torch_cast_with_sf(in_tensor, sf_tensor)
    torch.testing.assert_close(out_tensor.to(torch.float32), expected.to(torch.float32), rtol=2**-3, atol=2**-9)


def run_prequant_case(profiler, runs, is_static, num_tokens, hidden, dtype, in_sf_token_block=32,
                      use_col_major_sf=False):
    check_hidden(hidden)
    tile_shape, num_stages = tilekernels_tiling(hidden)
    assert in_sf_token_block % tile_shape[0] == 0, 'the x tile must not straddle input-SF rows'
    num_groups = hidden // GROUP_SIZE
    block_num = device_core_num()
    vector_block_num = block_num * 2

    src = make_input(num_tokens, hidden, dtype)
    in_tensor, sf_in = torch_quantize_2d_blocked(src, in_sf_token_block)  # e4m3 + fp32 SF
    out_tensor = torch.zeros(num_tokens, hidden, dtype=torch.float8_e4m3fn)
    sf_tensor = torch.zeros((num_groups, num_tokens) if use_col_major_sf else (num_tokens, num_groups),
                            dtype=torch.float32)

    run_kernel(profiler, runs, is_static, per_token_cast_tk_prequant, vector_block_num,
               [in_tensor, sf_in, out_tensor, sf_tensor], num_tokens, hidden, tile_shape, in_sf_token_block,
               use_col_major_sf, num_stages)
    expected, expected_sf = torch_requant(in_tensor, sf_in, in_sf_token_block)
    torch.testing.assert_close(sf_tensor, expected_sf.t() if use_col_major_sf else expected_sf)
    torch.testing.assert_close(out_tensor.to(torch.float32), expected.to(torch.float32), rtol=2**-3, atol=2**-9)


@parametrize_is_static()
@pytest.mark.parametrize("test_name, num_tokens, hidden, dtype, use_col_major_sf", [
    ("per_token_cast_tk_1", 512, 3072, torch.bfloat16, False),
    ("per_token_cast_tk_2", 8001, 3072, torch.bfloat16, False),
    ("per_token_cast_tk_3", 512, 16384, torch.bfloat16, False),
    ("per_token_cast_tk_4", 8001, 16384, torch.bfloat16, False),
    ("per_token_cast_tk_5", 512, 65536, torch.float32, False),
    ("per_token_cast_tk_6", 4096, 7168, torch.bfloat16, False),
    ("per_token_cast_tk_7", 4096, 4096, torch.float32, False),
    ("per_token_cast_tk_8", 512, 3072, torch.bfloat16, True),
    ("per_token_cast_tk_9", 4096, 4096, torch.float32, True),
])
def test_per_token_cast_tk(profiler, runs, is_static, test_name, num_tokens, hidden, dtype, use_col_major_sf):
    if not is_static:
        pytest.skip("dynamic shape is not supported")
    run_main_case(profiler, runs, is_static, num_tokens, hidden, dtype, use_col_major_sf=use_col_major_sf)
    # TileKernels checks the sf-only mode in the same test (per_token_cast_with_sf_only).
    run_main_case(profiler, runs, is_static, num_tokens, hidden, dtype, sf_only=True)


@parametrize_is_static()
@pytest.mark.parametrize("test_name, num_tokens, hidden, dtype", [
    ("per_token_cast_tk_cast_only_1", 512, 3072, torch.bfloat16),
    ("per_token_cast_tk_cast_only_2", 8001, 3072, torch.float32),
    ("per_token_cast_tk_cast_only_3", 4096, 7168, torch.bfloat16),
])
def test_per_token_cast_tk_cast_only(profiler, runs, is_static, test_name, num_tokens, hidden, dtype):
    if not is_static:
        pytest.skip("dynamic shape is not supported")
    run_cast_only_case(profiler, runs, is_static, num_tokens, hidden, dtype)


@parametrize_is_static()
@pytest.mark.parametrize("test_name, num_tokens, hidden, dtype, in_sf_token_block, use_col_major_sf", [
    ("per_token_cast_tk_prequant_1", 512, 3072, torch.bfloat16, 32, False),
    ("per_token_cast_tk_prequant_2", 8001, 16384, torch.float32, 32, False),
    ("per_token_cast_tk_prequant_3", 512, 3072, torch.bfloat16, 32, True),
])
def test_per_token_cast_tk_prequant(profiler, runs, is_static, test_name, num_tokens, hidden, dtype, in_sf_token_block,
                                    use_col_major_sf):
    if not is_static:
        pytest.skip("dynamic shape is not supported")
    run_prequant_case(profiler, runs, is_static, num_tokens, hidden, dtype, in_sf_token_block=in_sf_token_block,
                      use_col_major_sf=use_col_major_sf)


# Benchmark test cases
PERF_SHAPES = [
    ("per_token_cast_tk_perf_1", 512, 3072, torch.bfloat16),
    ("per_token_cast_tk_perf_2", 8001, 3072, torch.bfloat16),
    ("per_token_cast_tk_perf_3", 512, 16384, torch.bfloat16),
    ("per_token_cast_tk_perf_4", 8001, 16384, torch.bfloat16),
    ("per_token_cast_tk_perf_5", 512, 65536, torch.float32),
    ("per_token_cast_tk_perf_6", 4096, 7168, torch.bfloat16),
    ("per_token_cast_tk_perf_7", 4096, 4096, torch.float32),
]


@pytest.mark.no_interpret
@parametrize_is_static()
@pytest.mark.parametrize("test_name, num_tokens, hidden, dtype", PERF_SHAPES)
def test_per_token_cast_tk_perf(profiler, runs, is_static, test_name, num_tokens, hidden, dtype):
    if not is_static:
        pytest.skip("dynamic shape is not supported")
    run_main_case(profiler, runs, is_static, num_tokens, hidden, dtype)
