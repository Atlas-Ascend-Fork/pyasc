# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental import asctile
import pytest
import torch
from asc.runtime import config

tolerances = {
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
    torch.float16: {"rtol": 1e-3, "atol": 1e-3},
    torch.bfloat16: {"rtol": 1e-2, "atol": 1e-2},
}


@asctile.jit(always_compile=True)
def layer_norm_1d(x_ptr: asctile.GlobalAddress, gamma_ptr: asctile.GlobalAddress, beta_ptr: asctile.GlobalAddress,
                  out_ptr: asctile.GlobalAddress, mean_ptr: asctile.GlobalAddress, var_ptr: asctile.GlobalAddress,
                  size: asctile.ConstExpr, tile_size: asctile.ConstExpr, tile_per_block: asctile.ConstExpr,
                  epsilon: asctile.ConstExpr, mv_repeat: asctile.ConstExpr, output_rstd: asctile.ConstExpr) -> None:
    x_gm = asctile.global_tensor(x_ptr, [size])
    gamma_gm = asctile.global_tensor(gamma_ptr, [size])
    beta_gm = asctile.global_tensor(beta_ptr, [size])
    out_gm = asctile.global_tensor(out_ptr, [size])
    mean_gm = asctile.global_tensor(mean_ptr, [asctile.ceildiv(size, tile_size) * mv_repeat])
    var_gm = asctile.global_tensor(var_ptr, [asctile.ceildiv(size, tile_size) * mv_repeat])
    base_offset = asctile.block_idx() * tile_size * tile_per_block
    for i in asctile.range(tile_per_block):
        tile_offset = base_offset + i * tile_size
        mv_offset = (asctile.block_idx() * tile_per_block + i) * mv_repeat
        x_tile = asctile.copy_in(x_gm, [tile_offset], [tile_size])
        gamma_tile = asctile.copy_in(gamma_gm, [tile_offset], [tile_size])
        beta_tile = asctile.copy_in(beta_gm, [tile_offset], [tile_size])
        out_tile, mean_tile, var_tile = asctile.layer_norm(x_tile, gamma_tile, beta_tile, epsilon,
                                                           output_rstd=output_rstd)
        asctile.copy_out(out_tile, out_gm, [tile_offset])
        mean_buf = asctile.broadcast_to(mean_tile, [mv_repeat])
        var_buf = asctile.broadcast_to(var_tile, [mv_repeat])
        asctile.copy_out(mean_buf, mean_gm, [mv_offset])
        asctile.copy_out(var_buf, var_gm, [mv_offset])


@asctile.jit(always_compile=True)
def layer_norm_2d(x_ptr: asctile.GlobalAddress, gamma_ptr: asctile.GlobalAddress, beta_ptr: asctile.GlobalAddress,
                  out_ptr: asctile.GlobalAddress, mean_ptr: asctile.GlobalAddress, var_ptr: asctile.GlobalAddress,
                  num_rows: asctile.ConstExpr, num_cols: asctile.ConstExpr, epsilon: asctile.ConstExpr,
                  mv_repeat: asctile.ConstExpr, output_rstd: asctile.ConstExpr) -> None:
    x_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    gamma_gm = asctile.global_tensor(gamma_ptr, [num_cols])
    beta_gm = asctile.global_tensor(beta_ptr, [num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows, num_cols])
    mean_gm = asctile.global_tensor(mean_ptr, [num_rows * mv_repeat])
    var_gm = asctile.global_tensor(var_ptr, [num_rows * mv_repeat])
    for i in asctile.range(asctile.block_idx(), num_rows, asctile.block_num()):
        x_tile = asctile.copy_in(x_gm, [i, 0], [1, num_cols])
        gamma_tile = asctile.copy_in(gamma_gm, [0], [num_cols])
        beta_tile = asctile.copy_in(beta_gm, [0], [num_cols])
        out_tile, mean_tile, var_tile = asctile.layer_norm(x_tile, gamma_tile, beta_tile, epsilon,
                                                           output_rstd=output_rstd)
        asctile.copy_out(out_tile, out_gm, [i, 0])
        mean_buf = asctile.broadcast_to(mean_tile, [mv_repeat])
        var_buf = asctile.broadcast_to(var_tile, [mv_repeat])
        asctile.copy_out(mean_buf, mean_gm, [i * mv_repeat])
        asctile.copy_out(var_buf, var_gm, [i * mv_repeat])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("output_rstd", [True, False])
@pytest.mark.parametrize("core_num, size", [
    (1, 1024),
    (2, 2048),
    (4, 4096),
    (8, 8192),
    (16, 16384),
])
def test_layer_norm_1d(dtype, output_rstd, core_num, size, require_c310, platform):
    if dtype == torch.bfloat16:
        require_c310()
    epsilon = 1e-3
    x = torch.randn(size, dtype=dtype)
    gamma = torch.randn(size, dtype=dtype)
    beta = torch.randn(size, dtype=dtype)
    out = torch.empty_like(x)
    tile_size = 1024
    num_tiles = asctile.ceildiv(size, tile_size)
    tile_per_block = asctile.ceildiv(num_tiles, core_num)
    mv_repeat = 16 if dtype == torch.float16 else 8
    mean = torch.empty(num_tiles * mv_repeat, dtype=torch.float32)
    var = torch.empty(num_tiles * mv_repeat, dtype=torch.float32)
    layer_norm_1d[core_num](x, gamma, beta, out, mean, var, size, tile_size, tile_per_block, epsilon=epsilon,
                            mv_repeat=mv_repeat, output_rstd=output_rstd)
    expected = torch.empty_like(x)
    expected_mean = torch.empty(num_tiles, dtype=torch.float32)
    expected_var = torch.empty(num_tiles, dtype=torch.float32)
    for i in range(num_tiles):
        start = i * tile_size
        end = min(start + tile_size, size)
        tile_x = x[start:end]
        tile_mean = tile_x.mean()
        tile_var = tile_x.var(unbiased=False)
        expected[start:end] = torch.nn.functional.layer_norm(tile_x, [end - start], gamma[start:end], beta[start:end],
                                                             eps=epsilon)
        expected_mean[i] = tile_mean
        expected_var[i] = tile_var
        if output_rstd or config.platform_to_arch(platform) == config.CompilationArch.C220:
            expected_var[i] = 1.0 / torch.sqrt(tile_var + epsilon)
    torch.testing.assert_close(out, expected, **tolerances[dtype])
    receive_mean = mean[::mv_repeat]
    receive_var = var[::mv_repeat]
    torch.testing.assert_close(expected_mean, receive_mean, **tolerances[dtype])
    torch.testing.assert_close(expected_var, receive_var, **tolerances[dtype])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("output_rstd", [True, False])
@pytest.mark.parametrize("core_num, size", [
    (1, (2, 32)),
    (16, (16, 128)),
    (16, (16, 256)),
    (32, (64, 256)),
    (32, (64, 512)),
])
def test_layer_norm_2d(dtype, output_rstd, core_num, size, require_c310, platform):
    if dtype == torch.bfloat16:
        require_c310()
    epsilon = 1e-3
    num_rows, num_cols = size
    x = torch.randn(num_rows, num_cols, dtype=dtype)
    gamma = torch.randn(num_cols, dtype=dtype)
    beta = torch.randn(num_cols, dtype=dtype)
    out = torch.empty_like(x)
    mv_repeat = 16 if dtype == torch.float16 else 8
    mean = torch.empty(num_rows * mv_repeat, dtype=torch.float32)
    var = torch.empty(num_rows * mv_repeat, dtype=torch.float32)
    layer_norm_2d[core_num](x, gamma, beta, out, mean, var, num_rows, num_cols, epsilon=epsilon, mv_repeat=mv_repeat,
                            output_rstd=output_rstd)
    expected = torch.nn.functional.layer_norm(x, [num_cols], gamma, beta, eps=epsilon)
    expected_mean = x.float().mean(dim=1)
    expected_var = x.float().var(dim=1, unbiased=False)
    if output_rstd or config.platform_to_arch(platform) == config.CompilationArch.C220:
        expected_var = 1.0 / torch.sqrt(expected_var + epsilon)
    torch.testing.assert_close(out, expected, **tolerances[dtype])
    extracted_mean = mean[::mv_repeat]
    extracted_var = var[::mv_repeat]
    torch.testing.assert_close(extracted_mean, expected_mean, **tolerances[dtype])
    torch.testing.assert_close(extracted_var, expected_var, **tolerances[dtype])
