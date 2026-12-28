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

STATIC = "static"
DYNAMIC = "dynamic"


@asctile.jit(always_compile=True)
def load_real_shape_1d_kernel(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress, size: int,
                              tile_size: asctile.ConstExpr, real_size: int, offset: asctile.ConstExpr):
    x_gm = asctile.global_tensor(x_ptr, [size])
    out_gm = asctile.global_tensor(out_ptr, [1])
    tile = asctile.copy_in(x_gm, [offset], [tile_size], real_shape=[real_size], pad_value=float('-inf'))
    max_val = asctile.reduce_max(tile)
    result = asctile.full([1], max_val, dtype=tile.dtype)
    asctile.copy_out(result, out_gm, [0])


@pytest.mark.parametrize("kernel_type", [STATIC, DYNAMIC])
@pytest.mark.parametrize("size, tile_size, real_size, offset", [
    (16, 128, 15, 14),
    (16, 16, 8, 0),
    (16, 16, 5, 3),
    (32, 16, 10, 5),
    (42, 8, 5, 17),
])
def test_load_real_shape_1d(kernel_type, size, tile_size, real_size, offset):
    x = torch.arange(1, size + 1, dtype=torch.float32)
    valid_end = offset + real_size
    tile_end = offset + tile_size
    if tile_end <= size:
        x[valid_end:tile_end] = 1000.0
    out = torch.empty(1, dtype=torch.float32)
    real_size_arg = asctile.ConstExpr(real_size) if kernel_type == STATIC else real_size
    load_real_shape_1d_kernel[1](x, out, size, tile_size, real_size_arg, offset)
    expected_region = x[offset:offset + real_size]
    expected = torch.amax(expected_region).unsqueeze(0)
    torch.testing.assert_close(out, expected)


@asctile.jit(always_compile=True)
def load_real_shape_2d_kernel(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress, rows: int, cols: int,
                              real_rows: int, real_cols: int, tile_shape: asctile.ConstExpr,
                              offsets: asctile.ConstExpr):
    x_gm = asctile.global_tensor(x_ptr, [rows, cols])
    out_gm = asctile.global_tensor(out_ptr, [1])
    tile = asctile.copy_in(x_gm, offsets, tile_shape, real_shape=[real_rows, real_cols], pad_value=float('-inf'))
    max_val = asctile.reduce_max(tile)
    result = asctile.full([1], max_val, dtype=tile.dtype)
    asctile.copy_out(result, out_gm, [0])


@pytest.mark.parametrize("kernel_type", [STATIC, DYNAMIC])
@pytest.mark.parametrize("shape, tile_shape, real_shape, offsets", [
    ([2, 16], [2, 128], [2, 15], [0, 14]),
    ([2, 16], [2, 16], [2, 3], [0, 0]),
    ([2, 42], [2, 8], [2, 8], [0, 0]),
    ([2, 42], [2, 8], [2, 5], [0, 0]),
    ([2, 42], [2, 8], [2, 7], [0, 17]),
    ([2, 42], [2, 8], [2, 7], [0, 35]),
    ([2, 42], [2, 16], [2, 9], [0, 0]),
    ([4, 42], [4, 8], [3, 7], [0, 0]),
    ([4, 42], [3, 8], [2, 5], [1, 0]),
    ([4, 42], [2, 8], [2, 5], [1, 17]),
    ([32, 32], [32, 40], [32, 1], [3, 5]),
])
def test_load_real_shape_2d(require_c310, kernel_type, shape, tile_shape, real_shape, offsets):
    require_c310()
    rows, cols = shape
    offset_row, offset_col = offsets
    real_rows, real_cols = real_shape
    x = torch.rand((rows, cols), dtype=torch.float32) * 10.0
    valid_end_col = offset_col + real_cols
    tile_end_col = offset_col + tile_shape[1]
    if tile_end_col <= cols:
        x[:, valid_end_col:tile_end_col] = 1000.0
    out = torch.empty(1, dtype=torch.float32)
    real_rows_arg = asctile.ConstExpr(real_rows) if kernel_type == STATIC else real_rows
    real_cols_arg = asctile.ConstExpr(real_cols) if kernel_type == STATIC else real_cols
    load_real_shape_2d_kernel[1](x, out, rows, cols, real_rows_arg, real_cols_arg, tile_shape, offsets)
    expected_region = x[offset_row:offset_row + real_rows, offset_col:offset_col + real_cols]
    expected = torch.amax(expected_region).unsqueeze(0)
    torch.testing.assert_close(out, expected)


@asctile.jit(always_compile=True)
def store_real_shape_2d_kernel(x_ptr: asctile.GlobalAddress, y_ptr: asctile.GlobalAddress,
                               out_ptr: asctile.GlobalAddress, in_rows: int, in_cols: int, out_rows: int, out_cols: int,
                               real_rows: int, real_cols: int, tile_shape: asctile.ConstExpr,
                               offsets: asctile.ConstExpr):
    x_gm = asctile.global_tensor(x_ptr, [in_rows, in_cols])
    y_gm = asctile.global_tensor(y_ptr, [in_rows, in_cols])
    out_gm = asctile.global_tensor(out_ptr, [out_rows, out_cols])
    x_tile = asctile.copy_in(x_gm, offsets, tile_shape)
    y_tile = asctile.copy_in(y_gm, offsets, tile_shape)
    result = x_tile + y_tile
    asctile.copy_out(result, out_gm, [0, 0], real_shape=[real_rows, real_cols])


@pytest.mark.parametrize("kernel_type", [STATIC, DYNAMIC])
@pytest.mark.parametrize("input_shape, output_shape, tile_shape, real_shape, offsets", [
    ([2, 8], [2, 8], [2, 8], [2, 8], [0, 0]),
    ([2, 8], [2, 8], [2, 8], [2, 5], [0, 0]),
    ([2, 42], [2, 5], [2, 8], [2, 5], [0, 0]),
    ([4, 32], [4, 32], [2, 8], [2, 5], [0, 0]),
    ([4, 32], [4, 32], [2, 8], [2, 5], [2, 8]),
    ([4, 16], [4, 16], [4, 16], [3, 9], [0, 0]),
    ([5, 16], [5, 16], [2, 8], [2, 5], [2, 3]),
])
def test_store_real_shape_2d(require_c310, kernel_type, input_shape, output_shape, tile_shape, real_shape, offsets):
    require_c310()
    in_rows, in_cols = input_shape
    out_rows, out_cols = output_shape
    real_rows, real_cols = real_shape
    offset_row, offset_col = offsets
    x = torch.rand((in_rows, in_cols), dtype=torch.float32) * 1.0
    y = torch.rand((in_rows, in_cols), dtype=torch.float32) * 2.0
    out = torch.full((out_rows, out_cols), 1000.0, dtype=torch.float32)
    real_rows_arg = asctile.ConstExpr(real_rows) if kernel_type == STATIC else real_rows
    real_cols_arg = asctile.ConstExpr(real_cols) if kernel_type == STATIC else real_cols
    store_real_shape_2d_kernel[1](x, y, out, in_rows, in_cols, out_rows, out_cols, real_rows_arg, real_cols_arg,
                                  tile_shape, offsets)
    x_region = x[offset_row:offset_row + tile_shape[0], offset_col:offset_col + tile_shape[1]]
    y_region = y[offset_row:offset_row + tile_shape[0], offset_col:offset_col + tile_shape[1]]
    expected = torch.full((out_rows, out_cols), 1000.0, dtype=torch.float32)
    computed = x_region[:real_rows, :real_cols] + y_region[:real_rows, :real_cols]
    expected[:real_rows, :real_cols] = computed
    torch.testing.assert_close(out, expected)


@asctile.jit(reuse_alloc=True, always_compile=True)
def cube_matmul_real_shape_kernel(a_ptr: asctile.GlobalAddress, b_ptr: asctile.GlobalAddress,
                                  c_ptr: asctile.GlobalAddress, gm_m: int, gm_n: int, gm_k: int, real_m: int,
                                  real_n: int, real_k: int, tile_m: asctile.ConstExpr[int],
                                  tile_n: asctile.ConstExpr[int], tile_k: asctile.ConstExpr[int],
                                  transposed: asctile.ConstExpr[bool], out_dtype: asctile.ConstExpr):
    a_gm = asctile.global_tensor(a_ptr, [gm_m, gm_k])
    c_gm = asctile.global_tensor(c_ptr, [gm_m, gm_n])
    if transposed:
        b_gm = asctile.global_tensor(b_ptr, [gm_n, gm_k])
        b_l1 = asctile.copy_in(b_gm, [0, 0], [tile_n, tile_k], asctile.TensorLocation.L1, real_shape=[real_n, real_k],
                               pad_value=0)
        b_l0 = asctile.copy(b_l1, [0, 0], [tile_n, tile_k], asctile.TensorLocation.L0B).T
    else:
        b_gm = asctile.global_tensor(b_ptr, [gm_k, gm_n])
        b_l1 = asctile.copy_in(b_gm, [0, 0], [tile_k, tile_n], asctile.TensorLocation.L1, real_shape=[real_k, real_n],
                               pad_value=0)
        b_l0 = asctile.copy(b_l1, [0, 0], [tile_k, tile_n], asctile.TensorLocation.L0B)
    a_l1 = asctile.copy_in(a_gm, [0, 0], [tile_m, tile_k], asctile.TensorLocation.L1, real_shape=[real_m, real_k],
                           pad_value=0)
    a_l0 = asctile.copy(a_l1, [0, 0], [tile_m, tile_k], asctile.TensorLocation.L0A)
    acc = asctile.zeros_acc([tile_m, tile_n], dtype=asctile.float32)
    asctile.matmul_acc(acc, a_l0, b_l0, hf32=False)
    asctile.copy_out(acc.to(out_dtype), c_gm, [0, 0], real_shape=[real_m, real_n])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("real_m, real_n, real_k", [
    (0, 32, 32),
    (1, 32, 32),
    (5, 32, 24),
    (17, 24, 32),
    (32, 32, 32),
])
def test_cube_matmul_l1_and_fixpipe_real_shape(require_c310, dtype, transposed, real_m, real_n, real_k):
    require_c310()
    torch.manual_seed(42)
    tile_m, tile_n, tile_k = 32, 32, 32
    gm_m, gm_n, gm_k = 48, 48, 48
    # Poison regions outside real_shape with huge values to detect any OOB read into adjacent expert rows/cols
    a = torch.full((gm_m, gm_k), 100.0, dtype=dtype)
    if real_m > 0 and real_k > 0:
        a[:real_m, :real_k] = torch.randn(real_m, real_k, dtype=dtype)
    if transposed:
        b = torch.full((gm_n, gm_k), 100.0, dtype=dtype)
        if real_n > 0 and real_k > 0:
            b[:real_n, :real_k] = torch.randn(real_n, real_k, dtype=dtype)
    else:
        b = torch.full((gm_k, gm_n), 100.0, dtype=dtype)
        if real_k > 0 and real_n > 0:
            b[:real_k, :real_n] = torch.randn(real_k, real_n, dtype=dtype)
    canary = -7.5
    c = torch.full((gm_m, gm_n), canary, dtype=dtype)
    out_dt = {torch.bfloat16: asctile.bfloat16, torch.float16: asctile.float16, torch.float32: asctile.float32}[dtype]
    cube_matmul_real_shape_kernel[1](a, b, c, gm_m, gm_n, gm_k, real_m, real_n, real_k, tile_m, tile_n, tile_k,
                                     transposed, out_dt)

    expected = torch.full((gm_m, gm_n), canary, dtype=dtype)
    if real_m > 0 and real_n > 0:
        a_ref = a[:real_m, :real_k].float()
        b_ref = b[:real_n, :real_k].float().T if transposed else b[:real_k, :real_n].float()
        expected[:real_m, :real_n] = (a_ref @ b_ref).to(dtype)
    atol = 1e-1 if dtype == torch.bfloat16 else 1e-2 if dtype == torch.float16 else 1e-3
    torch.testing.assert_close(c, expected, atol=atol, rtol=atol)


def test_cube_matmul_l1_transpose_asymmetric_real_shape(require_c310):
    require_c310()

    @asctile.jit(reuse_alloc=True, always_compile=True)
    def kernel(a_ptr, b_ptr, c_ptr, real_m: int):
        a_gm = asctile.global_tensor(a_ptr, [32, 32])
        b_gm = asctile.global_tensor(b_ptr, [64, 32])
        c_gm = asctile.global_tensor(c_ptr, [32, 64])
        # Static real_shape=[60, 24] with .T on L1: tile_n=64 > tile_k=32; verifier must swap dims when checking!
        a_l1 = asctile.copy_in(a_gm, [0, 0], [16, 32], asctile.TensorLocation.L1, real_shape=[real_m, 24], pad_value=0)
        b_l1 = asctile.copy_in(b_gm, [0, 0], [64, 32], asctile.TensorLocation.L1, real_shape=[60, 24], pad_value=0).T
        a_l0 = asctile.copy(a_l1, [0, 0], [16, 32], asctile.TensorLocation.L0A)
        b_l0 = asctile.copy(b_l1, [0, 0], [32, 64], asctile.TensorLocation.L0B)
        acc = asctile.zeros_acc([16, 64], dtype=asctile.float32)
        asctile.matmul_acc(acc, a_l0, b_l0, hf32=False)
        asctile.copy_out(acc.to(asctile.bfloat16), c_gm, [0, 0], real_shape=[real_m, 60])

    torch.manual_seed(7)
    a = torch.full((32, 32), 50.0, dtype=torch.bfloat16)
    a[:7, :24] = torch.randn(7, 24, dtype=torch.bfloat16)
    b = torch.full((64, 32), 50.0, dtype=torch.bfloat16)
    b[:60, :24] = torch.randn(60, 24, dtype=torch.bfloat16)
    c = torch.full((32, 64), -3.0, dtype=torch.bfloat16)
    kernel[1](a, b, c, 7)

    expected = torch.full((32, 64), -3.0, dtype=torch.bfloat16)
    expected[:7, :60] = (a[:7, :24].float() @ b[:60, :24].float().T).to(torch.bfloat16)
    torch.testing.assert_close(c, expected, atol=1e-1, rtol=1e-1)


def test_cube_matmul_direct_l0_real_shape(require_c310):
    require_c310()

    @asctile.jit(reuse_alloc=True, always_compile=True)
    def kernel(a_ptr, b_ptr, c_ptr, real_m: int, real_n: int):
        a_gm = asctile.global_tensor(a_ptr, [32, 32])
        b_gm = asctile.global_tensor(b_ptr, [32, 32])
        c_gm = asctile.global_tensor(c_ptr, [32, 32])
        a_l0 = asctile.copy_in(a_gm, [0, 0], [16, 32], asctile.TensorLocation.L0A, real_shape=[real_m, 32], pad_value=0)
        b_l0 = asctile.copy_in(b_gm, [0, 0], [32, 32], asctile.TensorLocation.L0B, real_shape=[32, real_n], pad_value=0)
        acc = asctile.zeros_acc([16, 32], dtype=asctile.float32)
        asctile.matmul_acc(acc, a_l0, b_l0, hf32=False)
        asctile.copy_out(acc.to(asctile.float16), c_gm, [0, 0], real_shape=[real_m, real_n])

    torch.manual_seed(9)
    a = torch.full((32, 32), 20.0, dtype=torch.float16)
    a[:9, :32] = torch.randn(9, 32, dtype=torch.float16)
    b = torch.full((32, 32), 20.0, dtype=torch.float16)
    b[:32, :20] = torch.randn(32, 20, dtype=torch.float16)
    c = torch.full((32, 32), -5.0, dtype=torch.float16)
    kernel[1](a, b, c, 9, 20)

    expected = torch.full((32, 32), -5.0, dtype=torch.float16)
    expected[:9, :20] = (a[:9, :32].float() @ b[:32, :20].float()).to(torch.float16)
    torch.testing.assert_close(c, expected, atol=1e-2, rtol=1e-2)


@asctile.jit(reuse_alloc=True)
def cube_padded_tile_kernel(x_ptr, eye_ptr, out_ptr, row: int, col: int, real_m: int, real_k: int, out_row: int,
                            out_col: int, store_m: int, store_n: int, transpose: asctile.ConstExpr,
                            pad: asctile.ConstExpr):
    x = asctile.global_tensor(x_ptr, [48, 48])
    eye = asctile.global_tensor(eye_ptr, [32, 32])
    out = asctile.global_tensor(out_ptr, [24, 48])
    if transpose:
        tile = asctile.copy_in(x, [row, col], [32, 16], asctile.TensorLocation.L1, real_shape=[real_k, real_m],
                               pad_value=pad).T
    else:
        tile = asctile.copy_in(x, [row, col], [16, 32], asctile.TensorLocation.L1, real_shape=[real_m, real_k],
                               pad_value=pad)
    a = asctile.copy(tile, [0, 0], [16, 32], asctile.TensorLocation.L0A)
    b = asctile.copy_in(eye, [0, 0], [32, 32], asctile.TensorLocation.L0B)
    asctile.copy_out(a @ b, out, [out_row, out_col], real_shape=[store_m, store_n])


@pytest.mark.parametrize("transpose, offset, real_shape, out_offset, store_shape, pad", [
    # A partition stops at column 35 inside a 48-element GM row.
    (False, (0, 16), (16, 19), (0, 0), (16, 32), 0),
    (False, (3, 16), (7, 19), (4, 8), (16, 32), 0),
    (True, (3, 16), (7, 19), (4, 8), (16, 32), 0),
    (False, (43, 40), (9, 21), (4, 8), (16, 32), 0),
    (True, (43, 40), (9, 21), (4, 8), (16, 32), 0),
    (False, (3, 16), (7, 0), (4, 8), (16, 32), 0),
    (False, (3, 16), (7, 19), (21, 40), (16, 32), 0),
    (False, (3, 16), (7, 19), (4, 8), (16, 0), 0),
    (False, (3, 16), (7, 19), (24, 8), (16, 32), 0),
    (False, (3, 16), (7, 16), (4, 8), (16, 32), -2.0),
    (False, (3, 16), (0, 16), (4, 8), (16, 32), -2.0),
    (False, (3, -8), (7, 19), (4, 8), (16, 32), 0),
    (True, (48, 16), (7, 19), (4, 8), (16, 32), 0),
    (False, (3, 16), (7, 19), (4, -8), (16, 32), 0),
])
def test_cube_padded_tile(require_c310, transpose, offset, real_shape, out_offset, store_shape, pad):
    require_c310()
    # Extra storage beyond the GM descriptors makes an overrun visible without touching unrelated allocations.
    # A zero on the other side of the product cannot mask a NaN from a neighboring partition.
    x = torch.full((80, 48), float("nan"), dtype=torch.float16)
    out = torch.full((40, 48), -7.5, dtype=torch.float32)
    row, col = offset
    rows, cols = reversed(real_shape) if transpose else real_shape
    valid = x[:48][row:row + rows, col:col + cols] if min(offset) >= 0 else x[:0, :0]
    valid.copy_(torch.arange(valid.numel()).reshape(valid.shape))

    # Multiplication by the identity exposes every padded lane, including the last partial 32-byte block.
    real_m, real_k = real_shape
    if pad:
        # Make the inner extent provably block-aligned while keeping the row tail dynamic.
        col, real_k = asctile.ConstExpr(col), asctile.ConstExpr(real_k)
    cube_padded_tile_kernel[1](x, torch.eye(32, dtype=x.dtype), out, row, col, real_m, real_k, *out_offset,
                               *store_shape, transpose, pad)
    tile = torch.full((16, 32), pad, dtype=torch.float32)
    values = valid.T if transpose else valid
    tile[:values.size(0), :values.size(1)] = values
    expected = torch.full_like(out, -7.5)
    r, c = out_offset
    region = expected[:24][r:r + store_shape[0], c:c + store_shape[1]] if min(out_offset) >= 0 else expected[:0, :0]
    region.copy_(tile[:region.size(0), :region.size(1)])
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_cube_wide_fp32_stride(require_c310):
    require_c310()
    # The GM stride exceeds the ND-to-NZ field. Each row advances by eight FP32 elements in NZ.
    a = torch.full((16, 65536), 1000.0)
    a[:5, :19] = torch.arange(5 * 19).reshape(5, 19)
    b = torch.zeros(32, 65536)
    b[:, :32] = torch.eye(32)
    out = torch.full((16, 32), -7.5)
    cube_matmul_real_shape_kernel[1](a, b, out, 16, 32, 65536, 5, 32, 19, 16, 32, 32, True, asctile.float32)
    expected = torch.full_like(out, -7.5)
    expected[:5, :19] = a[:5, :19]
    expected[:5, 19:] = 0
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_cube_transposed_b_physical_stride(require_c310):
    require_c310()

    @asctile.jit(reuse_alloc=True)
    def kernel(a_ptr, b_ptr, c_ptr, real_n: int):
        a_gm = asctile.global_tensor(a_ptr, [16, 32])
        b_gm = asctile.global_tensor(b_ptr, [24, 32])
        c_gm = asctile.global_tensor(c_ptr, [16, 24])
        a = asctile.copy_in(a_gm, [0, 0], [16, 32], asctile.TensorLocation.L0A)
        # In L1 the physical row count rounds up to 32 even though the logical width is only 24.
        b = asctile.copy_in(b_gm, [0, 0], [24, 32], asctile.TensorLocation.L1, real_shape=[real_n, 19]).T
        b = asctile.copy(b, [0, 0], [32, 24], asctile.TensorLocation.L0B)
        asctile.copy_out(a @ b, c_gm, [0, 0])

    a = torch.ones(16, 32)
    b = torch.arange(24 * 32, dtype=torch.float32).reshape(24, 32)
    out = torch.full((16, 24), -7.5)
    kernel[1](a, b, out, 21)
    expected = torch.zeros_like(out)
    expected[:, :21] = b[:21, :19].sum(1)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@asctile.jit(reuse_alloc=True, always_compile=True)
def cube_fp8_padded_tile_kernel(x_ptr, eye_ptr, out_ptr, real_m: int, real_k: asctile.ConstExpr,
                                pad: asctile.ConstExpr):
    x = asctile.global_tensor(x_ptr, [32, 64])
    eye = asctile.global_tensor(eye_ptr, [64, 64])
    out = asctile.global_tensor(out_ptr, [16, 64])
    # Run twice so reused L1 holds stale nonzero data unless Fill pads both row and column tails.
    for step in asctile.range(2):
        cur_m = 16 if step == 0 else real_m
        tile = asctile.copy_in(x, [0, 0], [16, 64], asctile.TensorLocation.L1, real_shape=[cur_m, real_k],
                               pad_value=pad)
        a = asctile.copy(tile, [0, 0], [16, 64], asctile.TensorLocation.L0A)
        b = asctile.copy_in(eye, [0, 0], [64, 64], asctile.TensorLocation.L0B)
        asctile.copy_out(a @ b, out, [0, 0])


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("real_k, pad", [
    (20, 0.0),
    (32, -2.0),
])
def test_cube_fp8_l1_real_shape_padding(require_c310, dtype, real_k, pad):
    require_c310()
    x = ((torch.arange(32 * 64, dtype=torch.float32) % 7) - 3.0).reshape(32, 64).to(dtype)
    eye = torch.eye(64, dtype=torch.float32).to(dtype)
    out = torch.full((16, 64), -99.0, dtype=torch.float32)
    real_m = 7
    cube_fp8_padded_tile_kernel[1](x, eye, out, real_m, real_k, pad)
    expected = torch.full((16, 64), float(torch.tensor(pad, dtype=dtype).float()), dtype=torch.float32)
    expected[:real_m, :real_k] = x[:real_m, :real_k].float()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
