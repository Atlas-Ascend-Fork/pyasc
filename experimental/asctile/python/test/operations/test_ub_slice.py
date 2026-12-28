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


@asctile.jit(always_compile=True)
def insert_slice_ssa_live_reader_kernel(x_ptr: asctile.GlobalAddress, p_ptr: asctile.GlobalAddress,
                                        orig_ptr: asctile.GlobalAddress, upd_ptr: asctile.GlobalAddress) -> None:
    x_gm = asctile.global_tensor(x_ptr, [64])
    p_gm = asctile.global_tensor(p_ptr, [16])
    orig_gm = asctile.global_tensor(orig_ptr, [64])
    upd_gm = asctile.global_tensor(upd_ptr, [64])
    x = asctile.copy_in(x_gm, [0], [64])
    p = asctile.copy_in(p_gm, [0], [16])
    y = asctile.insert_slice(x, p, [16])
    asctile.copy_out(x, orig_gm, [0])
    asctile.copy_out(y, upd_gm, [0])


def test_insert_slice_ssa_live_reader_safety():
    x = torch.arange(64, dtype=torch.float32)
    p = torch.full((16, ), -5.0, dtype=torch.float32)
    orig = torch.zeros_like(x)
    upd = torch.zeros_like(x)
    insert_slice_ssa_live_reader_kernel[1](x, p, orig, upd)
    expected_upd = x.clone()
    expected_upd[16:32] = p
    torch.testing.assert_close(orig, x)
    torch.testing.assert_close(upd, expected_upd)


@pytest.mark.parametrize("reuse_alloc", (False, True))
def test_insert_slice_chain_with_live_views(reuse_alloc):

    @asctile.jit(always_compile=True, reuse_alloc=reuse_alloc)
    def kernel(x_ptr, p_ptr, orig_ptr, mid_ptr, out_ptr, offset: int):
        x = asctile.copy_in(asctile.global_tensor(x_ptr, [64]), [0], [64])
        p = asctile.copy_in(asctile.global_tensor(p_ptr, [16]), [0], [16])
        old = x.reshape(8, 8)
        mid = x.insert_slice(p, [offset])
        updated = mid.insert_slice(p, [8])
        asctile.copy_out(updated, asctile.global_tensor(out_ptr, [64]), [0])
        asctile.copy_out(mid, asctile.global_tensor(mid_ptr, [64]), [0])
        asctile.copy_out(old, asctile.global_tensor(orig_ptr, [8, 8]), [0, 0])

    x = torch.arange(64, dtype=torch.float32)
    p = -1 - torch.arange(16, dtype=torch.float32)
    orig, mid, out = (torch.empty_like(x) for _ in range(3))
    kernel[1](x, p, orig, mid, out, 5)
    expected = x.clone()
    expected[5:21] = p
    torch.testing.assert_close(orig, x)
    torch.testing.assert_close(mid, expected)
    expected[8:24] = p
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("reuse_alloc", (False, True))
def test_insert_slice_overlapping_source(reuse_alloc):

    @asctile.jit(always_compile=True, reuse_alloc=reuse_alloc)
    def kernel(x_ptr, out_ptr, offset: int):
        x = asctile.copy_in(asctile.global_tensor(x_ptr, [64]), [0], [64])
        updated = x.insert_slice(x, [offset])
        asctile.copy_out(updated, asctile.global_tensor(out_ptr, [64]), [0])

    x = torch.arange(64, dtype=torch.float32)
    for offset in (8, 3):
        out = torch.empty_like(x)
        kernel[1](x, out, offset)
        expected = x.clone()
        expected[offset:] = x[:-offset]
        torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("reuse_alloc", (False, True))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_insert_slice_1d_dynamic_offset(reuse_alloc, dtype):

    @asctile.jit(always_compile=True, reuse_alloc=reuse_alloc)
    def kernel(dst_ptr, src_ptr, out_ptr, offset: int):
        dst = asctile.copy_in(asctile.global_tensor(dst_ptr, [64]), [0], [64])
        src = asctile.copy_in(asctile.global_tensor(src_ptr, [32]), [0], [32])
        res = asctile.insert_slice(dst, src, [offset])
        asctile.copy_out(res, asctile.global_tensor(out_ptr, [64]), [0])

    dst = torch.arange(64, dtype=dtype)
    src = (torch.arange(32, dtype=torch.float32) + 100.0).to(dtype)
    for offset in (0, 3, 8, 32, 50, 56, 63, 64, 65, -1):
        out = torch.empty_like(dst)
        kernel[1](dst, src, out, offset)
        expected = dst.clone()
        if 0 <= offset < dst.numel():
            size = min(src.numel(), dst.numel() - offset)
            expected[offset:offset + size] = src[:size]
        torch.testing.assert_close(out, expected)


@asctile.jit(always_compile=True)
def insert_slice_2d_loop_kernel(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress, rows: asctile.ConstExpr,
                                cols: asctile.ConstExpr) -> None:
    x_gm = asctile.global_tensor(x_ptr, [rows, cols])
    out_gm = asctile.global_tensor(out_ptr, [rows, cols])
    mat = asctile.copy_in(x_gm, [0, 0], [rows, cols])
    for i in range(rows):
        row = asctile.copy(mat, [i, 0], [1, cols])
        upd = row * 2.0 + 1.0
        mat = asctile.insert_slice(mat, upd, [i, 0])
    asctile.copy_out(mat, out_gm, [0, 0])


def test_insert_slice_2d_loop_iter_arg():
    rows, cols = 16, 32
    x = torch.randn(rows, cols, dtype=torch.float32)
    out = torch.zeros_like(x)
    insert_slice_2d_loop_kernel[1](x, out, rows, cols)
    torch.testing.assert_close(out, x * 2.0 + 1.0)


@asctile.jit(always_compile=True)
def insert_slice_2d_strided_kernel(dst_ptr: asctile.GlobalAddress, src_ptr: asctile.GlobalAddress,
                                   out_ptr: asctile.GlobalAddress, r_off: int, c_off: int) -> None:
    dst_gm = asctile.global_tensor(dst_ptr, [16, 32])
    src_gm = asctile.global_tensor(src_ptr, [4, 16])
    out_gm = asctile.global_tensor(out_ptr, [16, 32])
    dst = asctile.copy_in(dst_gm, [0, 0], [16, 32])
    src = asctile.copy_in(src_gm, [0, 0], [4, 16])
    res = asctile.insert_slice(dst, src, [r_off, c_off])
    asctile.copy_out(res, out_gm, [0, 0])


@pytest.mark.parametrize("r_off, c_off", [(0, 0), (4, 8), (11, 16), (13, 24), (15, 23), (1, 3), (16, 0), (-1, 8)])
def test_insert_slice_2d_strided(r_off, c_off):
    dst = torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32)
    src = (torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16) + 1000.0)
    out = torch.zeros_like(dst)
    insert_slice_2d_strided_kernel[1](dst, src, out, r_off, c_off)
    expected = dst.clone()
    if 0 <= r_off < 16 and 0 <= c_off < 32:
        rows, cols = min(4, 16 - r_off), min(16, 32 - c_off)
        expected[r_off:r_off + rows, c_off:c_off + cols] = src[:rows, :cols]
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("reuse_alloc", [False, True])
def test_insert_slice_if_in_for(reuse_alloc):

    @asctile.jit(always_compile=True, reuse_alloc=reuse_alloc)
    def kernel(x_ptr, out_ptr, rows: int):
        x = asctile.copy_in(asctile.global_tensor(x_ptr, [8, 16]), [0, 0], [8, 16])
        buf = asctile.zeros_like(x)
        for i in asctile.range(rows):
            if i % 3 == 0:
                row = asctile.copy(x, [i, 0], [1, 16])
                buf = buf.insert_slice(row, [i, 0])
        asctile.copy_out(buf, asctile.global_tensor(out_ptr, [8, 16]), [0, 0])

    x = torch.arange(1, 129, dtype=torch.int32).reshape(8, 16)
    out = torch.empty_like(x)
    kernel[1](x, out, x.shape[0])
    expected = torch.zeros_like(x)
    expected[::3] = x[::3]
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("reuse_alloc", [False, True])
@pytest.mark.parametrize("skip", [0, 1, 3])
def test_shifted_rows_after_branch(reuse_alloc, skip):

    # Widening the selected BF16 tile must not overwrite its unread tail.
    @asctile.jit(always_compile=True, reuse_alloc=reuse_alloc)
    def kernel(x: asctile.GlobalAddress, y: asctile.GlobalAddress, offset: int, tiles: int):
        for i in asctile.range(tiles):
            src = asctile.global_tensor(x + i * 35 * 128, [35, 128])
            dst = asctile.global_tensor(y + i * 32 * 128, [32, 128])
            w = asctile.copy_in(src, [0, 0], [35, 128], real_shape=[35 - offset, 128], pad_value=0)
            if offset > 0:
                w = asctile.zeros_like(w).insert_slice(w, [offset, 0])
            tail = asctile.copy(w.to(asctile.float32), [3, 0], [32, 128], location="UB")
            asctile.copy_out(tail, dst, [0, 0])

    x = torch.arange(1, 71, dtype=torch.float32).view(2, 35, 1).expand(-1, -1, 128).to(torch.bfloat16).contiguous()
    y = torch.empty((2, 32, 128))
    kernel[1](x, y, skip, 2)
    torch.testing.assert_close(y, x[:, 3 - skip:35 - skip].float(), atol=0, rtol=0)
