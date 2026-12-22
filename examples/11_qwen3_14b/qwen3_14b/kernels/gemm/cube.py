# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 910B3 Cube primitives for full K stripes and strided attention products."""
import asc


@asc.jit
def product(a, b, c, rows: int, cols: int, depth: int, lda: int, ldb: int, ldc: int, transpose: asc.ConstExpr[bool],
            tm: asc.ConstExpr[int] = 128, a_nz: asc.ConstExpr[bool] = False, b_nz: asc.ConstExpr[bool] = False,
            c_nz: asc.ConstExpr[bool] = False, rotate: asc.ConstExpr[bool] = False, origin: int = 0,
            direction: int = 1):
    """C = A @ B or A @ B.T. K is 128-aligned. NZ pitches count rows per plane."""
    # Two 128-deep banks, at most 64 KiB in each of L0A and L0B.
    # L1 offsets are bytes, while LocalTensor lengths and slices count elements.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tm * 128)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tm * 128, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * tm * 128)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tm * 128)
    for row in asc.range(0, rows, tm):
        live = (rows - row).min(tm)
        for col in asc.range(0, cols, 128):
            width = (cols - col).min(128)
            for stripe in asc.range(depth // 128):
                slot = stripe % 2
                ao = slot * tm * 128
                bo = slot * 16384
                inner = stripe * 128
                if rotate:
                    # P and V stay in logical order. Traverse paired pages in
                    # the native PV reduction order, preserving each pair.
                    groups = depth // 256
                    source = (origin + direction * (stripe // 2) + groups) % groups
                    inner = source * 256 + stripe % 2 * 128
                if stripe >= 2:
                    asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
                if a_nz:
                    asc.data_copy(a1[ao:], a[inner * lda + row * 16:], asc.DataCopyParams(8, tm, lda - tm, 0))
                else:
                    asc.data_copy(a1[ao:], a[row * lda + inner:], asc.Nd2NzParams(1, live, 128, 0, lda, tm, 1, 0))
                if b_nz:
                    # The output panel may be only part of the packed weight (e.g. O).
                    asc.data_copy(b1[bo:], b[inner * ldb + col * 16:], asc.DataCopyParams(8, 128, ldb - 128, 0))
                elif transpose:
                    asc.data_copy(b1[bo:], b[col * ldb + inner:], asc.Nd2NzParams(1, width, 128, 0, ldb, 128, 1, 0))
                else:
                    asc.data_copy(b1[bo:], b[inner * ldb + col:], asc.Nd2NzParams(1, 128, 128, 0, ldb, 128, 1, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
                if stripe >= 1:
                    asc.wait_flag(asc.HardEvent.M_MTE1, 0)
                for part in asc.static_range(tm // 16):
                    asc.load_data(a2[ao + part * 2048:], a1[ao + part * 256:],
                                  asc.LoadData2DParams(0, 8, tm // 16, 0, 0, False, 0))
                if transpose:
                    asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                else:
                    for part in asc.static_range(8):
                        asc.load_data(b2[bo + part * 2048:], b1[bo + part * 256:],
                                      asc.LoadData2DParams(0, 8, 8, 0, 0, True, 0))
                if stripe + 2 < depth // 128:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                asc.mmad(
                    acc, a2[ao:], b2[bo:],
                    asc.MmadParams(m=tm, n=128, k=128, unit_flag=0, cmatrix_source=False,
                                   cmatrix_init_val=(stripe == 0)))
                # The M -> MTE1 -> M dependency also orders accumulation in CO1.
                if stripe + 1 < depth // 128:
                    asc.set_flag(asc.HardEvent.M_MTE1, 0)
            asc.set_flag(asc.HardEvent.M_FIX, 0)
            asc.wait_flag(asc.HardEvent.M_FIX, 0)
            if c_nz:
                asc.fixpipe(
                    c[col * ldc + row * 16:], acc,
                    asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tm, dst_stride=ldc,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
            else:
                asc.fixpipe(
                    c[row * ldc + col:], acc,
                    asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tm, dst_stride=ldc,
                                          quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def query_key(a, b, c, rows: int, cols: int, ldc: int, tm: asc.ConstExpr[int], lda: asc.ConstExpr[int] = 128,
              swap: asc.ConstExpr[bool] = False):
    """Keep each query tile in L0A across all 256-wide key stripes."""
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, tm * 128)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * tm * 128, 65536)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, tm * 128)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tm * 256)
    for row in asc.range(0, rows, tm):
        live = (rows - row).min(tm)
        asc.data_copy(a1, a[row * lda:], asc.Nd2NzParams(1, live, 128, 0, lda, tm, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
        for part in asc.static_range(tm // 16):
            if swap:
                # Apply the same 64-channel permutation to both NZ operands.
                for half in asc.static_range(2):
                    asc.load_data(a2[part * 2048 + half * 1024:], a1[part * 256 + (1 - half) * tm * 64:],
                                  asc.LoadData2DParams(0, 4, tm // 16, 0, 0, False, 0))
            else:
                asc.load_data(a2[part * 2048:], a1[part * 256:], asc.LoadData2DParams(0, 8, tm // 16, 0, 0, False, 0))
        for col in asc.range(0, cols, 128):
            width = (cols - col).min(128)
            # Each 128-key stripe owns one L1, L0B and CO1 slot.
            # Retire Fixpipe only on reuse of the same slot.
            slot = col // 128 % 2
            base = slot * 16384
            if col >= 256:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.data_copy(b1[base:], b[col * 128:], asc.Nd2NzParams(1, width, 128, 0, 128, 128, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
            if col >= 256:
                asc.wait_flag(asc.HardEvent.FIX_MTE1, slot)
            if swap:
                asc.load_data(b2[base:], b1[base + 8192:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
                asc.load_data(b2[base + 8192:], b1[base:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
            else:
                asc.load_data(b2[base:], b1[base:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
            if col + 256 < cols:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.set_flag(asc.HardEvent.MTE1_M, 0)
            asc.wait_flag(asc.HardEvent.MTE1_M, 0)
            asc.mmad(acc[slot * tm * 128:], a2, b2[base:],
                     asc.MmadParams(m=tm, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=True))
            asc.set_flag(asc.HardEvent.M_FIX, 0)
            asc.wait_flag(asc.HardEvent.M_FIX, 0)
            asc.fixpipe(
                c[row * ldc + col:], acc[slot * tm * 128:],
                asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tm, dst_stride=ldc,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
            if col + 256 < cols:
                asc.set_flag(asc.HardEvent.FIX_MTE1, slot)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def packed_tile(a, b, c, m: int, n: int, k: int, panel: asc.ConstExpr[int], input_nz: asc.ConstExpr[bool],
                output_nz: asc.ConstExpr[bool], pieces: asc.ConstExpr[int]):
    """Project 128 rows onto 256 channels, preserving the natural K traversal."""
    # The 256-deep L1 slabs use 384 KiB including both slots. Each A stripe
    # feeds twice as many channels as the 128-column attention primitive.
    tm, tn, step = 128, 256, 64
    slab = step * pieces
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tm * slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tm * slab, 2 * tn * slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tm * tn)
    groups = k // slab
    for group in asc.range(groups):
        slot = group % 2
        ao = slot * tm * slab
        bo = slot * tn * slab
        inner = group * slab
        if group >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        if input_nz:
            asc.data_copy(a1[ao:], a[inner * m:], asc.DataCopyParams(slab // 16, tm, m - tm, 0))
        else:
            asc.data_copy(a1[ao:], a[inner:], asc.Nd2NzParams(1, tm, slab, 0, k, tm, 1, 0))
        asc.data_copy(b1[bo:], b[inner * panel:], asc.DataCopyParams(slab // 16, tn, panel - tn, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        for piece in asc.static_range(pieces):
            chunk = group * pieces + piece
            bank = piece % 2
            base = bank * 16384
            # Keep L1 prefetch independent. Retire the previous MMAD before
            # issuing the next LoadData, even when switching L0 banks.
            if chunk >= 1:
                asc.wait_flag(asc.HardEvent.M_MTE1, 0)
            for part in asc.static_range(tm // 16):
                asc.load_data(a2[base + part * step * 16:], a1[ao + piece * tm * step + part * 256:],
                              asc.LoadData2DParams(0, step // 16, tm // 16, 0, 0, False, 0))
            asc.load_data(b2[base:], b1[bo + piece * tn * step:],
                          asc.LoadData2DParams(0, tn * step // 256, 1, 0, 0, False, 0))
            if piece == pieces - 1:
                if group + 2 < groups:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.set_flag(asc.HardEvent.MTE1_M, bank)
            asc.wait_flag(asc.HardEvent.MTE1_M, bank)
            asc.mmad(
                acc, a2[base:], b2[base:],
                asc.MmadParams(m=tm, n=tn, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(chunk == 0)))
            # MTE1_M on the next iteration closes the accumulation chain.
            if chunk + 1 < groups * pieces:
                asc.set_flag(asc.HardEvent.M_MTE1, 0)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    if output_nz:
        asc.fixpipe(
            c, acc,
            asc.FixpipeParamsV220(n_size=tn, m_size=tm, src_stride=tm, dst_stride=m, quant_pre=asc.QuantModes.F322BF16),
            asc.FixpipeConfig.cfg_nz())
    else:
        asc.fixpipe(
            c, acc,
            asc.FixpipeParamsV220(n_size=tn, m_size=tm, src_stride=tm, dst_stride=n, quant_pre=asc.QuantModes.F322BF16),
            asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
