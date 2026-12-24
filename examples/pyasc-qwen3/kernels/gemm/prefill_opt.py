# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Opt-in 910B4 BF16 prefill kernels with a common panel-256 checkpoint.

All arguments keep their logical 2-D shapes. Weight storage is always
[N/256, K/16, 256, 16]. A panel input is [K/64, M/16, 4, 16, 16], whereas
NZ inputs/outputs are [channels/16, M, 16]. Only ND is ordinary row-major.
LocalTensor base addresses are in bytes, sizes and slices in elements.
K64 occupies four 16x16 BF16 fractals per 16 rows. A load of live rows
therefore repeats live/4 times (at most 64). Each fractal spans 512 bytes.

At full size, A and the 256-column variants request 48 KiB per 4,194,304
FLOPs before cache reuse and stores. Compared with 128x256 tiling, 256x128
halves the number of B fetches across M and doubles A fetches across N.
B2 spends 32 KiB per 2,097,152 FLOPs to make a second CO1 slot available.

With automatic sync off, a reverse event is a credit for one free slot.
Seed it once per core, consume it before writing, return it after the last
reader and drain it once at exit. Forward events publish each write exactly
once. A writer cannot publish twice before the reader consumes the first
event because the reader also returns the credit. TPipe reserves M_MTE1
IDs 0..2. The L0 slots therefore use IDs 3 and 4 on that pair, 0 and 1
elsewhere. Credits span jobs, with no whole-pipe fences.
"""

import ctypes

import asc
import asc.runtime.config as config
import torch

__all__ = ["l1_reuse_pingpong", "direct_prefill_v2", "l1_nd_pingpong", "a2_prefill", "verify_bucket"]


@asc.jit
def _tile_index(job, row_tiles, n_tiles: asc.ConstExpr[int], group: asc.ConstExpr[int], m_first: asc.ConstExpr[bool]):
    # Adjacent jobs share B when M varies fastest, A when N varies fastest.
    if group == 0:
        row = job % row_tiles
        col = job // row_tiles
    elif m_first:
        first = job // (group * n_tiles) * group
        size = row_tiles - first
        if size > group:
            size = group + job * 0
        local = job - first * n_tiles
        row = first + local % size
        col = local // size
    else:
        local = job % (group * row_tiles)
        row = local // group
        col = job // (group * row_tiles) * group + local % group
    return row * n_tiles + col


@asc.jit
def _live_rows(rows, row, tm: asc.ConstExpr[int]):
    live = rows - row
    if live > tm:
        live = tm + row * 0
    return live


@asc.jit
def _store(y, co, row, col, live, rows, columns: asc.ConstExpr[int], tn: asc.ConstExpr[int],
           packed: asc.ConstExpr[bool]):
    # Every MMAD uses its actual, 16-aligned row count, including the tail.
    if packed:
        asc.fixpipe(
            y[col * rows + row * 16:], co,
            asc.FixpipeParamsV220(n_size=tn, m_size=live, src_stride=live, dst_stride=rows,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
    else:
        asc.fixpipe(
            y[row * columns + col:], co,
            asc.FixpipeParamsV220(n_size=tn, m_size=live, src_stride=live, dst_stride=columns,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())


@asc.jit
def _start_l1(co_slots: asc.ConstExpr[int]):
    for bank in asc.static_range(2):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + bank)
    for half in asc.static_range(co_slots):
        asc.set_flag(asc.HardEvent.FIX_M, half)


@asc.jit
def _drain_l1(co_slots: asc.ConstExpr[int]):
    for bank in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3 + bank)
    for half in asc.static_range(co_slots):
        asc.wait_flag(asc.HardEvent.FIX_M, half)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def l1_reuse_pingpong_kernel(
    a: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    columns: asc.ConstExpr[int],
    inputs: asc.ConstExpr[int],
    packed: asc.ConstExpr[bool],
    group: asc.ConstExpr[int],
):
    # A1 [0,64) KiB, B1 [64,96) KiB. The two K64 slots in L0A and
    # L0B consume 2*32 and 2*16 KiB respectively. Each B serves both MMADs.
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(output)
    # A1: [0, 65536) B; B1: [65536, 98304) B; A2/B2: 32768 bf16 (64 KiB); CO1: 32768 fp32 (128 KiB).
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 32768)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 65536, 16384)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    row_tiles, n_tiles = (rows + 255) // 256, columns // 128
    _start_l1(1)
    for job in asc.range(asc.get_block_idx(), row_tiles * n_tiles, asc.get_block_num()):
        tile = _tile_index(job, row_tiles, n_tiles, group, False)
        row, col = tile // n_tiles * 256, tile % n_tiles * 128
        live = _live_rows(rows, row, 256)
        upper = _live_rows(rows, row, 128)
        base = col // 256 * inputs * 256 + col % 256 * 16
        asc.wait_flag(asc.HardEvent.FIX_M, 0)
        for step in asc.range(inputs // 64):
            slot = step % 2
            # Per-slot elements: A = 256*64 = 16384 bf16 (32 KiB), B = 128*64 = 8192 bf16 (16 KiB).
            ao, bo = slot * 16384, slot * 8192
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.data_copy(a1[ao:], x[(step * rows + row) * 64:], count=live * 64)
            # Four K16 stripes, taking the same 128 of 256 columns in each.
            asc.data_copy(b1[bo:], w[base + step * 16384:], asc.DataCopyParams(4, 128, 128, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
            asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
            asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, live // 4, 1, 0, 0, False, 0))
            # Keep the two L0B slots in different 32 KiB banks.
            # 32 = 128*64 / 256 contiguous 16x16 fractals.
            asc.load_data(b2[ao:], b1[bo:], asc.LoadData2DParams(0, 32, 1, 0, 0, False, 0))
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.set_flag(asc.HardEvent.MTE1_M, slot)
            asc.wait_flag(asc.HardEvent.MTE1_M, slot)
            asc.mmad(
                co, a2[ao:], b2[ao:],
                asc.MmadParams(m=upper, n=128, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(step == 0)))
            if live > 128:
                # Lower half: CO1 +16384 fp32 (128x128), A2 +8192 bf16 (128x64).
                asc.mmad(
                    co[16384:], a2[ao + 8192:], b2[ao:],
                    asc.MmadParams(m=live - 128, n=128, k=64, unit_flag=0, cmatrix_source=False,
                                   cmatrix_init_val=(step == 0)))
            asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        _store(y, co, row, col, upper, rows, columns, 128, packed)
        if live > 128:
            _store(y, co[16384:], row + 128, col, live - 128, rows, columns, 128, packed)
        asc.set_flag(asc.HardEvent.FIX_M, 0)
    _drain_l1(1)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def direct_prefill_v2_kernel(
    a: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    columns: asc.ConstExpr[int],
    inputs: asc.ConstExpr[int],
    packed: asc.ConstExpr[bool],
    group: asc.ConstExpr[int],
    tn: asc.ConstExpr[int],
    m_first: asc.ConstExpr[bool],
    tm: asc.ConstExpr[int],
    unroll: asc.ConstExpr[int],
):
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(output)
    # A2/B2: 32768 bf16 (64 KiB, two 16384-elem banks); CO1: 32768 fp32 (128 KiB, co_slots of 128/co_slots KiB).
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    row_tiles, n_tiles = (rows + tm - 1) // tm, columns // tn
    co_slots = 256 // tn
    for bank in asc.static_range(2):
        asc.set_flag(asc.HardEvent.M_MTE2, bank)
    for half in asc.static_range(co_slots):
        asc.set_flag(asc.HardEvent.FIX_M, half)
    for job in asc.range(asc.get_block_idx(), row_tiles * n_tiles, asc.get_block_num()):
        tile = _tile_index(job, row_tiles, n_tiles, group, m_first)
        row, col = tile // n_tiles * tm, tile % n_tiles * tn
        live = _live_rows(rows, row, tm)
        base = col // 256 * inputs * 256 + col % 256 * 16
        # job parity is constant on an even grid. Use the per-core ordinal.
        dst = job // asc.get_block_num() % co_slots
        offset = dst * 16384
        # This wait is on Cube only. MTE2 can fill both free operand slots.
        asc.wait_flag(asc.HardEvent.FIX_M, dst)
        for outer in asc.range(inputs // (64 * unroll)):
            for inner in asc.static_range(unroll):
                step = outer * unroll + inner
                slot = step % 2
                operand = slot * 16384
                asc.wait_flag(asc.HardEvent.M_MTE2, slot)
                asc.load_data(a2[operand:], x[(step * rows + row) * 64:],
                              asc.LoadData2DParams(0, live // 4, 1, 0, 0, False, 0))
                if tn == 256:
                    # 64 = 256*64 / 256 fractals; 16384 = 64*256 bf16 per K64 weight panel.
                    asc.load_data(b2[operand:], w[base + step * 16384:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
                else:
                    # A half panel is four runs of 8 fractals, separated by
                    # 8 skipped fractals. One contiguous 32-repeat load is wrong.
                    # 2048 = 128*16 bf16 (half panel), 4096 = 256*16 bf16 (full panel) per K16 stripe.
                    for stripe in asc.static_range(4):
                        asc.load_data(b2[operand + stripe * 2048:], w[base + step * 16384 + stripe * 4096:],
                                      asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
                asc.set_flag(asc.HardEvent.MTE2_M, slot)
                asc.wait_flag(asc.HardEvent.MTE2_M, slot)
                asc.mmad(
                    co[offset:], a2[operand:], b2[operand:],
                    asc.MmadParams(m=live, n=tn, k=64, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(step == 0)))
                asc.set_flag(asc.HardEvent.M_MTE2, slot)
        asc.set_flag(asc.HardEvent.M_FIX, dst)
        asc.wait_flag(asc.HardEvent.M_FIX, dst)
        _store(y, co[offset:], row, col, live, rows, columns, tn, packed)
        asc.set_flag(asc.HardEvent.FIX_M, dst)
    for bank in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.M_MTE2, bank)
    for half in asc.static_range(co_slots):
        asc.wait_flag(asc.HardEvent.FIX_M, half)


@asc.jit
def _stage_activation(a1, x, ao, k, row, rows, live, inputs: asc.ConstExpr[int], chunks: asc.ConstExpr[int],
                      panel_input: asc.ConstExpr[bool], nz_input: asc.ConstExpr[bool], tm: asc.ConstExpr[int]):
    if panel_input:
        if chunks == 1:
            asc.data_copy(a1[ao:], x[k * rows + row * 64:], count=live * 64)
        else:
            # Panel K64 chunks: live*4 blocks of 32 B (live*64 bf16), gap (rows-live)*4 / (tm-live)*4.
            asc.data_copy(a1[ao:], x[k * rows + row * 64:],
                          asc.DataCopyParams(chunks, live * 4, (rows - live) * 4, (tm - live) * 4))
    elif nz_input:
        # Full-NZ [K/16, M, 16]: 4*chunks K16 stripes of live 32-B blocks, gaps rows-live and tm-live.
        asc.data_copy(a1[ao:], x[k * rows + row * 16:], asc.DataCopyParams(4 * chunks, live, rows - live, tm - live))
    else:
        # Nd2NzParams: nd_num=1, live x (64*chunks), src_d_value=inputs, dst_nz_c0_stride=tm.
        asc.data_copy(a1[ao:], x[row * inputs + k:], asc.Nd2NzParams(1, live, 64 * chunks, 0, inputs, tm, 1, 0))


@asc.jit
def _load_activation(a2, a1, operand, src, live, tm: asc.ConstExpr[int], panel_input: asc.ConstExpr[bool]):
    if panel_input:
        asc.load_data(a2[operand:], a1[src:], asc.LoadData2DParams(0, live // 4, 1, 0, 0, False, 0))
    else:
        # Gather four K16 fractals per row fractal from the L1 NZ pitch.
        # 1024 = 4*256 bf16 (16x64) per lane; src_stride=tm/16 steps across C0 slices.
        if live == tm:
            for lane in asc.static_range(tm // 16):
                asc.load_data(a2[operand + lane * 1024:], a1[src + lane * 256:],
                              asc.LoadData2DParams(0, 4, tm // 16, 0, 0, False, 0))
        else:
            for lane in asc.range(live // 16):
                asc.load_data(a2[operand + lane * 1024:], a1[src + lane * 256:],
                              asc.LoadData2DParams(0, 4, tm // 16, 0, 0, False, 0))


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def l1_nd_pingpong_kernel(
    a: asc.GlobalAddress,
    weight: asc.GlobalAddress,
    output: asc.GlobalAddress,
    rows: int,
    columns: asc.ConstExpr[int],
    inputs: asc.ConstExpr[int],
    packed: asc.ConstExpr[bool],
    group: asc.ConstExpr[int],
    panel_input: asc.ConstExpr[bool],
    nz_input: asc.ConstExpr[bool],
    chunks: asc.ConstExpr[int],
    reuse: asc.ConstExpr[int],
    retained: asc.ConstExpr[int],
    tm: asc.ConstExpr[int],
    tn: asc.ConstExpr[int],
    co_slots: asc.ConstExpr[int],
):
    # C streams full 256-column B panels. A2 keeps A's 128-column B but
    # accumulates all rows in a single CO1 matrix, so one FIX suffices.
    # The original split CO1 halves cannot simply be stored as one NZ tile.
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(output)
    # A1: [0, 2*a_size) B (retained + 2 streaming banks, bf16); B1: [2*a_size, 2*a_size + 4*tn*64*chunks) B.
    # A2/B2: 32768 bf16 (64 KiB) each; CO1: 32768 fp32 (128 KiB, 1x32768 or 2x16384 slots).
    a_size = tm * 64 * (retained + 2 * chunks)
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, a_size)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * a_size, 2 * tn * 64 * chunks)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    row_tiles, n_tiles = (rows + tm - 1) // tm, columns // (tn * reuse)
    _start_l1(co_slots)
    for job in asc.range(asc.get_block_idx(), row_tiles * n_tiles, asc.get_block_num()):
        tile = _tile_index(job, row_tiles, n_tiles, group, False)
        row = tile // n_tiles * tm
        live = _live_rows(rows, row, tm)
        for sibling in asc.range(reuse):
            col = (tile % n_tiles * reuse + sibling) * tn
            if tn == 256:
                base = col * inputs
            else:
                base = col // 256 * inputs * 256 + col % 256 * 16
            # Small verify products fit two independent CO1 slots. The
            # ordinal is per core, even when the launch uses 20 cores.
            if co_slots == 1:
                dst = 0
            else:
                dst = (job // asc.get_block_num() * reuse + sibling) % co_slots
            offset = dst * 16384
            asc.wait_flag(asc.HardEvent.FIX_M, dst)
            for batch in asc.range(inputs // (64 * chunks)):
                bank = batch % 2
                ao = (retained + bank * chunks) * tm * 64
                bo = bank * tn * 64 * chunks
                if retained:
                    if batch * chunks < retained:
                        ao = batch * chunks * tm * 64
                k = batch * 64 * chunks
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
                if retained:
                    if sibling == 0 or batch * chunks >= retained:
                        _stage_activation(a1, x, ao, k, row, rows, live, inputs, chunks, panel_input, nz_input, tm)
                else:
                    _stage_activation(a1, x, ao, k, row, rows, live, inputs, chunks, panel_input, nz_input, tm)
                if tn == 256:
                    # 16384 = 256*64 bf16 per K64 full weight panel.
                    asc.data_copy(b1[bo:], w[base + k * 256:], count=16384 * chunks)
                else:
                    # Half panel: 4*chunks K16 stripes, 128 of 256 blocks (32 B each), src_stride=128.
                    asc.data_copy(b1[bo:], w[base + k * 256:], asc.DataCopyParams(4 * chunks, 128, 128, 0))
                asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
                for inner in asc.static_range(chunks):
                    step = batch * chunks + inner
                    slot = step % 2
                    operand = slot * 16384
                    asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
                    _load_activation(a2, a1, operand, ao + inner * tm * 64, live, tm, panel_input)
                    # tn // 4 = tn * 64 / 256 contiguous 16x16 fractals for K64.
                    asc.load_data(b2[operand:], b1[bo + inner * tn * 64:],
                                  asc.LoadData2DParams(0, tn // 4, 1, 0, 0, False, 0))
                    if inner == chunks - 1:
                        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                    asc.set_flag(asc.HardEvent.MTE1_M, slot)
                    asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                    asc.mmad(
                        co[offset:], a2[operand:], b2[operand:],
                        asc.MmadParams(m=live, n=tn, k=64, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(step == 0)))
                    asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
            asc.set_flag(asc.HardEvent.M_FIX, dst)
            asc.wait_flag(asc.HardEvent.M_FIX, dst)
            _store(y, co[offset:], row, col, live, rows, columns, tn, packed)
            asc.set_flag(asc.HardEvent.FIX_M, dst)
    _drain_l1(co_slots)


def _launch(kernel, x, weight, packed_output, tm, tn, group, *options):
    if x.ndim != 2 or weight.ndim != 2 or x.size(1) != weight.size(1):
        raise ValueError("Expected [M,K] activations and [N,K] weights")
    if x.device.type != "npu" or x.device != weight.device or x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("Expected BF16 inputs on the same NPU")
    if not x.is_contiguous() or not weight.is_contiguous() or x.data_ptr() % 32 or weight.data_ptr() % 32:
        raise ValueError("Expected contiguous, 32-byte aligned physical storage")
    rows, inputs = x.shape
    columns = weight.size(0)
    if rows % 16 or inputs % 64 or not inputs or not columns or columns % 256:
        raise ValueError("Expected M aligned to 16, K to 64 and N to 256")
    if max(rows, inputs) > 65535 or max(rows * inputs, columns * inputs, rows * columns) >= 2**31:
        raise ValueError("Projection exceeds 16-bit DMA strides or signed 32-bit element offsets")
    if group not in (0, 1, 2, 4, 8) or (group and columns % (tn * group)):
        raise ValueError("Expected group 0 (all rows first) or 1, 2, 4 or 8 complete column tiles")
    y = x.new_empty((rows, columns))
    if rows:
        jobs = ((rows + tm - 1) // tm) * (columns // tn)
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        # Cap launch grid at the 20 AIC cores on Ascend 910B4.
        kernel[min(20, jobs), stream](x, weight, y, rows, columns, inputs, packed_output, group, *options)
    return y


def l1_reuse_pingpong(x, weight, *, packed_output: bool = False, group=4):
    """A. Panel input, 256x128, sharing one staged B across two 128-row products.

    CO1 halves start at FP32 elements 0 and 16384. MTE1 releases L1 after
    loading both operands. Cube releases L0 only after the last live half.
    One FIX_M covers both stores, even when only the upper half is live.
    """
    return _launch(l1_reuse_pingpong_kernel, x, weight, packed_output, 256, 128, group)


def direct_prefill_v2(x, weight, *, packed_output: bool = False, tm=128, tn=256, group=4, m_first=False, unroll=1):
    """B. Direct panel input, up to 128 rows, K64. L0A slots are 16 KiB each.

    B1 uses 32 KiB L0B slots and one 128 KiB accumulator. B2 (tn=128)
    uses 16 KiB L0B slots and alternates two 64 KiB CO1 slots per core.
    M_MTE2 protects only operands. FIX_M protects only the chosen CO1 slot.
    m_first varies rows fastest inside a group, otherwise columns vary first.
    """
    if tm not in (64, 96, 128) or unroll not in (1, 2, 4) or x.size(-1) % (64 * unroll):
        raise ValueError("Invalid row tile or incomplete K64 unroll group")
    if tn not in (128, 256):
        raise ValueError("Expected tn=128 or tn=256")
    return _launch(direct_prefill_v2_kernel, x, weight, packed_output, tm, tn, group, tn, m_first, tm, unroll)


def _staged(x, weight, packed_output, input_layout, group, k_l1, reuse, tm, tn):
    if k_l1 not in (64, 128, 256) or x.size(-1) % k_l1:
        raise ValueError("Expected complete 64, 128 or 256 channel L1 tiles")
    # rows <= 16384 keeps uint16 DataCopyParams src_stride = (rows - live) * 4 <= 65472.
    if k_l1 > 64 and input_layout == "panel" and x.size(0) > 16384:
        raise ValueError("Panel stride exceeds the DMA field")
    if input_layout not in ("nd", "nz", "panel"):
        raise ValueError("Expected input_layout='nd', 'nz' or 'panel'")
    if reuse not in (1, 2, 4) or weight.size(0) % (256 * reuse):
        raise ValueError("Expected complete groups of 1, 2 or 4 weight panels")
    # A2 streams independent half panels unless retention is requested.
    siblings = 1 if reuse == 1 else 256 * reuse // tn
    chunks = k_l1 // 64
    # 512 KiB shared L1, two streaming banks and a whole number of
    # retained K batches. L0A/B always ping-pong at K64, even for K256.
    available = 262144 - 2 * (tm + tn) * k_l1
    retained = min(available // (tm * k_l1), x.size(1) // k_l1) * chunks if reuse > 1 else 0
    # Two 64 KiB (16384 fp32) CO1 slots when tm*tn fits in half of the 128 KiB accumulator.
    co_slots = 2 if tm * tn <= 16384 else 1
    return _launch(l1_nd_pingpong_kernel, x, weight, packed_output, tm, tn * siblings, group, input_layout == "panel",
                   input_layout == "nz", chunks, siblings, retained, tm, tn, co_slots)


def l1_nd_pingpong(x, weight, *, packed_output: bool = False, input_layout="nd", group=4, k_l1=64, reuse=1):
    """C. Direct ND, full NZ or panel input with contiguous 256-column B."""
    return _staged(x, weight, packed_output, input_layout, group, k_l1, reuse, 128, 256)


def a2_prefill(x, weight, *, packed_output=False, input_layout="panel", k_l1=64, reuse=1):
    """A_nd_fast / A_k256 / A_reuse4. One tall MMAD per K64 and one FIX per tile."""
    return _staged(x, weight, packed_output, input_layout, 4 if reuse == 1 else 0, k_l1, reuse, 256, 128)


def verify_bucket(x, weight, *, packed_output=False, input_layout="panel"):
    """Exact live M, K256 staging and independent CO1 slots when capacity permits."""
    rows = x.size(0)
    if rows not in (64, 96, 128, 192):
        raise ValueError("Expected a 64, 96, 128 or 192 row verify bucket")
    # With 4096 outputs, N256 would only give 16 jobs for 20 Cube cores.
    # For the wide gate, prefer contiguous B when it fits the accumulator.
    tn = 256 if weight.size(0) == 24576 and rows <= 128 else 128
    return _staged(x, weight, packed_output, input_layout, 4, 256, 1, rows, tn)
