# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Double-buffered 128x128 Cube steps for prefill QK and PV.

One producer/consumer ring per core runs across products. A reverse event
means the corresponding slot is free. The forward event publishes the
data in that slot. Do not re-prime the rings between QK and PV.

On 910B4 TPipe uses M_MTE1 IDs 0..2. Keep that range free on *each*
manual pipe pair. A2 IDs 3,4 belong to the two slots and 5 to shared Q
(M_MTE1 here, MTE1_MTE2 for v2's L1 Q). Memory offsets still use 0,1.
"""

import asc

from .raw_prefill_tiles import copy_a_l0

TILE = 128 * 128


@asc.jit
def prime_slots():
    for slot in asc.static_range(2):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 3 + slot)  # L1 P/B
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)  # L0 A/B
        asc.set_flag(asc.HardEvent.FIX_M, 3 + slot)  # L0 C


@asc.jit
def drain_slots():
    for slot in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 3 + slot)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
        asc.wait_flag(asc.HardEvent.FIX_M, 3 + slot)


@asc.jit
def _load_right(b1, right, pages, zeros, table_base, head, page, remaining, paged: asc.ConstExpr[bool],
                width: asc.ConstExpr[int]):
    if paged:
        physical = pages.get_value(table_base + page).cast(asc.int64)
        # 8 KV heads/page; one NZ page-head is [8 stripes, 128 tokens, 16 BF16] = 16384 BF16 = TILE (32 KiB).
        addr = (physical * 8 + head) * TILE
        if remaining < width:
            # The final 1..63 positions of a rounded chunk have no defined
            # KV. Never multiply by stale V (even zero times NaN is NaN).
            gap = width - remaining
            # DataCopyParams(block_count, block_len, src_stride, dst_stride) in 32 B blocks (16 BF16/row in a stripe).
            asc.data_copy(b1, right[addr:], asc.DataCopyParams(8, remaining, 128 - remaining, gap))
            asc.data_copy(b1[remaining * 16:], zeros, asc.DataCopyParams(8, gap, 0, remaining))
        else:
            if width == 128:
                asc.data_copy(b1, right[addr:], count=TILE)
            else:
                # Compact the eight NZ stripes for n=64 / k=64 MMAD.
                # 8 stripes x 64 blocks (32 B each), skipping the upper 64 rows of each 128-row page stripe.
                asc.data_copy(b1, right[addr:], asc.DataCopyParams(8, 64, 64, 0))
    else:
        # Nd2NzParams: nd_num=1, n=width, d=128, src_nd_stride=0, src_d=128, dst_nz_c0_stride=width, n_stride=1, 0.
        asc.data_copy(b1, right[table_base + page * TILE:], asc.Nd2NzParams(1, width, 128, 0, 128, width, 1, 0))


@asc.jit
def _fix(dest, co, rows, stride, slot, width: asc.ConstExpr[int]):
    asc.set_flag(asc.HardEvent.M_FIX, 3 + slot)
    asc.wait_flag(asc.HardEvent.M_FIX, 3 + slot)
    asc.fixpipe(
        dest,
        co,
        asc.FixpipeParamsV220(n_size=width, m_size=rows, src_stride=rows, dst_stride=stride),
        asc.FixpipeConfig.cfg_row_major(),
    )
    asc.set_flag(asc.HardEvent.FIX_M, 3 + slot)


@asc.jit
def qk_columns(q1, a2, b1, b2, co, dest, rows, cols, idx, slot, width: asc.ConstExpr[int],
               release_l1: asc.ConstExpr[bool]):
    if idx == 0:
        copy_a_l0(a2, q1, 128)
    # Copy width*128/256 = width//2 contiguous 16x16 BF16 fractals from NZ B1 to L0B (no transpose; Q @ K^T).
    asc.load_data(b2, b1, asc.LoadData2DParams(0, width // 2, 1, 0, 0, False, 0))
    if release_l1:
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 3 + slot)
    asc.set_flag(asc.HardEvent.MTE1_M, 3 + slot)
    asc.wait_flag(asc.HardEvent.MTE1_M, 3 + slot)
    asc.wait_flag(asc.HardEvent.FIX_M, 3 + slot)
    asc.mmad(co, a2, b2, asc.MmadParams(m=rows, n=width, k=128, unit_flag=0, cmatrix_source=False,
                                        cmatrix_init_val=True))
    asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
    _fix(dest[idx * 128:], co, rows, cols, slot, width)


@asc.jit
def pv_depth(a1, a2, b1, b2, co, rows, idx, slot, width: asc.ConstExpr[int], release_l1: asc.ConstExpr[bool]):
    copy_a_l0(a2, a1, width)
    # Transpose width//16 K-groups x 8 N-stripes of 16x16 BF16 (256 elems/fractal, 2048 elems/K-group) into L0B.
    for group in asc.static_range(width // 16):
        asc.load_data(b2[group * 2048:], b1[group * 256:], asc.LoadData2DParams(0, 8, width // 16, 0, 0, True, 0))
    if release_l1:
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 3 + slot)
    asc.set_flag(asc.HardEvent.MTE1_M, 3 + slot)
    asc.wait_flag(asc.HardEvent.MTE1_M, 3 + slot)
    if idx == 0:
        asc.wait_flag(asc.HardEvent.FIX_M, 3)
    asc.mmad(co, a2, b2,
             asc.MmadParams(m=rows, n=128, k=width, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(idx == 0)))
    asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)


@asc.jit
def _step(q1, a1, a2, b1, b2, co, prob, right, dest, pages, zeros, table_base, head, first, length, rows, cols, idx,
          pv: asc.ConstExpr[bool], paged: asc.ConstExpr[bool], width: asc.ConstExpr[int]):
    slot = idx % 2
    off = slot * TILE
    page = first + idx
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 3 + slot)
    if pv:
        # Nd2NzParams: nd_num=1, n=rows, d=width, src_nd_stride=0, src_d=cols, dst_nz_c0_stride=128, n_stride=1, 0.
        asc.data_copy(a1[off:], prob[idx * 128:], asc.Nd2NzParams(1, rows, width, 0, cols, 128, 1, 0))
    _load_right(b1[off:], right, pages, zeros, table_base, head, page, length - page * 128, paged, width)
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3 + slot)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3 + slot)
    asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
    if pv:
        pv_depth(a1[off:], a2[off:], b1[off:], b2[off:], co, rows, idx, slot, width, True)
    else:
        qk_columns(q1, a2, b1[off:], b2[off:], co[off:], dest, rows, cols, idx, slot, width, True)


@asc.jit
def product(q1, prob, right, dest, pages, zeros, table_base, head, first, length, rows, cols, pv: asc.ConstExpr[bool],
            paged: asc.ConstExpr[bool]):
    # L1 byte offsets: P [0,64 KiB), K/V [64,128 KiB), Q [128,160 KiB).
    # L0A/B each hold two BF16 tiles. L0C holds two FP32 tiles.
    # L1: A1 [0, 65536) B, B1 [65536, 131072) B, each 2 * TILE = 32768 BF16; L0C: 2 * TILE = 32768 FP32 (128 KiB).
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * TILE)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 65536, 2 * TILE)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * TILE)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * TILE)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 2 * TILE)
    for idx in asc.range(cols // 128):
        _step(q1, a1, a2, b1, b2, co, prob, right, dest, pages, zeros, table_base, head, first, length, rows, cols, idx,
              pv, paged, 128)
    if cols % 128:
        _step(q1, a1, a2, b1, b2, co, prob, right, dest, pages, zeros, table_base, head, first, length, rows, cols,
              cols // 128, pv, paged, 64)
    if pv:
        _fix(dest, co, rows, 128, 0, 128)
    else:
        # All columns read A2[0], including the last odd B slot. Protect
        # that shared query until the last MMAD, independently of Fixpipe.
        asc.set_flag(asc.HardEvent.M_MTE1, 5)
        asc.wait_flag(asc.HardEvent.M_MTE1, 5)
