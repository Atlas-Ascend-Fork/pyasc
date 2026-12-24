# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3 vocabulary projection with two K128 MMADs per L1 transfer.

The checkpoint has 1187 panels of 128 columns. Pair adjacent panels and
reuse A when M <= 128. For larger M, share B across two M tiles instead.
Keep K order, BF16 Fixpipe rounding and the original greedy reducer.
"""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .raw_prefill_mm import _cube_tile

VOCAB = 151936
PANELS = VOCAB // 128


@asc.jit
def _load_rows(dst, src, tm: asc.ConstExpr[int], count: asc.ConstExpr[int]):
    # 8 K16 fractals (K=128, 2048 bf16) per 16-row stripe; src_stride=tm/16 skips one C0 slice of L1 NZ.
    for stripe in asc.static_range(count // 16):
        asc.load_data(dst[stripe * 2048:], src[stripe * 256:], asc.LoadData2DParams(0, 8, tm // 16, 0, 0, False, 0))


@asc.jit
def _store(dst, src, live, aligned: asc.ConstExpr[int]):
    asc.fixpipe(
        dst, src,
        asc.FixpipeParamsV220(n_size=128, m_size=live, src_stride=aligned, dst_stride=VOCAB,
                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())


@asc.jit
def _head(a, weight, output, m, tm: asc.ConstExpr[int]):
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(output)
    # A1 and B1 each reserve two 64 KiB slots. A2/B2 have two 32 KiB
    # slots each. The two independent FP32 accumulators occupy 128 KiB.
    # A1: [0, 131072) B (65536 bf16); B1: [131072, 262144) B (65536 bf16); A2/B2: 32768 bf16; CO1: 32768 fp32.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 65536)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 131072, 65536)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    if tm <= 128:
        first, second, span = tm, tm, 2
    else:
        first, second, span = 128, tm - 128, 1
    # TPipe reserves M_MTE1 IDs 0..2; the two L0 MMAD slots use IDs 3 and 4.
    for bank in asc.static_range(2):
        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + bank)
    asc.set_flag(asc.HardEvent.FIX_M, 0)
    for job in asc.range(asc.get_block_idx(), (PANELS + span - 1) // span, asc.get_block_num()):
        panel = job * span
        col = panel * 128
        asc.wait_flag(asc.HardEvent.FIX_M, 0)
        # 32 K128 steps cover K=4096; L1 bank = 32768 bf16 (64 KiB), L0 half = 16384 bf16 (32 KiB).
        for step in asc.range(32):
            slot = step % 2
            l1 = slot * 32768
            shared = slot * 16384
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
            # Nd2NzParams: nd_num=1, m x 128, src_d_value=4096, dst_nz_c0_stride=tm, dst_nz_n_stride=1.
            asc.data_copy(a1[l1:], x[step * 128:], asc.Nd2NzParams(1, m, 128, 0, 4096, tm, 1, 0))
            base = (panel * 32 + step) * 16384
            asc.data_copy(b1[l1:], w[base:], count=16384)
            if tm <= 128:
                if panel + 1 < PANELS:
                    # 524288 = 128 * 4096 bf16 (one full panel-128 weight slice across K).
                    asc.data_copy(b1[l1 + 16384:], w[base + 524288:], count=16384)
            asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
            # The unshared operand reuses each half on the next step.
            # The shared operand alternates banks. Retiring the previous
            # first MMAD also retires both MMADs from two steps ago.
            asc.wait_flag(asc.HardEvent.M_MTE1, 3)
            # 64 = 128*128 / 256 contiguous 16x16 fractals for each 128x128 B1 -> B2 load.
            if tm <= 128:
                _load_rows(a2[shared:], a1[l1:], tm, first)
                asc.load_data(b2, b1[l1:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
            else:
                _load_rows(a2, a1[l1:], tm, first)
                asc.load_data(b2[shared:], b1[l1:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
            asc.set_flag(asc.HardEvent.MTE1_M, 0)
            asc.wait_flag(asc.HardEvent.MTE1_M, 0)
            params = asc.MmadParams(m=first, n=128, k=128, unit_flag=0, cmatrix_source=False,
                                    cmatrix_init_val=(step == 0))
            if tm <= 128:
                asc.mmad(co, a2[shared:], b2, params)
            else:
                asc.mmad(co, a2, b2[shared:], params)
            asc.set_flag(asc.HardEvent.M_MTE1, 3)
            asc.wait_flag(asc.HardEvent.M_MTE1, 4)
            if tm <= 128:
                # The odd final panel consumes the same credits, with a
                # duplicate on-chip operand and no out-of-range GM access.
                offset = l1 + 16384
                if panel + 1 == PANELS:
                    offset = l1
                asc.load_data(b2[16384:], b1[offset:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
            else:
                # Offset 2048 = 128 * 16 bf16 skips the upper 128 rows in the first K16 stripe.
                _load_rows(a2[16384:], a1[l1 + 2048:], tm, second)
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.set_flag(asc.HardEvent.MTE1_M, 1)
            asc.wait_flag(asc.HardEvent.MTE1_M, 1)
            params2 = asc.MmadParams(m=second, n=128, k=128, unit_flag=0, cmatrix_source=False,
                                     cmatrix_init_val=(step == 0))
            if tm <= 128:
                asc.mmad(co[16384:], a2[shared:], b2[16384:], params2)
            else:
                asc.mmad(co[16384:], a2[16384:], b2[shared:], params2)
            asc.set_flag(asc.HardEvent.M_MTE1, 4)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        if tm <= 128:
            _store(y[col:], co, m, first)
            if panel + 1 < PANELS:
                _store(y[col + 128:], co[16384:], m, second)
        else:
            _store(y[col:], co, 128, first)
            _store(y[VOCAB * 128 + col:], co[16384:], m - 128, second)
        asc.set_flag(asc.HardEvent.FIX_M, 0)
    for bank in asc.static_range(2):
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3 + bank)
    asc.wait_flag(asc.HardEvent.FIX_M, 0)


@asc.jit
def _reuse_head(a, weight, output, m, tm: asc.ConstExpr[int]):
    # Each L1 pair covers at most 256 rows. Leave 129..256 rows for
    # the final pair when a larger bucket has a nonempty prefix.
    if tm <= 128:
        _head(a, weight, output, m, tm)
    else:
        if m <= 128:
            _head(a, weight, output, m, 128)
        else:
            if tm > 256:
                start = ((m - 129) // 128) * 128
                for row in asc.range(0, start, 128):
                    _head(a + row * 4096, weight, output + row * VOCAB, 128, 128)
                _head(a + start * 4096, weight, output + start * VOCAB, m - start, 256)
            else:
                _head(a, weight, output, m, tm)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def head_kernel(a: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress, m: int,
                tm: asc.ConstExpr[int]):
    _reuse_head(a, weight, output, m, tm)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False, auto_sync=False)
def active_head_kernel(a: asc.GlobalAddress, weight: asc.GlobalAddress, output: asc.GlobalAddress,
                       meta: asc.GlobalAddress, tm: asc.ConstExpr[int]):
    # The prefix changes at replay. Read it on device without a host sync.
    header = asc.GlobalTensor()
    header.set_global_buffer(meta)
    # meta[1] holds the live token count; actual < 64 falls back to single-tile _cube_tile (64x128x128).
    actual = header.get_value(1).cast(asc.int32)
    if actual >= 64:
        _reuse_head(a, weight, output, actual, tm)
    elif actual > 0:
        for panel in asc.range(asc.get_block_idx(), PANELS, asc.get_block_num()):
            _cube_tile(a, weight, output, panel * 0, panel, actual, VOCAB, 4096, 64, 128, 128, 128, False, False, False,
                       False)


def lm_head_opt(x, weight, *, meta=None):
    """Use the live prefix for P2, or all gathered rows for the ordinary head."""
    m, k = x.shape
    if (m < 64 or k != 4096 or weight.shape != (VOCAB, k) or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or weight.device != x.device or x.device.type != "npu" or not weight.is_contiguous()):
        raise ValueError("Expected at least 64 BF16 rows and the contiguous panel-128 Qwen3 head")
    x = x.contiguous()
    y = x.new_empty((m, VOCAB))
    # Above 256 _reuse_head always loops over 128-row tiles and uses
    # a 256-row tail. Share that specialization across all larger batches.
    # 272 = 256 + 16 is the smallest 16-aligned value above 256.
    tm = min(272, (m + 15) // 16 * 16)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Launch across the 20 AIC cores on Ascend 910B4.
    if meta is None:
        head_kernel[20, stream](x, weight, y, m, tm)
    else:
        active_head_kernel[20, stream](x, weight, y, meta, tm)
    return y
