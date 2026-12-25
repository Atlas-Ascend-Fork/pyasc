# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-pass, full-M Qwen3 Verify projections on 20 Cube cores.

Weights stay in [N/256,K/16,256,16]. Each (K,N) element has one DMA owner,
even across physical panel boundaries. This describes GM requests, not counters.
"""

import ctypes

import asc
import asc.runtime.config as config
import torch

from .verify_plan import CORES, schedule


@asc.jit
def _stage_b(b1, w, col, width, ki, k: asc.ConstExpr[int]):
    # Each of the 16 K-fractals contributes 'width' consecutive 32-byte blocks.
    # Stitch at most two disjoint panel slices directly into compact L1 NZ.
    # DataCopyParams(block_count=16, block_len, src_stride, dst_stride) for a 256-K stripe of panel-256.
    base = col // 256 * 256 * k + ki * 256
    lane = col % 256
    first = 256 - lane
    if width > first:
        asc.data_copy(b1, w[base + lane * 16:], asc.DataCopyParams(16, first, lane, width - first))
        second = width - first
        asc.data_copy(b1[first * 16:], w[base + 256 * k:], asc.DataCopyParams(16, second, 256 - second, first))
    else:
        asc.data_copy(b1, w[base + lane * 16:], asc.DataCopyParams(16, width, 256 - width, 0))


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, insert_sync=False)
def verify_kernel(a: asc.GlobalAddress, weight: asc.GlobalAddress, out: asc.GlobalAddress, m: asc.ConstExpr[int],
                  n: asc.ConstExpr[int], k: asc.ConstExpr[int], step: asc.ConstExpr[int], max_n: asc.ConstExpr[int],
                  passes: asc.ConstExpr[int], panel_input: asc.ConstExpr[bool], nz_output: asc.ConstExpr[bool]):
    x, w, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(a)
    w.set_global_buffer(weight)
    y.set_global_buffer(out)
    # L1 addresses are bytes, LocalTensor sizes and slices are elements.
    # A1: [0, 4*m*256) B (2*m*256 bf16); B1: [4*m*256, 4*(m+max_n)*256) B (2*max_n*256 bf16).
    # A2/B2: 32768 bf16 (64 KiB, two 16384-elem banks); CO1: [0, 4*m*max_n) B fp32.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * m * 256)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * m * 256, 2 * max_n * 256)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m * max_n)
    core = asc.get_block_idx()
    jobs = CORES * passes if passes else n // max_n
    for job in asc.range(core, jobs, CORES):
        if passes:
            begin = core * (n // 16) // CORES
            size = (core + 1) * (n // 16) // CORES - begin
            part = job // CORES
            left = part * size // passes
            col = (begin + left) * 16
            width = ((part + 1) * size // passes - left) * 16
        else:
            col = job * max_n
            width = job * 0 + max_n

        # Two independent ownership rings. MTE2 can refill L1 once all of
        # its L0 loads have issued. Only Cube can release an L0 operand pair.
        # TPipe reserves M_MTE1 IDs 0..2; L0 ping-pong slots use 3 and 4.
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 0)
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 1)
        asc.set_flag(asc.HardEvent.M_MTE1, 3)
        asc.set_flag(asc.HardEvent.M_MTE1, 4)
        for stripe in asc.range(k // 256):
            bank = stripe % 2
            aa = a1[bank * m * 256:]
            bb = b1[bank * max_n * 256:]
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            if panel_input:
                # One contiguous transfer of m * 256 bf16 = m * 16 blocks (32 B each).
                asc.data_copy(aa, x[stripe * m * 256:], asc.DataCopyParams(1, m * 16, 0, 0))
            else:
                # Nd2NzParams: nd_num=1, m x 256, src_d_value=k, dst_nz_c0_stride=m, dst_nz_n_stride=1.
                asc.data_copy(aa, x[stripe * 256:], asc.Nd2NzParams(1, m, 256, 0, k, m, 1, 0))
            _stage_b(bb, w, col, width, stripe * 256, k)
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for j in asc.static_range(256 // step):
                slot = j % 2
                offset = slot * 16384
                asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
                if panel_input:
                    # [K/64,M/16,4,16,16] is already in L0A order for K64.
                    asc.load_data(a2[offset:], aa[j * m * step:],
                                  asc.LoadData2DParams(0, m * step // 256, 1, 0, 0, False, 0))
                else:
                    for row in asc.static_range(m // 16):
                        # NZ L1 -> L0A: step/16 fractals (256 bf16 each) per 16-row band, src_stride=m/16.
                        asc.load_data(a2[offset + row * step * 16:], aa[j * step * m + row * 256:],
                                      asc.LoadData2DParams(0, step // 16, m // 16, 0, 0, False, 0))
                # Load step*width / 256 contiguous 16x16 fractals into L0B.
                asc.load_data(b2[offset:], bb[j * step * width:],
                              asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
                if j == 256 // step - 1:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                asc.mmad(
                    co, a2[offset:], b2[offset:],
                    asc.MmadParams(m=m, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                   cmatrix_init_val=(stripe * (256 // step) + j == 0)))
                asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 1)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3)
        asc.wait_flag(asc.HardEvent.M_MTE1, 4)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        if nz_output:
            asc.fixpipe(
                y[col * m:], co,
                asc.FixpipeParamsV220(n_size=width, m_size=m, src_stride=m, dst_stride=m,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
        else:
            asc.fixpipe(
                y[col:], co,
                asc.FixpipeParamsV220(n_size=width, m_size=m, src_stride=m, dst_stride=n,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def verify_hbm(x, weight, *, panel_input, packed_output=False, fixed_width=0):
    """Use only with panel-256 weights. fixed_width=64/128 provides benchmark controls."""
    m, k = x.shape
    n, wk = weight.shape
    step, width, passes = schedule(m, n, k, fixed_width)
    if (wk != k or (panel_input and step != 64) or x.device.type != "npu" or weight.device != x.device
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype or not x.is_contiguous()
            or not weight.is_contiguous()):
        raise ValueError("Expected aligned contiguous BF16 Verify inputs with matching layout and device")
    y = x.new_empty((m, n))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    verify_kernel[CORES, stream](x, weight, y, m, n, k, step, width, passes, panel_input, packed_output)
    return y
