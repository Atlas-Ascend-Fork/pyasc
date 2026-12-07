# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 MLP with shared weight panels for prefill and decode."""
from functools import lru_cache

import asc
import asc.lib.host as host
import asc.lib.runtime as rt
import asc.runtime.config as config
import torch

from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument


def pack_weight(w, panel):
    n, k = w.shape
    if n % panel or panel % 16 or k % 16:
        raise ValueError("unaligned weight panel")
    return w.view(n // panel, panel, k // 16, 16).transpose(1, 2).contiguous().view(n, k)


def repack_nz_weight(w, panel):
    """Group a preloaded [K/16,N,16] weight into independently readable column panels."""
    n, k = w.shape
    if n % panel or panel % 16 or k % 16:
        raise ValueError('Unaligned NZ weight panel')
    return w.view(k // 16, n // panel, panel, 16).transpose(0, 1).contiguous().view(n, k)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY)
def _pack_activation_kernel(x: asc.GlobalAddress, out: asc.GlobalAddress, m: int, k: int):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x)
    dst.set_global_buffer(out)
    # Each block owns 64 consecutive rows from eight adjacent 16-channel fragments.
    block = asc.get_block_idx()
    group = block // (m // 64) * 8
    row = block % (m // 64) * 64
    tile = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 64 * 8 * 16)
    asc.data_copy(tile, src[row * k + group * 16:], asc.DataCopyParams(64, 8, k // 16 - 8, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
    for i in asc.static_range(8):
        asc.data_copy(dst[((group + i) * m + row) * 16:], tile[i * 16:], asc.DataCopyParams(64, 1, 7, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def direct_kernel(a: asc.GlobalAddress, weights: asc.GlobalAddress, y: asc.GlobalAddress, m: int, n: int, k: int,
                  tile_m: asc.ConstExpr[int], width: asc.ConstExpr[int], step: asc.ConstExpr[int],
                  panel: asc.ConstExpr[int], pieces: asc.ConstExpr[int] = 1):
    tile = asc.get_block_idx()
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a)
    w.set_global_buffer(weights)
    dst.set_global_buffer(y + tile * width)
    # Keep several consecutive K tiles in L1. Each L0 slot holds one MMAD input.
    slab = pieces * step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tile_m * slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tile_m * slab, 2 * width * slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * tile_m * step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * width * step)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * width)
    groups = k // slab
    for group in asc.range(groups):
        l1 = group % 2
        if group >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, l1)
        ao, bo = l1 * tile_m * slab, l1 * width * slab
        asc.data_copy(a1[ao:], src[group * slab:], asc.Nd2NzParams(1, m, slab, 0, k, tile_m, 1, 0))
        if panel == width:
            asc.data_copy(b1[bo:], w[(tile * k + group * slab) * width:], count=width * slab)
        elif panel:
            col = tile * width
            offset = col // panel * panel * k + group * slab * panel + col % panel * 16
            asc.data_copy(b1[bo:], w[offset:], asc.DataCopyParams(slab // 16, width, panel - width, 0))
        else:
            asc.data_copy(b1[bo:], w[group * slab * n + tile * width * 16:],
                          asc.DataCopyParams(slab // 16, width, n - width, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, l1)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, l1)
        for piece in asc.static_range(pieces):
            chunk = group * pieces + piece
            l0 = chunk % 2
            if chunk >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, l0)
            for row in asc.static_range(tile_m // 16):
                asc.load_data(a2[l0 * tile_m * step + row * step * 16:], a1[ao + piece * tile_m * step + row * 256:],
                              asc.LoadData2DParams(0, step // 16, tile_m // 16, 0, 0, False, 0))
            asc.load_data(b2[l0 * width * step:], b1[bo + piece * width * step:],
                          asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
            if piece == pieces - 1:
                if group + 2 < groups:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, l1)
            asc.set_flag(asc.HardEvent.MTE1_M, l0)
            asc.wait_flag(asc.HardEvent.MTE1_M, l0)
            asc.mmad(
                co, a2[l0 * tile_m * step:], b2[l0 * width * step:],
                asc.MmadParams(m=tile_m, n=width, k=step, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=(chunk == 0)))
            if chunk + 2 < groups * pieces:
                asc.set_flag(asc.HardEvent.M_MTE1, l0)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.fixpipe(
        dst, co,
        asc.FixpipeParamsV220(n_size=width, m_size=m, src_stride=tile_m, dst_stride=n,
                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True)
def panel_kernel(a: asc.GlobalAddress, w: asc.GlobalAddress, out: asc.GlobalAddress, tiling: asc.adv.TCubeTiling,
                 workspace: asc.GlobalAddress, m: int, n: int, k: int, sm: asc.ConstExpr[int],
                 panel: asc.ConstExpr[int], a_nz: asc.ConstExpr[bool], out_nz: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    mt = (m + sm - 1) // sm
    row, group = block % mt * sm, block // mt
    live = m - row
    if live > sm:
        live = sm + block * 0
    x, b, y = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    if a_nz:
        x.set_global_buffer(a + row * 16)
    else:
        x.set_global_buffer(a + row * k)
    b.set_global_buffer(w + group * panel * k)
    if out_nz:
        y.set_global_buffer(out + group * panel * m + row * 16)
    else:
        y.set_global_buffer(out + row * n + group * panel)
    pipe = asc.TPipe()
    mm = asc.adv.Matmul(
        a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if a_nz else asc.CubeFormat.ND, x.dtype,
                             False), b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ, b.dtype, True),
        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.NZ if out_nz else asc.CubeFormat.ND, y.dtype))
    asc.adv.register_matmul(pipe, workspace, mm, tiling)
    mm.set_org_shape(m, panel, k, k, n)
    mm.set_tail(live, panel, k)
    mm.set_tensor_a(x, False)
    mm.set_tensor_b(b, True)
    mm.iterate_all(y)
    mm.end()


@lru_cache(maxsize=128)
def plan(m, k, sm, panel, a_nz, out_nz, soc, device):
    t = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    t.set_a_type(host.TPosition.GM, host.CubeFormat.NZ if a_nz else host.CubeFormat.ND, host.DataType.DT_BF16, False)
    t.set_b_type(host.TPosition.GM, host.CubeFormat.NZ, host.DataType.DT_BF16, True)
    t.set_c_type(host.TPosition.GM, host.CubeFormat.NZ if out_nz else host.CubeFormat.ND, host.DataType.DT_BF16)
    t.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    t.set_org_shape(m, panel, k)
    t.set_shape(min(m, sm), panel, k)
    t.set_dim(1)
    t.set_double_buffer(True, True, False, False)
    t.enable_bias(False)
    t.set_buffer_space(-1, -1, -1)
    p = asc.adv.TCubeTiling()
    if t.get_tiling(p) < 0:
        raise ValueError("unsupported panel projection geometry")
    return p


def project_mlp(x, weight, panel, name, *, packed_input=False, packed_output=False):
    m, k = x.shape
    n = weight.shape[0]
    if (x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.shape[1] != k or weight.device != x.device
            or not weight.is_contiguous() or not x.is_contiguous() or n % panel or k % 16 or m < 1):
        raise ValueError('Invalid panel MLP operands')
    out = decode_empty(('linear_nz', name), (m, n), dtype=x.dtype, device=x.device)
    if m <= 32:
        width = 256 if name == 'gate_up' else 128
        pieces = 1
        if 2 <= m <= 32 and panel == 512:
            if name == 'gate_up' and (k, n) == (5120, 34816):
                width, pieces = (128 if m <= 16 else 256), 2
            elif name == 'down' and (k, n) == (17408, 5120):
                width, pieces = 256, 4
        step = 16384 // width
        if packed_input or packed_output or panel % width or k % (step * pieces):
            raise ValueError('Unsupported small-row MLP tile')
        launch(direct_kernel, n // width, x.device, x, weight, out, m, n, k, (m + 15) // 16 * 16, width, step, panel,
               pieces)
    else:
        if (packed_input or packed_output) and m % 16:
            raise ValueError('NZ activations require complete 16-row fragments')
        if name == 'gate_up' and not packed_input and k == 5120 and m >= 1024 and m % 64 == 0:
            activation = decode_empty(('panel_mlp', 'input_nz'), (m, k), dtype=x.dtype, device=x.device)
            launch(_pack_activation_kernel, (m // 64) * (k // 128), x.device, x, activation, m, k)
            x, packed_input = activation, True
        sm = 256
        t = plan(m, k, sm, panel, packed_input, packed_output, rt.get_soc_version(), rt.current_device())
        readonly_launch_argument(t)
        launch(panel_kernel, ((m + sm - 1) // sm) * (n // panel), x.device, x, weight, out, t, _workspace(x.device), m,
               n, k, sm, panel, packed_input, packed_output)
    return out
