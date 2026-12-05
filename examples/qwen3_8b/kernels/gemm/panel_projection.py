# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 projection with one checkpoint layout shared by small decode and large prefill."""
import ctypes
from functools import lru_cache
import asc
import asc.lib.host as host
import torch
from kernels.gemm.prefill_matmul import device_plan, pack_nz, prefill_matmul


def pack_weight(w, panel):
    n, k = w.shape
    if n % panel or panel % 16 or k % 16:
        raise ValueError("unaligned weight panel")
    return w.view(n // panel, panel, k // 16, 16).transpose(1, 2).contiguous().view(n, k)


def to_full_nz(w, panel):
    n, k = w.shape
    return w.view(n // panel, k // 16, panel, 16).transpose(0, 1).contiguous().view(n, k)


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
def plan(m, k, sm, panel, a_nz, out_nz, fixed):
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
    if fixed:
        t.set_fix_split(min(sm, 128), min(panel, 128), 64)
    p = asc.adv.TCubeTiling()
    if t.get_tiling(p) < 0:
        raise ValueError("unsupported panel projection geometry")
    return p


def project(x, w, panel, sm, *, packed_input, packed_output, fixed=False):
    m, k = x.shape
    n = w.shape[0]
    if not m:
        return x.new_empty((0, n))
    if sm == 0:
        return prefill_matmul(x, to_full_nz(w, panel), nz=True, packed_input=packed_input, packed_output=packed_output)
    if packed_input and m % 16 or packed_output and m % 16:
        raise ValueError("packed projections require complete 16-row blocks")
    a_nz = packed_input or (m >= 128 and m % 16 == 0)
    if a_nz and not packed_input:
        x = pack_nz(x)
    out = x.new_empty((m, n))
    scratch = x.new_empty(16 << 20, dtype=torch.uint8)
    p = device_plan(plan(m, k, sm, panel, a_nz, packed_output, fixed), x.device)
    blocks = ((m + sm - 1) // sm) * (n // panel)
    if blocks > 65535:
        raise ValueError("projection exceeds grid limit")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    panel_kernel[blocks, stream](x.contiguous(), w, out, p, scratch, m, n, k, sm, panel, a_nz, packed_output)
    return out


# Each weight has a single physical layout for both decode and prefill.
PANEL_CONFIG = {24576: (512, 64, 256, False), 6144: (512, 128, 512, False)}


def serving_projection(x, w, *, packed_input=False, packed_output=False, one_row_partitions=False):
    from .raw_decode import direct

    rows = x.size(0)
    n = w.shape[0]
    panel, width, height, fixed = PANEL_CONFIG[n]
    if 0 < rows <= 32 and not (packed_input or packed_output):
        decode_rows = 1 if one_row_partitions else rows
        if n == 6144 and decode_rows <= 16:
            width = 64
        elif n == 24576 and decode_rows <= 4:
            width = 128
        elif n == 24576 and decode_rows > 16:
            width = 256
        return direct(x, w, n, width, 16384 // width, True, panel)
    # With only twelve QKV panels, short row tiles keep more Cube cores busy.
    if n == 6144 and rows <= 1024:
        height = 128
    elif n == 6144 and rows < 3072:
        height = 256
    elif n == 24576 and rows <= 256:
        height = 128
    elif n == 24576 and packed_input and packed_output and rows in (1024, 2048, 4096):
        height = 384
    if rows >= 128 and rows % 16:
        if packed_input or packed_output:
            raise ValueError("packed projections require complete 16-row blocks")
        x = torch.nn.functional.pad(x, (0, 0, 0, -rows % 16))
    out = project(x, w, panel, height, packed_input=packed_input, packed_output=packed_output, fixed=fixed)
    return out[:rows] if len(out) != rows else out
