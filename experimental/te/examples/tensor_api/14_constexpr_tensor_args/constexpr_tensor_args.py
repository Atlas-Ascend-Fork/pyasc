#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "python"))

import asc
import asc.experimental.te
import asc.runtime.config as config
import asc.lib.runtime as rt
from asc.experimental import te

logging.basicConfig(level=logging.INFO)

TILE = 16


def _demo_host_constexpr_from_dlpack_and_nested():
    """CuTe-shaped host surface: from_dlpack, Constexpr alias, nested hierarchy."""
    assert te.Constexpr is asc.ConstExpr
    wrapped = te.from_dlpack(np.zeros((8, 16), dtype=np.float16))
    assert isinstance(wrapped, te.GlobalTensor)
    assert wrapped._host_buffer is not None
    assert te.pretty_str(wrapped.layout.shape) == "((1,8),(1,16))"
    marked = te.mark_layout_dynamic(wrapped)
    assert not te.is_static(marked)
    assert marked._host_buffer is wrapped._host_buffer
    nested = te.make_layout(((4, 2), 16), stride=((32, 16), 1))
    assert te.pretty_str(nested.shape) == "((4,2),16)"
    assert te.const_expr(True) is True


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def constexpr_implicit_gemm(a: te.GlobalTensor, b: te.GlobalTensor, c: te.GlobalTensor, tile: te.Constexpr):
    """16x16x16 GEMM whose GM operands arrive as implicit tensors.

    ``a`` / ``b`` / ``c`` are already Te tensors (CuTe ``from_dlpack``). ``tile``
    is a compile-time ``Constexpr``: changing it specializes a new kernel.
    """
    if not te.const_expr(tile == TILE):
        raise TypeError("tutorial constexpr_implicit_gemm expects tile == 16")
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
                          te.make_nz_layout(tile, tile, dtype="half"))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=tile * tile * 2),
                          te.make_nz_layout(tile, tile, dtype="half"))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0),
                          te.make_nz_layout(tile, tile, dtype="half"))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0),
                          te.make_zn_layout(tile, tile, dtype="half"))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                          te.make_l0c_layout(tile, tile, dtype="f32"))
    te.copy(te.CopyGM2L1(), l1_a, a)
    te.copy(te.CopyGM2L1(), l1_b, b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.make_mmad(te.MmadOperation()), l0_c, l0_a, l0_b, params=te.MmadParams(tile, tile, tile, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(c, l0_c)


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def nested_dynamic_view(a: asc.GlobalAddress, rows: int):
    """Hierarchical runtime shape ``((rows, 2), 16)`` plus a routed ND_EXT copy."""
    nested = te.make_layout(((rows, 2), 16))
    grouped = te.make_tensor(te.make_mem_ptr(a), nested)
    count = te.size(grouped)
    gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(rows, 16))
    local = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, "half", count),
        te.make_nz_layout(16, 16, dtype="half"),
    )
    te.copy(te.CopyGM2L1(), local, gm)


def constexpr_implicit_gemm_launch(a, b, c, tile=TILE):
    constexpr_implicit_gemm[1, rt.current_stream()](a, b, c, tile)
    return c


def _run_model_backend():
    rng = np.random.default_rng(0)
    m = n = k = TILE
    a = rng.integers(-10, 10, size=(m, k)).astype(np.float16)
    b = rng.integers(-10, 10, size=(k, n)).astype(np.float16)
    c = np.zeros((m, n), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    constexpr_implicit_gemm_launch(a, b, c, TILE)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


def _run_npu_backend():
    import torch  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    try:
        import torch_npu  # noqa: F401  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    except ModuleNotFoundError:
        pass

    torch.manual_seed(0)
    m = n = k = TILE
    a = torch.randint(-10, 10, (m, k), device="npu").to(torch.float16)
    b = torch.randint(-10, 10, (k, n), device="npu").to(torch.float16)
    c = torch.zeros((m, n), dtype=torch.float16, device="npu")
    golden = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)
    constexpr_implicit_gemm_launch(a, b, c, TILE)
    assert torch.allclose(c, golden, rtol=1e-3, atol=1e-3)


def constexpr_tensor_args_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_constexpr_from_dlpack_and_nested()
    config.set_platform(backend, platform)
    if backend == config.Backend.Model:
        _run_model_backend()
    else:
        _run_npu_backend()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", type=str, default="Model", help="backend to run")
    parser.add_argument("-v", type=str, default=None, help="platform to run")
    args = parser.parse_args()
    backend = args.r
    platform = args.v
    if backend not in config.Backend.__members__:
        raise ValueError("Unsupported Backend! Supported: ['Model', 'NPU']")
    backend = config.Backend(backend)
    if platform is not None:
        platform_values = [platform.value for platform in config.Platform]
        if platform not in platform_values:
            raise ValueError(f"Unsupported Platform! Supported: {platform_values}")
        platform = config.Platform(platform)
    logging.info("[INFO] start process sample constexpr_tensor_args.")
    constexpr_tensor_args_custom(backend, platform)
    logging.info("[INFO] Sample constexpr_tensor_args run success.")
