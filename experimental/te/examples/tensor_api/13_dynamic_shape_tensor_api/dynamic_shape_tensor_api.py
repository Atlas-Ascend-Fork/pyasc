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

MAX_TILE = 32


def _demo_host_static_and_dynamic_layouts():
    """CuTe-shaped host descriptors: Python int is static; te.dyn / mark_* are ?."""
    static = te.make_layout((8, 4, 16, 2), stride=(2, 16, 64, 1))
    assert te.is_static(static)
    assert te.pretty_str(static) == "(8,4,16,2):(2,16,64,1)"

    dyn_all = te.mark_layout_dynamic(static)
    assert not te.is_static(dyn_all)
    assert te.pretty_str(dyn_all) == "(?,?,?,?):(?,?,?,1)"

    compact = te.mark_compact_shape_dynamic(static, mode=0, divisibility=2)
    assert te.pretty_str(compact) == "(?{div=2},4,16,2):(2,?{div=4},?{div=16},1)"

    nd = te.make_nd_ext_layout(te.dyn, 16)
    assert te.pretty_str(nd.shape) == "((1,?),(1,16))"
    assert te.size(nd) == te.dyn
    assert te.assume(128, 16) == te.DynamicInt(16)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")
def dynamic_extent_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress, m: int, n: int, k: int):
    """Single-tile GEMM with runtime GM/on-chip layouts and native MMAD sizes.

    The launcher bounds all dimensions by MAX_TILE. Local addresses reserve
    space for that upper bound; concrete dimensions do not specialize the JIT.
    """
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(m, k))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(k, n))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(m, n))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
                          te.make_nz_layout(m, k, dtype="half"))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=MAX_TILE * MAX_TILE * 2),
                          te.make_nz_layout(k, n, dtype="half"))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0),
                          te.make_nz_layout(m, k, dtype="half"))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0),
                          te.make_zn_layout(k, n, dtype="half"))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                          te.make_l0c_layout(m, n, dtype="f32"))
    with te.lock_guard(te.mutex(te.Pipe.MTE2, 0)):
        te.copy(te.CopyGM2L1(), l1_a, gm_a)
        te.copy(te.CopyGM2L1(), l1_b, gm_b)
    with te.lock_guard(te.mutex(te.Pipe.MTE1, 0)):
        te.load_data(l0_a, l1_a)
        te.copy(te.CopyL12L0B(), l0_b, l1_b)
    with te.lock_guard(te.mutex(te.Pipe.M, 0)):
        te.mmad(te.make_mmad(te.MmadOperation()), l0_c, l0_a, l0_b, params=te.MmadParams(m, n, k, 0, True))
    with te.lock_guard(te.mutex(te.Pipe.FIX, 0)):
        te.fixpipe(gm_c, l0_c)


def dynamic_extent_gemm_launch(a, b, c, m, n, k):
    if any(not isinstance(d, int) or isinstance(d, bool) or not 1 <= d <= MAX_TILE for d in (m, n, k)):
        raise ValueError(f"m, n, k must be integers in [1, {MAX_TILE}]")
    if tuple(a.shape) != (m, k) or tuple(b.shape) != (k, n) or tuple(c.shape) != (m, n):
        raise ValueError("array shapes must match m, n, k")
    dynamic_extent_gemm[1, rt.current_stream()](a, b, c, m, n, k)
    return c


def _run_model_backend():
    rng = np.random.default_rng(0)
    for m, n, k in ((16, 16, 16), (16, 32, 16), (32, 16, 32), (17, 19, 23)):
        a = rng.integers(-10, 10, size=(m, k)).astype(np.float16)
        b = rng.integers(-10, 10, size=(k, n)).astype(np.float16)
        c = np.zeros((m, n), dtype=np.float16)
        golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
        dynamic_extent_gemm_launch(a, b, c, m, n, k)
        np.testing.assert_allclose(c, golden, atol=0, rtol=0)
    assert len(dynamic_extent_gemm.kernel_cache) == 1, "runtime sizes must share one specialization"


def _run_npu_backend():
    import torch  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    try:
        import torch_npu  # noqa: F401  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    except ModuleNotFoundError:
        pass

    torch.manual_seed(0)
    m = n = k = MAX_TILE
    a = torch.randint(-10, 10, (m, k), device="npu").to(torch.float16)
    b = torch.randint(-10, 10, (k, n), device="npu").to(torch.float16)
    c = torch.zeros((m, n), dtype=torch.float16, device="npu")
    golden = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)
    dynamic_extent_gemm_launch(a, b, c, m, n, k)
    assert torch.allclose(c, golden, rtol=1e-3, atol=1e-3)


def dynamic_shape_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_static_and_dynamic_layouts()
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
    logging.info("[INFO] start process sample dynamic_shape_tensor_api.")
    dynamic_shape_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample dynamic_shape_tensor_api run success.")
