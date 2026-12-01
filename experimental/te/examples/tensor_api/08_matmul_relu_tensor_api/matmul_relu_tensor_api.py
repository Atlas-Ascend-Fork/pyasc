#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API matmul with a fused ReLU epilogue — end-to-end operator sample.

Mirrors the canonical CuTe DSL dense-GEMM-with-epilogue sample (CUTLASS
``examples/python/CuTeDSL``): a tiled GEMM mainloop followed by an activation fused
into the output data movement, so the epilogue never round-trips through GM.

    C = relu(A @ B)        A (M, K) f16, B (K, N) f16, C (M, N) f16

Beyond ``06_matmul_tensor_api`` this sample exercises four additional
``asc.experimental.te`` surfaces, all lowered through the default structured
TeTrace in-process path:

* ``te.data_copy_gm2l1(dst, src)`` — the ``asc::te`` ``copy_gm_to_l1`` convenience
  API (GM -> L1 with format conversion, here ND_EXT -> NZ).
* ``te.load_data(dst, src)`` — the ``asc::te`` load-data convenience API
  (L1 -> L0A/L0B; the L12L0A/L12L0B atom and transpose flag are inferred from the
  NZ/ZN fractal patterns).
* ``te.fixpipe(dst, src, trait=...)`` — the ``asc::te`` fixpipe convenience API
  (L0C -> GM, ``copy_l0c_to_gm``) with ``FixpipeTrait(enable_relu=True)``: the ReLU
  is applied by the fixpipe unit while draining the L0C accumulator, fusing the epilogue.
* Slice sugar ``t[m0:m1, k0:k1]`` — CuTe-style subscripting in place of explicit
  ``slice_(t, make_coord(...), make_shape(...))`` calls.

Run on the Model backend (dav_3510 simulator models the Ascend950PR SoC). See README.md.
"""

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

logging.basicConfig(level=logging.INFO)

# 16x16x16 stays inside dav-3510 CPU-simulation budget (large tiles time out).
M = 16
K = 16
N = 16
SINGLE_CORE_M = 16
BASE_M = 16
BASE_K = 16
BASE_N = 16
NUM_BLOCKS = (M // SINGLE_CORE_M) * (N // BASE_N)
K_LOOP = K // BASE_K


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def matmul_relu_tensor_api_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    te = asc.experimental.te

    block_idx = asc.experimental.te.get_block_idx()
    m_iter_idx = block_idx % (M // SINGLE_CORE_M)
    n_iter_idx = block_idx // (M // SINGLE_CORE_M)

    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(M, K))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(K, N))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(M, N))

    # CuTe-style slice sugar: t[row0:row1, col0:col1] == slice_(t, coord, shape).
    global_a = gm_a[m_iter_idx * SINGLE_CORE_M:m_iter_idx * SINGLE_CORE_M + BASE_M, 0:K]
    global_b = gm_b[0:K, n_iter_idx * BASE_N:n_iter_idx * BASE_N + BASE_N]
    global_c = gm_c[m_iter_idx * SINGLE_CORE_M:m_iter_idx * SINGLE_CORE_M + BASE_M,
                    n_iter_idx * BASE_N:n_iter_idx * BASE_N + BASE_N]

    l1_a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
        te.make_nz_layout(BASE_M, K, dtype="half"),
    )
    l1_b = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=BASE_M * K * 2),
        te.make_nz_layout(K, BASE_N, dtype="half"),
    )
    l0_a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0),
        te.make_nz_layout(BASE_M, BASE_K, dtype="half"),
    )
    l0_b = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0),
        te.make_zn_layout(BASE_K, BASE_N, dtype="half"),
    )
    l0_c = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
        te.make_l0c_layout(BASE_M, BASE_N, dtype="f32"),
    )

    mma = te.make_mmad(te.MmadOperation())

    # Stage the per-core A/B panels GM -> L1 (MTE2) via the DataCopyGM2L1 shortcut.
    te.data_copy_gm2l1(l1_a, global_a)
    te.data_copy_gm2l1(l1_b, global_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    for k_iter in range(K_LOOP):
        asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)
        l1_a_tile = l1_a[0:BASE_M, k_iter * BASE_K:(k_iter + 1) * BASE_K]
        l1_b_tile = l1_b[k_iter * BASE_K:(k_iter + 1) * BASE_K, 0:BASE_N]
        # L1 -> L0A / L0B (MTE1) via LoadData; NZ->L0A / ZN->L0B atoms are inferred.
        te.load_data(l0_a, l1_a_tile)
        te.load_data(l0_b, l1_b_tile)

        asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
        te.mmad(mma, l0_c, l0_a, l0_b, params=te.MmadParams(BASE_M, BASE_N, BASE_K, 0, k_iter == 0))
        asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    # L0C -> GM (FIX) via Fixpipe with the ReLU epilogue fused into the drain:
    # the fixpipe unit applies max(x, 0) while writing the accumulator back.
    te.fixpipe(global_c, l0_c, trait=te.FixpipeTrait(enable_relu=True))
    asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)


def matmul_relu_tensor_api_launch(a, b, c):
    matmul_relu_tensor_api_kernel[NUM_BLOCKS, rt.current_stream()](a, b, c)
    return c


def _golden(a, b):
    return np.maximum(np.matmul(a.astype(np.float32), b.astype(np.float32)), 0.0).astype(np.float16)


def _run_model_backend():
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = _golden(a, b)
    matmul_relu_tensor_api_launch(a, b, c)
    np.testing.assert_allclose(c, golden, rtol=1e-3, atol=1e-3)


def _run_npu_backend():
    import torch  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    try:
        import torch_npu  # noqa: F401  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    except ModuleNotFoundError:
        pass

    torch.manual_seed(0)
    a = torch.randint(-10, 10, (M, K), device="npu").to(torch.float16)
    b = torch.randint(-10, 10, (K, N), device="npu").to(torch.float16)
    c = torch.zeros((M, N), dtype=torch.float16, device="npu")
    golden = torch.relu(torch.matmul(a.to(torch.float32), b.to(torch.float32))).to(torch.float16)
    matmul_relu_tensor_api_launch(a, b, c)
    assert torch.allclose(c, golden, rtol=1e-3, atol=1e-3)


def matmul_relu_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample matmul_relu_tensor_api.")
    matmul_relu_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample matmul_relu_tensor_api run success.")
