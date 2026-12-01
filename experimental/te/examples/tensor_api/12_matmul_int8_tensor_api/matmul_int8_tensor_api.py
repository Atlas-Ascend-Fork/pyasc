#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API INT8 matmul — end-to-end operator sample.

Mirrors the quantized-inference GEMM family in the CuTe DSL examples (integer tensor
core GEMM, cf. ``tensorop_gemm.py``'s dtype variants): INT8 inputs with a widening
INT32 accumulator, the standard quantized-linear building block. The dav-3510
``Mmad`` route table includes the ``(i32, i8, i8, i32)`` combination:

    C = A @ B        A (M, K) i8, B (K, N) i8, C (M, N) i32 (exact integer result)

Beyond ``06_matmul_tensor_api`` this sample exercises the INT8 data-type path of
``asc.experimental.te``, lowered through the default structured TeTrace in-process
path:

* ``dtype="int8"`` fractal layouts — the NZ/ZN fractal atom carries the i8 C0
  (32 elements per 32-byte fractal column), folded by ``make_nz_layout`` /
  ``make_zn_layout``; byte offsets are 1-byte-scaled accordingly.
* The i32 L0C accumulator (``make_l0c_layout(..., dtype="i32")``) and the
  ``CopyL0C2GM`` ``i32 <- i32`` fixpipe drain (no narrowing conversion).
* Exact integer numerics: the NumPy golden is compared with
  ``assert_array_equal`` — any dropped accumulation step or misaligned fractal
  shows up as an exact mismatch.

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

# i8 fractal C0 = 32, so K/N stay multiples of 32. 16x32x32 is the smallest
# cube tile the dav-3510 CPU simulator can finish.
M = 16
K = 32
N = 32
SINGLE_CORE_M = 16
BASE_M = 16
BASE_K = 32
BASE_N = 32
NUM_BLOCKS = (M // SINGLE_CORE_M) * (N // BASE_N)
K_LOOP = K // BASE_K


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def matmul_int8_tensor_api_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    te = asc.experimental.te

    block_idx = asc.experimental.te.get_block_idx()
    m_iter_idx = block_idx % (M // SINGLE_CORE_M)
    n_iter_idx = block_idx // (M // SINGLE_CORE_M)

    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(M, K))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(K, N))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(M, N))

    global_a = gm_a[m_iter_idx * SINGLE_CORE_M:m_iter_idx * SINGLE_CORE_M + BASE_M, 0:K]
    global_b = gm_b[0:K, n_iter_idx * BASE_N:n_iter_idx * BASE_N + BASE_N]
    global_c = gm_c[m_iter_idx * SINGLE_CORE_M:m_iter_idx * SINGLE_CORE_M + BASE_M,
                    n_iter_idx * BASE_N:n_iter_idx * BASE_N + BASE_N]

    # i8 payloads: 1-byte elements drive every byte offset and the fractal C0 (= 32).
    l1_a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="int8", offset=0),
        te.make_nz_layout(BASE_M, K, dtype="int8"),
    )
    l1_b = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="int8", offset=BASE_M * K),
        te.make_nz_layout(K, BASE_N, dtype="int8"),
    )
    l0_a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="int8", offset=0),
        te.make_nz_layout(BASE_M, BASE_K, dtype="int8"),
    )
    l0_b = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="int8", offset=0),
        te.make_zn_layout(BASE_K, BASE_N, dtype="int8"),
    )
    l0_c = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="int32", offset=0),
        te.make_l0c_layout(BASE_M, BASE_N, dtype="i32"),
    )

    copy_gm2l1 = te.make_copy(te.CopyGM2L1())
    copy_l12l0a = te.make_copy(te.CopyL12L0A())
    copy_l12l0b = te.make_copy(te.CopyL12L0B())
    copy_l0c2gm = te.make_copy(te.CopyL0C2GM())
    mma = te.make_mmad(te.MmadOperation())

    te.copy(copy_gm2l1, l1_a, global_a)
    te.copy(copy_gm2l1, l1_b, global_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    for k_iter in range(K_LOOP):
        asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)
        l1_a_tile = l1_a[0:BASE_M, k_iter * BASE_K:(k_iter + 1) * BASE_K]
        l1_b_tile = l1_b[k_iter * BASE_K:(k_iter + 1) * BASE_K, 0:BASE_N]
        te.copy(copy_l12l0a, l0_a, l1_a_tile)
        te.copy(copy_l12l0b, l0_b, l1_b_tile)

        asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
        te.mmad(mma, l0_c, l0_a, l0_b, params=te.MmadParams(BASE_M, BASE_N, BASE_K, 0, k_iter == 0))
        asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.copy(copy_l0c2gm, global_c, l0_c)
    asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)


def matmul_int8_tensor_api_launch(a, b, c):
    matmul_int8_tensor_api_kernel[NUM_BLOCKS, rt.current_stream()](a, b, c)
    return c


def _golden(a, b):
    # Widening integer matmul; exact (no rounding anywhere in the pipeline).
    return np.matmul(a.astype(np.int32), b.astype(np.int32))


def _run_model_backend():
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.int8)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.int8)
    c = np.zeros((M, N), dtype=np.int32)
    golden = _golden(a, b)
    matmul_int8_tensor_api_launch(a, b, c)
    np.testing.assert_array_equal(c, golden)


def _run_npu_backend():
    import torch  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    try:
        import torch_npu  # noqa: F401  # pyrefly: ignore[missing-import]  # optional NPU-only dependency
    except ModuleNotFoundError:
        pass

    torch.manual_seed(0)
    a = torch.randint(-10, 10, (M, K), device="npu").to(torch.int8)
    b = torch.randint(-10, 10, (K, N), device="npu").to(torch.int8)
    c = torch.zeros((M, N), dtype=torch.int32, device="npu")
    golden = torch.matmul(a.to(torch.int32), b.to(torch.int32))
    matmul_int8_tensor_api_launch(a, b, c)
    assert torch.equal(c, golden)


def matmul_int8_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample matmul_int8_tensor_api.")
    matmul_int8_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample matmul_int8_tensor_api run success.")
