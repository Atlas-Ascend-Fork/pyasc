#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Double-buffered Tensor API matmul with native pipeline resource handoffs.

Two L1 stages use mutex IDs 0 and 1. L0 operands use ID 2 and the accumulator
uses ID 3. Producers and consumers acquire the same resource ID on their own
pipelines, so a refill waits for its MTE1 reader without fencing unrelated cube
work. This removes the global barriers of the legacy flag compatibility path;
it does not itself establish hardware throughput.

The K loop is unrolled by two using a static tuple loop inside a traced range.
The final pair is peeled so no refill reads beyond the input matrices. Model
checks C = A @ B for f16 A (16, 64), B (64, 16), and C (16, 16).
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

# 16x64x16 with BASE 16 keeps K_LOOP=4 (pipeline choreography) but stays
# inside the dav-3510 CPU-simulation budget.
M = 16
K = 64
N = 16
SINGLE_CORE_M = 16
BASE_M = 16
BASE_K = 16
BASE_N = 16
NUM_BLOCKS = (M // SINGLE_CORE_M) * (N // BASE_N)
K_LOOP = K // BASE_K  # 4 K tiles, consumed through 2 L1 stages

# L1 byte offsets of the double-buffered stages (half = 2 B).
A_STAGE_BYTES = BASE_M * BASE_K * 2
B_STAGE_BYTES = BASE_K * BASE_N * 2
L1_A_STAGE0 = 0
L1_A_STAGE1 = L1_A_STAGE0 + A_STAGE_BYTES
L1_B_STAGE0 = L1_A_STAGE1 + A_STAGE_BYTES
L1_B_STAGE1 = L1_B_STAGE0 + B_STAGE_BYTES


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def matmul_pipeline_tensor_api_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    te = asc.experimental.te

    block_idx = asc.experimental.te.get_block_idx()
    m_iter_idx = block_idx % (M // SINGLE_CORE_M)
    n_iter_idx = block_idx // (M // SINGLE_CORE_M)

    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(M, K))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(K, N))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(M, N))

    # Per-core GM panels: rows [m0, m0 + BASE_M) of A, cols [n0, n0 + BASE_N) of B.
    m0 = m_iter_idx * SINGLE_CORE_M
    n0 = n_iter_idx * BASE_N
    global_c = gm_c[m0:m0 + BASE_M, n0:n0 + BASE_N]

    # Double-buffered L1 stages (NZ fractal) and the L0 working set.
    l1_a_stage0 = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=L1_A_STAGE0),
        te.make_nz_layout(BASE_M, BASE_K, dtype="half"),
    )
    l1_a_stage1 = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=L1_A_STAGE1),
        te.make_nz_layout(BASE_M, BASE_K, dtype="half"),
    )
    l1_b_stage0 = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=L1_B_STAGE0),
        te.make_nz_layout(BASE_K, BASE_N, dtype="half"),
    )
    l1_b_stage1 = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=L1_B_STAGE1),
        te.make_nz_layout(BASE_K, BASE_N, dtype="half"),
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

    copy_gm2l1 = te.make_copy(te.CopyGM2L1())
    copy_l12l0a = te.make_copy(te.CopyL12L0A())
    copy_l12l0b = te.make_copy(te.CopyL12L0B())
    copy_l0c2gm = te.make_copy(te.CopyL0C2GM())
    mma = te.make_mmad(te.MmadOperation())

    # IDs name resources, not producer/consumer directions. Each L1 stage has
    # its own ID; L0 operands and the accumulator have separate IDs.
    stage_write = (te.mutex(te.Pipe.MTE2, 0), te.mutex(te.Pipe.MTE2, 1))
    stage_read = (te.mutex(te.Pipe.MTE1, 0), te.mutex(te.Pipe.MTE1, 1))
    l0_write = te.mutex(te.Pipe.MTE1, 2)
    l0_read = te.mutex(te.Pipe.M, 2)
    acc_write = te.mutex(te.Pipe.M, 3)
    acc_read = te.mutex(te.Pipe.FIX, 3)
    a_stages = (l1_a_stage0, l1_a_stage1)
    b_stages = (l1_b_stage0, l1_b_stage1)

    # The tuple loop is unrolled at trace time; stage IDs remain static.
    for stage in (0, 1):
        with te.lock_guard(stage_write[stage]):
            te.copy(copy_gm2l1, a_stages[stage], gm_a[m0:m0 + BASE_M, stage * BASE_K:(stage + 1) * BASE_K])
            te.copy(copy_gm2l1, b_stages[stage], gm_b[stage * BASE_K:(stage + 1) * BASE_K, n0:n0 + BASE_N])

    for i in range(K_LOOP // 2 - 1):
        for stage in (0, 1):
            with te.lock_guard(stage_read[stage]):
                with te.lock_guard(l0_write):
                    te.copy(copy_l12l0a, l0_a, a_stages[stage])
                    te.copy(copy_l12l0b, l0_b, b_stages[stage])
            # Refill only waits for this stage's MTE1 reader. Cube work below
            # uses a different resource ID, so no global fence prevents overlap.
            refill_k = (2 * i + stage + 2) * BASE_K
            with te.lock_guard(stage_write[stage]):
                te.copy(copy_gm2l1, a_stages[stage], gm_a[m0:m0 + BASE_M, refill_k:refill_k + BASE_K])
                te.copy(copy_gm2l1, b_stages[stage], gm_b[refill_k:refill_k + BASE_K, n0:n0 + BASE_N])
            with te.lock_guard(l0_read):
                with te.lock_guard(acc_write):
                    initialize = i == 0 if stage == 0 else False
                    te.mmad(mma, l0_c, l0_a, l0_b, params=te.MmadParams(BASE_M, BASE_N, BASE_K, 0, initialize))

    # Peel the final pair so it consumes stages without an out-of-bounds refill.
    for stage in (0, 1):
        with te.lock_guard(stage_read[stage]):
            with te.lock_guard(l0_write):
                te.copy(copy_l12l0a, l0_a, a_stages[stage])
                te.copy(copy_l12l0b, l0_b, b_stages[stage])
        with te.lock_guard(l0_read):
            with te.lock_guard(acc_write):
                te.mmad(mma, l0_c, l0_a, l0_b, params=te.MmadParams(BASE_M, BASE_N, BASE_K, 0, False))
    with te.lock_guard(acc_read):
        te.copy(copy_l0c2gm, global_c, l0_c)


def matmul_pipeline_tensor_api_launch(a, b, c):
    matmul_pipeline_tensor_api_kernel[NUM_BLOCKS, rt.current_stream()](a, b, c)
    return c


def _run_model_backend():
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    matmul_pipeline_tensor_api_launch(a, b, c)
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
    golden = torch.matmul(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)
    matmul_pipeline_tensor_api_launch(a, b, c)
    assert torch.allclose(c, golden, rtol=1e-3, atol=1e-3)


def matmul_pipeline_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample matmul_pipeline_tensor_api.")
    matmul_pipeline_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample matmul_pipeline_tensor_api run success.")
