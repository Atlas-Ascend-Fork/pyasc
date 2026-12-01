#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API matmul with bias — end-to-end operator sample.

Extends ``06_matmul_tensor_api`` to exercise two Tensor API surfaces beyond the base
matmul, both lowered through the default structured TeTrace in-process path:

* ``mmad(..., bias=bt)`` — the ``asc::te::mmad(atom, dst, fm, filter, bias)`` overload.
  The bias is a length-N vector staged GM -> L1 -> BiasTable, then added to the C
  accumulator on the (single) accumulating step (``cmatrixInitVal=True``), so the result
  is ``C = A @ B + bias`` broadcast across the M rows.
* ``GlobalTensor.set_l2_cache_hint(CacheMode)`` — the tensor ``set_l2_cache_hint``
  method, emitted on the GM output. It is a performance hint only, so the numeric
  result is unchanged.

Run on the Model backend (dav_3510 simulator models the Ascend950PR SoC). See README.md.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, cast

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


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def matmul_bias_tensor_api_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, bias: asc.GlobalAddress,
                                  c: asc.GlobalAddress):
    te = asc.experimental.te

    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(M, K))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(K, N))
    gm_bias = te.make_tensor(te.make_mem_ptr(bias), te.make_nd_layout(1, N, dtype="float"))
    # make_tensor is typed for the host path (LocalTensor/GlobalTensor); inside @asc.jit it
    # returns the traced GM tensor, which also carries set_l2_cache_hint. cast() is a no-op
    # at trace time and documents the GM-typed intent to static checkers.
    gm_c = cast(te.GlobalTensor, te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(M, N)))
    # SetL2CacheHint on the GM output (propagates to the slice taken below). Hint only,
    # so the numeric result is identical to the plain matmul.
    gm_c.set_l2_cache_hint(te.CacheMode.PERSISTENT)

    global_a = te.slice_(gm_a, te.make_coord(0, 0), te.make_shape(BASE_M, K))
    global_b = te.slice_(gm_b, te.make_coord(0, 0), te.make_shape(K, BASE_N))
    global_c = te.slice_(gm_c, te.make_coord(0, 0), te.make_shape(BASE_M, BASE_N))

    l1_a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
        te.make_nz_layout(BASE_M, K, dtype="half"),
    )
    l1_b = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=BASE_M * K * 2),
        te.make_nz_layout(K, BASE_N, dtype="half"),
    )
    l1_bias = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, dtype="float", offset=(BASE_M * K + K * BASE_N) * 2),
        te.make_nd_layout(1, N, dtype="float"),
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
    bt_bias = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.bias, dtype="float", offset=0),
        te.make_nd_layout(1, N, dtype="float"),
    )

    copy_gm2l1 = te.make_copy(te.CopyGM2L1())
    copy_l12l0a = te.make_copy(te.CopyL12L0A())
    copy_l12l0b = te.make_copy(te.CopyL12L0B())
    copy_l0c2gm = te.make_copy(te.CopyL0C2GM())
    mma = te.make_mmad(te.MmadOperation(), te.MmadTraitDefault())

    # Stage A, B and the bias vector into L1 (MTE2).
    te.copy(copy_gm2l1, l1_a, global_a)
    te.copy(copy_gm2l1, l1_b, global_b)
    te.copy(copy_gm2l1, l1_bias, gm_bias)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)

    # L1 -> L0A / L0B and L1 -> BiasTable (MTE1).
    te.copy(copy_l12l0a, l0_a, l1_a)
    te.copy(copy_l12l0b, l0_b, l1_b)
    te.data_copy_from_l1(bt_bias, l1_bias)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)

    # One accumulating Mmad with bias: C = A @ B + bias (cmatrixInitVal initializes C from bias).
    te.mmad(mma, l0_c, l0_a, l0_b, bias=bt_bias, params=te.MmadParams(BASE_M, BASE_N, BASE_K, 0, True))

    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.copy(copy_l0c2gm, global_c, l0_c)


def matmul_bias_tensor_api_launch(a, b, bias, c):
    matmul_bias_tensor_api_kernel[NUM_BLOCKS, rt.current_stream()](a, b, bias, c)
    return c


def _golden(a, b, bias):
    return (np.matmul(a.astype(np.float32), b.astype(np.float32)) + bias.astype(np.float32)[None, :]).astype(np.float16)


def _run_model_backend():
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    bias = rng.integers(-10, 10, size=(N, )).astype(np.float32)
    c = np.zeros((M, N), dtype=np.float16)
    golden = _golden(a, b, bias)
    matmul_bias_tensor_api_launch(a, b, bias, c)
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
    bias = torch.randint(-10, 10, (N, ), device="npu").to(torch.float32)
    c = torch.zeros((M, N), dtype=torch.float16, device="npu")
    golden = (torch.matmul(a.to(torch.float32), b.to(torch.float32)) + bias[None, :]).to(torch.float16)
    matmul_bias_tensor_api_launch(a, b, bias, c)
    assert torch.allclose(c, golden, rtol=1e-3, atol=1e-3)


def matmul_bias_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample matmul_bias_tensor_api.")
    matmul_bias_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample matmul_bias_tensor_api run success.")
