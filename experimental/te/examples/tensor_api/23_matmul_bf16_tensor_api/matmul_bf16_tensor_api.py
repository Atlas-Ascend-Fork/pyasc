#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""16×16 bf16 GEMM: the dav-3510 ``(f32, bf16, bf16, f32)`` mmad route.

f16 / f32 / i8 already have tutorials. This sample is the remaining
asc-devkit cube dtype that does not need MX scale address spaces.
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
from asc.experimental import te

logging.basicConfig(level=logging.INFO)

TILE = 16

_JIT = dict(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
            npu_arch="dav-3510")


def _f32_to_bf16_bits(values_f32):
    """Exact for integers in [-256, 256]; used when numpy/torch have no bf16."""
    bits = np.ascontiguousarray(values_f32, dtype=np.float32).view(np.uint32)
    return np.ascontiguousarray((bits >> 16).astype(np.uint16))


def _bf16_bits_to_f32(bits_u16):
    bits32 = bits_u16.astype(np.uint32) << 16
    return bits32.view(np.float32).copy()


def _as_bf16(values_f32):
    if hasattr(np, "bfloat16"):
        return values_f32.astype(np.bfloat16)
    try:
        return values_f32.astype(np.dtype("bfloat16"))
    except TypeError:
        try:
            import torch
            return torch.from_numpy(np.ascontiguousarray(values_f32)).to(torch.bfloat16)
        except ImportError:
            return _f32_to_bf16_bits(values_f32)


def _host_buf(tensor):
    return getattr(tensor, "_host_buffer", tensor)


def _to_f32(array):
    array = _host_buf(array)
    try:
        import torch
        if isinstance(array, torch.Tensor):
            return array.float().cpu().numpy()
    except ImportError:
        pass
    if "bfloat16" in str(getattr(array, "dtype", "")):
        return np.asarray(array, dtype=np.float32)
    arr = np.asarray(array)
    if arr.dtype == np.uint16:
        return _bf16_bits_to_f32(arr)
    return arr.astype(np.float32)


def _host_bf16(values_f32):
    """Host GM tensor whose pointer dtype is bf16 even if the buffer is uint16 bits."""
    raw = _as_bf16(values_f32)
    if "bfloat16" in str(getattr(raw, "dtype", "")):
        return te.from_dlpack(raw)
    raw = np.ascontiguousarray(raw)
    return te.from_dlpack(raw, dtype=te.bf16)


@asc.jit(**_JIT)
def matmul_bf16(a: te.GlobalTensor, b: te.GlobalTensor, c: te.GlobalTensor):
    """16×16 ``C = A @ B`` with bf16 inputs and an f32 accumulator / writeback."""
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.bf16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.bf16))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.bf16, offset=TILE * TILE * 2),
                          te.make_nz_layout(TILE, TILE, dtype=te.bf16))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.bf16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.bf16))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.bf16, offset=0),
                          te.make_zn_layout(TILE, TILE, dtype=te.bf16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype=te.f32))
    te.data_copy_gm2l1(l1_a, a)
    te.data_copy_gm2l1(l1_b, b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.MmadOperation(), l0_c, l0_a, l0_b, params=te.MmadParams(TILE, TILE, TILE, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(c, l0_c)


def _golden(a, b):
    return np.matmul(_to_f32(a), _to_f32(b)).astype(np.float32)


def _run_model_backend():
    rng = np.random.default_rng(23)
    a = _host_bf16(rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float32))
    b = _host_bf16(rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float32))
    c = te.from_dlpack(np.zeros((TILE, TILE), dtype=np.float32))
    kernel = asc.jit(**_JIT)(matmul_bf16.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(_to_f32(c), _golden(a, b), atol=1e-2, rtol=1e-2)


def matmul_bf16_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    config.set_platform(backend, platform)
    if backend == config.Backend.Model:
        _run_model_backend()
    else:
        raise ValueError("this sample is the small dav-3510 / Model path only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", type=str, default="Model", help="backend to run")
    parser.add_argument("-v", type=str, default=None, help="platform to run")
    args = parser.parse_args()
    if args.r not in config.Backend.__members__:
        raise ValueError("Unsupported Backend! Supported: ['Model', 'NPU']")
    backend = config.Backend(args.r)
    platform = None if args.v is None else config.Platform(args.v)
    logging.info("[INFO] start process sample matmul_bf16_tensor_api.")
    matmul_bf16_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample matmul_bf16_tensor_api run success.")
