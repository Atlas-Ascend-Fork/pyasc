# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Opt-in 950DT test. Run explicitly with pytest on one visible NPU."""

import ctypes

import pytest
import torch
import torch_npu  # noqa: F401

import asc
from asc.experimental import te
from asc.experimental.te.runtime import prepare_torch_launch
from asc.runtime import config, launcher


@asc.jit(always_compile=False, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def copy_tile(src: asc.GlobalAddress, dst: asc.GlobalAddress):
    layout = te.make_nd_ext_layout(16, 16)
    x = te.make_tensor(te.make_mem_ptr(src), layout)
    y = te.make_tensor(te.make_mem_ptr(dst), layout)
    tmp = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0), layout)
    te.copy(te.CopyGM2UB(), tmp, x)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    te.copy(te.CopyUB2GM(), y, tmp)
    asc.experimental.te.set_flag(asc.HardEvent.MTE3_MTE2, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


@pytest.fixture(scope="module", autouse=True)
def device():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("native", [False, True])
def test_rebind_and_stream_guard(native):
    src = torch.arange(256, dtype=torch.float16, device="npu").view(16, 16)
    dst = torch.empty_like(src)
    stream = torch.npu.current_stream()
    copy_tile[1, ctypes.c_void_p(stream.npu_stream)](src, dst)
    torch.testing.assert_close(dst.cpu(), src.cpu())
    submit = prepare_torch_launch(copy_tile, 1, src, dst, native_checks=native)
    other = src + 1
    result = torch.zeros_like(other)
    dst.zero_()
    with launcher.torch_npu_launch_batch():
        submit(other, result)
        with pytest.raises(ValueError):
            submit(src[:8], dst)
        with pytest.raises(TypeError):
            submit(src.t(), dst)
        with torch.npu.stream(torch.npu.Stream()), pytest.raises(RuntimeError):
            submit(src, dst)
        submit(src, dst)
    torch.testing.assert_close(result.cpu(), other.cpu())
    torch.testing.assert_close(dst.cpu(), src.cpu())


def test_native_argument_buffer_and_error(monkeypatch):
    """Intercept the resolved C ABI to check bytes, errors and call count."""
    from asc.lib.runtime import state

    src = torch.ones((16, 16), dtype=torch.float16, device="npu")
    dst = torch.zeros_like(src)
    stream = torch.npu.current_stream()
    copy_tile[1, ctypes.c_void_p(stream.npu_stream)](src, dst)
    torch.npu.synchronize()
    calls = []

    @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
                      ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)
    def fail(stub, blocks, args, size, sm, current):
        calls.append((stub, blocks, tuple(args[:2]), size, sm, current))
        return 123

    monkeypatch.setattr(state.lib.lib, "KernelLaunchWrapper", fail)
    submit = prepare_torch_launch(copy_tile, 1, src, dst, native_checks=True)
    other = src + 1
    with launcher.torch_npu_launch_batch():
        with pytest.raises(ValueError):
            submit(other, dst[:8])
        assert not calls
        with pytest.raises(RuntimeError, match="KernelLaunchWrapper returned 123"):
            submit(other, dst)
    assert len(calls) == 1
    stub, blocks, words, size, sm, current = calls[0]
    assert stub and blocks == 1 and size == 16 and sm is None and current == stream.npu_stream
    assert words == (other.data_ptr(), dst.data_ptr())
