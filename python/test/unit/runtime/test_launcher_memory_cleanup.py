# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from asc.runtime import config, launcher
from asc.runtime.launcher import LaunchOptions, Launcher
from asc.runtime.memory_handle import NumpyArrayHandle


@pytest.mark.parametrize("failure_point", [None, "launch", "synchronize"])
def test_launch_releases_h2d_allocations_for_success_and_runtime_errors(failure_point):
    allocated = []
    released = []
    copied_from_device = []
    synchronize_calls = []
    stream = object()
    pointers = iter((0x1000, 0x2000))

    def allocate_on_device(_source, _nbytes):
        pointer = ctypes.c_void_p(next(pointers))
        allocated.append(pointer.value)
        return pointer

    def launch(*_args, **_kwargs):
        if failure_point == "launch":
            raise RuntimeError("launch failed")

    def synchronize(selected_stream):
        synchronize_calls.append(selected_stream)
        if failure_point == "synchronize":
            raise RuntimeError("synchronize failed")

    def copy_from_device(_destination, source, _nbytes):
        copied_from_device.append(source.value)

    arrays = [np.arange(4, dtype=np.float32), np.arange(2, dtype=np.int32)]
    handles = [NumpyArrayHandle(array) for array in arrays]
    runtime = launcher.rt

    with patch.object(runtime, "copy_data_to_device", side_effect=allocate_on_device), \
            patch.object(runtime, "copy_data_from_device", side_effect=copy_from_device), \
            patch.object(runtime, "free", side_effect=lambda handle: released.append(handle.value)), \
            patch.object(runtime, "launch_kernel", side_effect=launch), \
            patch.object(runtime, "synchronize", side_effect=synchronize):
        runner = Launcher(LaunchOptions(core_num=1, stream=stream))
        if failure_point is None:
            runner.launch_kernel(object(), handles, enable_debug=False, func_name="test_kernel")
        else:
            with pytest.raises(RuntimeError, match=failure_point):
                runner.launch_kernel(object(), handles, enable_debug=False, func_name="test_kernel")

    assert allocated == [0x1000, 0x2000]
    assert released == allocated
    assert synchronize_calls == ([] if failure_point == "launch" else [stream])
    assert copied_from_device == (allocated if failure_point is None else [])


def test_graph_launch_records_device_pointers_without_host_sync():
    stream = ctypes.c_void_p(42)
    runner = Launcher(LaunchOptions(core_num=1, stream=stream))
    device = launcher.TorchNpuTensorArgument(MagicMock())
    device.tensor.data_ptr.return_value = 0x1000
    with patch.object(launcher, "_capture_stream") as capture, \
            patch.object(launcher.rt, "launch_kernel") as launch, \
            patch.object(launcher.rt, "synchronize") as synchronize:
        capture.get.return_value = stream.value
        runner.launch_kernel(object(), [device, np.int32(7)], enable_debug=False, func_name="device_only")
        launch.assert_called_once()
        synchronize.assert_not_called()
        with pytest.raises(RuntimeError, match="device tensor pointers"):
            runner.launch_kernel(object(), [NumpyArrayHandle(np.zeros(8))], False, "host_buffer")
        capture.get.return_value = 17
        with pytest.raises(RuntimeError, match="capturing NPU stream"):
            runner.launch_kernel(object(), [device], False, "wrong_stream")
        launch.assert_called_once()


@pytest.mark.parametrize("same_stream,host_argument", [(True, False), (False, False), (True, True)])
def test_batch_defers_only_device_launches_on_its_stream(same_stream, host_argument):
    stream = MagicMock(npu_stream=42)
    pointer = ctypes.c_void_p(42 if same_stream else 17)
    runner = Launcher(LaunchOptions(core_num=1, stream=pointer))
    device = launcher.TorchNpuTensorArgument(MagicMock())
    device.tensor.data_ptr.return_value = 0x1000
    args = [device, np.int32(1)]
    host = MagicMock(spec=NumpyArrayHandle)
    host.copy_to_device.return_value = 0x2000
    if host_argument:
        args.append(host)
    with patch.object(launcher.rt, "launch_kernel") as launch, patch.object(launcher.rt, "synchronize") as sync:
        runner.launch_kernel(object(), args, False, "batch_test", batch_stream=stream)
        launch.assert_called_once()
        if same_stream and not host_argument:
            device.tensor.record_stream.assert_called_once_with(stream)
            sync.assert_not_called()
        else:
            sync.assert_called_once_with(pointer)
            device.tensor.record_stream.assert_not_called()
        if host_argument:
            host.copy_from_device.assert_called_once()
            host.release_memory.assert_called_once()


def test_batch_restores_context_and_waits_after_exception(monkeypatch):
    torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    torch.npu.is_current_stream_capturing.return_value = False
    stream = torch.npu.current_stream.return_value

    with pytest.raises(ValueError, match="model failed"):
        with launcher.torch_npu_launch_batch():
            assert launcher._batch_stream.get() is stream
            raise ValueError("model failed")
    assert launcher._batch_stream.get() is None
    stream.synchronize.assert_called_once()


@pytest.mark.parametrize("soc",
                         [platform for platform in config.Platform if platform.value.startswith("Ascend950DT_95")])
def test_ascend950dt_uses_c310_memory_capacities(soc):
    assert launcher.get_platform_info(soc) == launcher.get_platform_info(config.Platform.Ascend950PR_9599)
