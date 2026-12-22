# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes
from types import SimpleNamespace

import pytest

from asc.lib.runtime import interface


@pytest.mark.parametrize("device_ids", [(0, ), (0, 1), (1, 0)])
@pytest.mark.parametrize("requested", [None, 0])
@pytest.mark.parametrize("has_stream", [False, True])
def test_reset_clears_current_device_independent_of_stream_order(monkeypatch, device_ids, requested, has_stream):
    calls = []
    lib = SimpleNamespace(call=lambda name, arg: calls.append((name, arg.value)))
    state = SimpleNamespace(device_id=0, streams={key: None for key in device_ids}, lib=lib,
                            registrations={1: object()})
    if has_stream:
        state.streams[0] = ctypes.c_void_p(123)
    monkeypatch.setattr(interface, "state", state)
    monkeypatch.setattr(interface, "_lazy_init", lambda **kwargs: None)
    interface.reset_device(requested)
    expected = [("StreamDestroyWrapper", 123)] if has_stream else []
    assert calls == expected + [("DeviceResetWrapper", 0)]
    assert state.device_id is None
    assert all(stream is None for stream in state.streams.values())
    assert not state.registrations


def test_reset_after_device_switches_clears_current_device(monkeypatch):
    calls = []
    lib = SimpleNamespace(call=lambda name, arg: calls.append((name, arg.value)))
    state = SimpleNamespace(device_id=0, streams={0: None}, lib=lib, registrations={1: object()})
    monkeypatch.setattr(interface, "state", state)
    monkeypatch.setattr(interface, "_lazy_init", lambda **kwargs: None)

    interface.set_device(1)
    interface.set_device(0)
    interface.reset_device()

    assert calls == [("DeviceResetWrapper", 0), ("SetDeviceWrapper", 1), ("DeviceResetWrapper", 1),
                     ("SetDeviceWrapper", 0), ("DeviceResetWrapper", 0)]
    assert state.device_id is None
    assert not state.registrations
