# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes

import pytest

from asc.lib.runtime import interface


@pytest.mark.parametrize("nbytes", [64, 4096])
def test_copy_failure_releases_allocated_device_memory(monkeypatch, nbytes):
    allocated = ctypes.c_void_p(1234)
    freed = []
    monkeypatch.setattr(interface, "_lazy_init", lambda **kwargs: None)
    monkeypatch.setattr(interface, "malloc", lambda *args: allocated)
    monkeypatch.setattr(interface, "free", lambda handle: freed.append(handle.value))

    def fail_copy(*args):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(interface, "memcpy", fail_copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        interface.copy_data_to_device(ctypes.c_void_p(5678), nbytes)
    assert freed == [1234]


def test_successful_copy_returns_allocation_without_freeing(monkeypatch):
    allocated = ctypes.c_void_p(1234)
    calls = []
    monkeypatch.setattr(interface, "_lazy_init", lambda **kwargs: None)
    monkeypatch.setattr(interface, "malloc", lambda *args: allocated)
    monkeypatch.setattr(interface, "memcpy", lambda *args: calls.append("copy"))
    monkeypatch.setattr(interface, "free", lambda handle: calls.append("free"))
    assert interface.copy_data_to_device(ctypes.c_void_p(5678), 64) is allocated
    assert calls == ["copy"]


def test_cleanup_failure_does_not_mask_copy_error(monkeypatch, caplog):
    allocated = ctypes.c_void_p(1234)
    monkeypatch.setattr(interface, "_lazy_init", lambda **kwargs: None)
    monkeypatch.setattr(interface, "malloc", lambda *args: allocated)

    def fail_copy(*args):
        raise RuntimeError("copy failed")

    def fail_free(handle):
        raise RuntimeError("free failed")

    monkeypatch.setattr(interface, "memcpy", fail_copy)
    monkeypatch.setattr(interface, "free", fail_free)
    with pytest.raises(RuntimeError, match="copy failed"):
        interface.copy_data_to_device(ctypes.c_void_p(5678), 64)
    assert "free failed" in caplog.text
