# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Native session boundaries are recorded; Profiler state and CSV parsing are real."""
import csv

import pytest

from asc.lib.profiling import profiler as module


class NativeRecorder:

    def __init__(self):
        self.events = []

    def init(self, path):
        self.events.append("init")

    def create_config(self, *args):
        self.events.append("create")
        return object()

    def start(self, config):
        self.events.append("start")

    def stop(self, config):
        self.events.append("stop")

    def destroy_config(self, config):
        self.events.append("destroy")

    def finalize(self):
        self.events.append("finalize")


@pytest.fixture
def profiler(tmp_path, monkeypatch):
    native = NativeRecorder()
    monkeypatch.setattr(module, "MsprofInterface", lambda: native)
    instance = module.Profiler(str(tmp_path))
    run = tmp_path / "run_1"
    run.mkdir()
    with (run / "op_summary_1.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["Task ID", "Op Name", "Task Type", "Task Duration(us)"])
        writer.writerow([1, "kernel", "AI_CORE", 3.5])
    monkeypatch.setattr(instance, "export", lambda: native.events.append("export"))
    original_cleanup = instance.cleanup

    def cleanup():
        native.events.append("cleanup")
        assert not instance.started
        original_cleanup()

    monkeypatch.setattr(instance, "cleanup", cleanup)
    return instance, native


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_body_exception_finalizes_before_cleanup(profiler, error):
    instance, native = profiler
    with pytest.raises(error, match="body failure"):
        with instance.profile(device_id=0):
            raise error("body failure")
    assert native.events == ["init", "create", "start", "stop", "destroy", "finalize", "cleanup"]
    assert instance.config is None
    assert not instance.started


def test_repeated_stop_does_not_reuse_destroyed_config(profiler):
    instance, native = profiler
    instance.start(device_id=0)
    instance.stop()
    instance.stop()
    assert native.events == ["init", "create", "start", "stop", "destroy", "finalize"]
    assert not instance.started
    assert instance.config is None


@pytest.mark.parametrize("phase,expected", [
    ("init", ["init"]),
    ("create_config", ["init", "create", "finalize"]),
    ("start", ["init", "create", "start", "destroy", "finalize"]),
])
def test_start_failure_rolls_back_completed_phases(profiler, monkeypatch, phase, expected):
    instance, native = profiler
    original = getattr(native, phase)

    def fail(*args):
        original(*args)
        raise RuntimeError("startup failure")

    monkeypatch.setattr(native, phase, fail)
    with pytest.raises(RuntimeError, match="startup failure"):
        instance.start(device_id=0)
    assert native.events == expected
    assert instance.config is None
    assert not instance.started


def test_start_cleanup_failure_does_not_mask_start_error(profiler, monkeypatch, caplog):
    instance, native = profiler

    def fail_start(config):
        native.events.append("start")
        raise RuntimeError("original start error")

    def fail_destroy(config):
        native.events.append("destroy")
        raise RuntimeError("destroy error")

    monkeypatch.setattr(native, "start", fail_start)
    monkeypatch.setattr(native, "destroy_config", fail_destroy)
    with pytest.raises(RuntimeError, match="original start error"):
        instance.start(device_id=0)
    assert native.events == ["init", "create", "start", "destroy", "finalize"]
    assert "Failed to destroy profiler configuration" in caplog.text


def test_retry_after_configuration_failure(profiler, monkeypatch):
    instance, native = profiler
    original = native.create_config
    attempts = 0

    def create(*args):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            native.events.append("create")
            raise RuntimeError("invalid device")
        return original(*args)

    monkeypatch.setattr(native, "create_config", create)
    with pytest.raises(RuntimeError, match="invalid device"):
        instance.start(device_id=999999)
    instance.start(device_id=0)
    instance.stop()
    assert native.events == ["init", "create", "finalize", "init", "create", "start", "stop", "destroy", "finalize"]


def test_successful_context_parses_csv_after_finalization(profiler):
    instance, native = profiler
    with instance.profile(device_id=0):
        pass
    assert native.events == ["init", "create", "start", "stop", "destroy", "finalize", "export", "cleanup"]
    assert instance.last_result.tasks[0].duration == 3.5
    assert not instance.started


def test_device_failure_preserves_original_error(monkeypatch):
    monkeypatch.setattr(module, "MsprofInterface", lambda: None)

    def fail_device():
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(module.rt, "current_device", fail_device)
    instance = module.Profiler()
    with pytest.raises(RuntimeError, match="device unavailable"):
        with instance.profile():
            pytest.fail("profiling should not have started")
    instance.cleanup()


def test_cleanup_removes_temporary_result_only_once(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "MsprofInterface", lambda: None)
    instance = module.Profiler()
    result_path = tmp_path / "profile"
    result_path.mkdir()
    instance.result_path = str(result_path)
    instance.cleanup()
    assert not result_path.exists()
    assert instance.result_path is None
    instance.cleanup()
