# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only dependency hashes must follow Python closure name precedence."""
import sys

import pytest

from asc.codegen.function import Function


@pytest.fixture
def function_class():
    return Function


def value():
    return -1


def make_kernel(captured, function_class):
    value = captured

    def kernel():
        return value

    return function_class(kernel)


def test_unreferenced_global_callable_does_not_reject_legal_closure(function_class):
    kernel = make_kernel(7, function_class)
    kernel.cache_key
    captured = [val for (name, _), (val, _) in kernel.used_global_vals.items() if name == "value"]
    assert len(captured) == 1
    assert captured[0] == kernel.compute_globals()["value"] == 7


def test_dependency_value_matches_codegen_closure_with_same_named_global(function_class, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "value", -1)
    kernel = make_kernel(9, function_class)
    kernel.cache_key
    captured = [val for (name, _), (val, _) in kernel.used_global_vals.items() if name == "value"]
    assert captured == [kernel.compute_globals()["value"]] == [9]


def test_nonlocal_none_does_not_fall_back_to_same_named_global(function_class):
    kernel = make_kernel(None, function_class)
    kernel.cache_key
    assert not any(name == "value" for name, _ in kernel.used_global_vals)


def global_kernel():
    return value


def test_global_only_reference_still_records_the_global(function_class, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "value", -1)
    kernel = function_class(global_kernel)
    kernel.cache_key
    captured = [val for (name, _), (val, _) in kernel.used_global_vals.items() if name == "value"]
    assert len(captured) == 1
    assert captured[0] == -1
