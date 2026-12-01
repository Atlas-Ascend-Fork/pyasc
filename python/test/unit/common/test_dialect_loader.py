# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Extension dialect-loader registration and the shared dtype capability probe."""

from types import SimpleNamespace

import pytest

import asc._C
from asc.common import dialect_loader
from asc.common.dialect_loader import load_dialects, register_dialect_loader
from asc.language.core import dtype


@pytest.fixture()
def _restore_loader_state():
    loaders = list(dialect_loader._DIALECT_LOADERS)
    generation = dialect_loader._DIALECT_LOADER_GENERATION
    parse_cache = dict(dtype._MLIR_PARSE_CACHE)
    yield
    dialect_loader._DIALECT_LOADERS[:] = loaders
    dialect_loader._DIALECT_LOADER_GENERATION = generation
    dtype._MLIR_PARSE_CACHE.clear()
    dtype._MLIR_PARSE_CACHE.update(parse_cache)


def test_no_registered_loaders_is_a_safe_noop(_restore_loader_state):
    dialect_loader._DIALECT_LOADERS[:] = []
    load_dialects(object())


def test_registered_loaders_are_lazy_and_run_in_order(_restore_loader_state):
    dialect_loader._DIALECT_LOADERS[:] = []
    calls = []

    def make_loader(name):
        return lambda context: calls.append((name, context))

    register_dialect_loader(make_loader("first"))
    register_dialect_loader(make_loader("second"))
    assert calls == []

    context = object()
    load_dialects(context)
    assert calls == [("first", context), ("second", context)]


def test_mlir_supports_uses_loaders_registered_after_a_failed_probe(_restore_loader_state, monkeypatch):
    dialect_loader._DIALECT_LOADERS[:] = []
    dtype._MLIR_PARSE_CACHE.clear()

    class Context:
        extension_dialects_loaded = False

    class Type:

        @staticmethod
        def parse(spelling, context):
            if spelling.startswith("!") and not context.extension_dialects_loaded:
                raise RuntimeError("unregistered dialect")
            return spelling

    fake_ir = SimpleNamespace(Context=Context, Type=Type, load_dialects=lambda context: None)
    monkeypatch.setattr(asc._C, "ir", fake_ir)

    assert dtype.mlir_supports("float16")
    assert not dtype.mlir_supports("hif8")
    assert not dtype.mlir_supports("fp8_e8m0")

    register_dialect_loader(lambda context: setattr(context, "extension_dialects_loaded", True))
    assert dtype.mlir_supports("hif8")
    assert dtype.mlir_supports("fp8_e8m0")
