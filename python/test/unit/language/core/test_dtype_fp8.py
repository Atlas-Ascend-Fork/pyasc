# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Upstream FP8 names and Tensor API names share the same dtype and scalar bridge."""

from types import SimpleNamespace

import pytest

import asc
from asc.language.core.dtype import DataType, KnownTypes
from asc.language.core.ir_value import convert_value
from asc.language.core.utils import global_builder


@pytest.mark.parametrize("suffix", ["e4m3fn", "e5m2"])
def test_fp8_aliases_round_trip_through_scalar_materialization(monkeypatch, suffix):
    public_name = f"float8_{suffix}"
    dtype = getattr(asc, public_name)
    assert dtype is DataType(f"fp8_{suffix}")
    assert dtype is DataType(public_name)
    assert dtype is getattr(KnownTypes, public_name)
    assert dtype.sizeof() == 1

    # The native binding reports the upstream name, while the registry retains
    # the existing Tensor API name. Both directions must intern the same object.
    ir_type = SimpleNamespace(get_py_name=lambda: public_name)
    values = []

    def constant(value):
        values.append(value)
        return SimpleNamespace(get_type=lambda: ir_type)

    builder = SimpleNamespace(**{
        f"get_f8{suffix}_type": lambda: ir_type,
        f"get_f8{suffix}": constant,
    })
    monkeypatch.setattr(global_builder, "builder", builder)
    assert dtype.to_ir() is ir_type
    assert DataType.from_ir(ir_type) is dtype
    scalar = convert_value(1.5, dtype)
    assert scalar.dtype is dtype
    assert values == [1.5]


@pytest.mark.parametrize("name", ["void", "int4", "hif8"])
def test_non_scalar_extension_types_keep_materialization_error(monkeypatch, name):
    monkeypatch.setattr(global_builder, "builder", SimpleNamespace())
    with pytest.raises(RuntimeError, match="Unsupported dtype for materialization"):
        convert_value(1, DataType(name))
