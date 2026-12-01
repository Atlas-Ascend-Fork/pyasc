# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Register the Tensor API JIT factory without importing it from pyasc itself."""

from __future__ import annotations


def _factory(fn, options):
    from asc.experimental.te.runtime import TeJITFunction, select_te_jit

    if select_te_jit(fn, options):
        return TeJITFunction(fn, **options)
    return None


def _stack_probe():
    """Name this stack while a TeTrace runs, so mainline can report a mix."""
    from . import jit as tjit

    return "Tensor API (asc.experimental.te)" if tjit.has_active_trace() else None


def install() -> None:
    from asc.common.dialect_loader import register_dialect_loader
    from asc.runtime.jit import register_jit_factory
    from asc.common.stack_seam import register_stack_probe
    from ._mlir_ctx import load_te_dialects

    register_jit_factory(_factory)
    register_stack_probe(_stack_probe)
    register_dialect_loader(load_te_dialects)
