# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib

from .codegen.function_visitor import CodegenOptions
from .runtime.compiler import CompileOptions
from .runtime.jit import jit
from .runtime.launcher import LaunchOptions
from .language import *  # noqa F403
from .language import __all__ as lan_all

__all__ = [
    # .codegen.function_visitor
    "CodegenOptions",
    # .runtime.compiler
    "CompileOptions",
    # .runtime.jit
    "jit",
    # .runtime.launcher
    "LaunchOptions", "experimental",  # noqa: F405 - loaded lazily by __getattr__
]

__all__.extend(lan_all)


def __getattr__(name):
    """PEP 562: lazy ``asc.experimental`` import."""
    if name == "experimental":
        module = importlib.import_module(".experimental", __name__)
        globals()["experimental"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"experimental"})
