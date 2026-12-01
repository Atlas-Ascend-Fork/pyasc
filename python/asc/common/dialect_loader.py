# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Seam for optional extensions to register their MLIR dialect loaders.

Extensions register a callable here instead of requiring core code to import a
concrete extension. A loader may import its native bindings when invoked; merely
importing an extension and registering its loader stays host-only.
"""

from __future__ import annotations

from typing import Any, Callable, List

_DIALECT_LOADERS: List[Callable[[Any], None]] = []
_DIALECT_LOADER_GENERATION = 0


def register_dialect_loader(loader: Callable[[Any], None]) -> None:
    """Register ``loader(context)`` for an extension's MLIR dialects."""
    global _DIALECT_LOADER_GENERATION
    _DIALECT_LOADERS.append(loader)
    _DIALECT_LOADER_GENERATION += 1


def load_dialects(context: Any) -> None:
    """Load every registered extension dialect into ``context``."""
    for loader in tuple(_DIALECT_LOADERS):
        loader(context)


def dialect_loader_generation() -> int:
    """Return the registration generation for dependent capability caches."""
    return _DIALECT_LOADER_GENERATION
