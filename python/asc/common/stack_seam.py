# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Seam for extensions to declare which kernel stack is executing.

A ``@require_jit`` language primitive is meaningful only inside a language-stack
kernel, where the mainline ``ir.Builder`` exists. Inside an extension kernel
(currently ``asc.experimental.te``) that builder is absent by design, so such a
primitive can otherwise report only the symptom - that it was called without an
initialized global builder - rather than the cause, which is that the kernel
mixed two stacks.

Extensions register a probe here and mainline names both stacks in the error.
The indirection is the sanctioned direction: mainline never imports a concrete
extension. Compare ``register_jit_factory`` in :mod:`asc.runtime.jit`, which
uses the same shape for the decorator choice.
"""

from __future__ import annotations

from typing import Callable, List, Optional

#: ``probe() -> stack description, or None`` when that stack is not running.
_STACK_PROBES: List[Callable[[], Optional[str]]] = []


def register_stack_probe(probe: Callable[[], Optional[str]]) -> None:
    """Register a callable naming the extension stack currently executing."""
    _STACK_PROBES.append(probe)


def active_extension_stack() -> Optional[str]:
    """The extension stack running right now, or ``None`` on the language stack.

    A probe that raises is treated as "not running": a broken probe must not
    turn every ``@require_jit`` call into a confusing failure of its own.
    """
    for probe in _STACK_PROBES:
        try:
            name = probe()
        except Exception:  # pylint: disable=broad-except
            continue
        if name:
            return name
    return None
