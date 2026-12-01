# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Arch-name maps, derived from the generated route table.

- ``op_class_to_arch``: _ArchOp subclass name (e.g. "CopyGM2L1") -> short arch ("GM2L1").
- ``arch_to_cpp``: short arch ("GM2L1") -> route-table tag class name ("CopyGM2L1").

Both directions come from the ``cpp_class`` column of
``experimental/te/include/te/Dialect/Te/IR/TeRoutes.td``, so adding a route cannot leave these
maps behind. The emitted C++ uses the snake-case ``cpp_type`` column
(``copy_gm_to_l1`` etc.) instead; ``cpp_class`` only names the Python-side tag.
"""
from __future__ import annotations

import re
from typing import Optional

from ._route_data import COPY_ROUTES, MMAD_ROUTES

_ARCH_TO_CPP = {route["arch"]: route["cpp_class"] for route in COPY_ROUTES}
# Mmad has one arch tag (MmadOperation) shared by every mmad type.
_ARCH_TO_CPP.update({route["cpp_class"]: route["cpp_class"] for route in MMAD_ROUTES})

_OP_CLASS_TO_ARCH = {cpp: arch for arch, cpp in _ARCH_TO_CPP.items()}


def op_class_to_arch(name: str) -> str:
    """Map an _ArchOp subclass name to its short arch name."""
    return _OP_CLASS_TO_ARCH.get(name, name)


def arch_to_cpp(short: str) -> str:
    """Map a short arch name to its route-table tag class name (``cpp_class``)."""
    return _ARCH_TO_CPP.get(short, short)


def npu_arch_id(arch: Optional[str]) -> str:
    """``__NPU_ARCH__`` id for a bisheng arch spelling, or "" when it has none.

    The route table gates its dtype rows on this id because the asc-devkit only
    compiles those static_asserts for one arch. Returning "" means "unknown":
    availability checks are deferred while all existing dtype rules apply.
    ``dav-3510`` becomes ``3510``; ``generic`` / ``does-not-exist`` stay "".
    """
    if not arch:
        return ""
    match = re.fullmatch(r"dav-(\d+)", arch)
    return match.group(1) if match else ""
