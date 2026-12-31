# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared toolchain probes for TE Python tests."""

import os
from pathlib import Path
import shutil

from asc.experimental.te.runtime import TeCompiler

_SYNC_HEADER = Path("tensor_api/arch/sync/sync_pipe.h")


def bisheng_available() -> bool:
    return shutil.which(os.environ.get("PYASC_COMPILER", "bisheng")) is not None


def native_sync_headers_available() -> bool:
    """Whether the selected devkit provides the native sync API used by TE."""
    try:
        roots = TeCompiler._devkit_roots()
    except Exception:
        return False
    return any((Path(root) / _SYNC_HEADER).is_file() for root in roots)


def native_compiler_available() -> bool:
    return bisheng_available() and native_sync_headers_available()
