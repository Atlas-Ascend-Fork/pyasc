# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Load optional ``te`` MLIR dialects via the experimental native extension."""

from __future__ import annotations

from typing import Any


def load_te_dialects(ctx: Any) -> None:
    from asc._C.libpyasc import te

    te.ir.load_dialects(ctx)


def ensure_te_passes_registered() -> None:
    from asc._C import libpyasc

    _ = libpyasc.te.passes
