# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Static P6 dispatch choices. Set before loading or capturing the model."""

import os


def _enabled(name):
    value = os.environ.get("PYASC_P6_" + name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"PYASC_P6_{name} must be 0 or 1")
    return value == "1"


NORM = _enabled("NORM")
QKV = _enabled("QKV")
SWIGLU = _enabled("SWIGLU")
HEAD = _enabled("HEAD")
