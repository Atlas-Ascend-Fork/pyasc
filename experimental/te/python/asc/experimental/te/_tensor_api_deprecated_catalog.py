# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generated deprecated Tensor API (``asc::te``) catalog. Do not edit.

Regenerate with ``python experimental/te/scripts/gen_tensor_api_deprecated.py`` after an
asc-devkit header change. Each value is ``(version, removal_date, replacement,
message)``, taken from the ``ASC_DEPRECATED`` mark on the declaration.
"""

from __future__ import annotations

from typing import Optional

# yapf: disable
TENSOR_API_DEPRECATED: dict[str, tuple[Optional[str], Optional[str], Optional[str], Optional[str]]] = {
'Capacity': ('9.2.0', '2027/09/07', 'capacity', None),
 'Data': ('9.2.0', '2027/09/07', 'data', None),
 'Engine': ('9.2.0', '2027/09/07', 'engine', None),
 'Get': ('9.2.0', '2027/09/07', 'get', None),
 'Layout': ('9.2.0', '2027/09/07', 'layout', None),
 'Rank': ('9.2.0', '2027/09/07', 'rank', None),
 'SetL2CacheHint': ('9.2.0', '2027/09/07', 'set_l2_cache_hint', None),
 'Shape': ('9.2.0', '2027/09/07', 'shape', None),
 'Size': ('9.2.0', '2027/09/07', 'size', None),
 'Slice': ('9.2.0', '2027/09/07', 'slice', None),
 'Stride': ('9.2.0', '2027/09/07', 'stride', None),
 'Tensor': ('9.2.0', '2027/09/07', 'tensor', None),
}
# yapf: enable
