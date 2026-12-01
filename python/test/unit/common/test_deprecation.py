# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Python ``ASC_DEPRECATED``-shaped decorator and warning helpers."""

import pytest

from asc.common.deprecation import (
    AscCApiDeprecationWarning,
    DeprecationInfo,
    deprecated,
    format_deprecation_message,
    warn_deprecated,
)


def test_format_matches_structured_c_macro():
    text = format_deprecation_message("asc_add_sync", version="9.2.0", removal_date="2028/09/03",
                                      replacement="asc_add and asc_sync")
    assert "asc_add_sync is deprecated since 9.2.0" in text
    assert "2028/09/03" in text
    assert "asc_add and asc_sync" in text


def test_format_prefers_explicit_message():
    text = format_deprecation_message("asc_get_block_idx", message="NOTICE: use block_idx instead.")
    assert text == "NOTICE: use block_idx instead."


def test_decorator_warns_on_call():

    @deprecated(version="9.2.0", removal_date="2028/09/03", replacement="asc_add and asc_sync")
    def asc_add_sync():
        return "ok"

    with pytest.warns(AscCApiDeprecationWarning, match="asc_add_sync is deprecated since 9.2.0"):
        assert asc_add_sync() == "ok"
    assert asc_add_sync.__deprecated__ is True
    assert asc_add_sync.__deprecated_info__.replacement == "asc_add and asc_sync"
    assert "deprecated" in (asc_add_sync.__doc__ or "")


def test_warn_deprecated_is_visible():
    with pytest.warns(AscCApiDeprecationWarning, match="asc_set_atomic_none"):
        warn_deprecated(DeprecationInfo("asc_set_atomic_none", replacement="asc_disable_dma_atomic"))
