# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deferred Tensor API surface.

Names here are reserved and fail loudly. They are not flattened onto
``asc.experimental.te``. The copy / mmad route table already exists; these
factories stay Deferred because the dialect has no matching
``Te_LayoutPattern`` or ``AddressSpace`` case.
"""

from __future__ import annotations

from typing import Any

from .errors import UnsupportedFeatureError


def _missing_layout_pattern(name: str, pattern: str) -> Any:
    raise UnsupportedFeatureError(f"asc.experimental.te.deferred.{name} has no Te_LayoutPattern case for {pattern}")


def _missing_address_space(name: str, space: str) -> Any:
    raise UnsupportedFeatureError(f"asc.experimental.te.deferred.{name} has no AddressSpace case for {space}")


def make_ssbuf_mem_ptr(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved SSBUF pointer factory. No ``AddressSpace`` case exists."""
    return _missing_address_space("make_ssbuf_mem_ptr", "SSBUF")


def make_nchw_layout(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved NCHW convolution layout. No ``Te_LayoutPattern`` case exists."""
    return _missing_layout_pattern("make_nchw_layout", "NCHW")


def make_nhwc_layout(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved NHWC convolution layout. No ``Te_LayoutPattern`` case exists."""
    return _missing_layout_pattern("make_nhwc_layout", "NHWC")


def make_nc1hwc0_layout(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved NC1HWC0 convolution layout. No ``Te_LayoutPattern`` case exists."""
    return _missing_layout_pattern("make_nc1hwc0_layout", "NC1HWC0")


def make_ncdhw_layout(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved NCDHW convolution layout. No ``Te_LayoutPattern`` case exists."""
    return _missing_layout_pattern("make_ncdhw_layout", "NCDHW")


def make_ndc1hwc0_layout(*_args: Any, **_kwargs: Any) -> Any:
    """Reserved NDC1HWC0 convolution layout. No ``Te_LayoutPattern`` case exists."""
    return _missing_layout_pattern("make_ndc1hwc0_layout", "NDC1HWC0")


__all__ = [
    "make_ssbuf_mem_ptr",
    "make_nchw_layout",
    "make_nhwc_layout",
    "make_nc1hwc0_layout",
    "make_ncdhw_layout",
    "make_ndc1hwc0_layout",
]
