# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public exceptions raised by the Tensor API Python contract."""


class TensorAPIError(Exception):
    """Base class for Tensor API failures."""


class UnsupportedFeatureError(TensorAPIError):
    """A valid API or route is unavailable in the current context.

    Raised when a dynamic action is called with no tracing backend, or when a
    host-side route check rejects an unsupported engine/pattern combination.
    """


class AmbiguousRoutingError(TensorAPIError):
    """More than one operation route remains after frontend inference."""


class TraceError(TensorAPIError):
    """The contract layer could not construct or emit a typed trace operation."""


class CompilationError(TensorAPIError):
    """A backend failed to compile a Tensor API program.

    Raised on the in-process TE path (``kernel_uses_tensor_api``) when
    codegen or ``Compiler.run_inprocess`` raises ``RuntimeError`` or
    ``MLIRError``. ``NotImplementedError`` (constexpr / non-pointer args) is
    not wrapped. Language-only ``@asc.jit`` still raises ``RuntimeError``.
    """


__all__ = [
    "TensorAPIError",
    "UnsupportedFeatureError",
    "AmbiguousRoutingError",
    "TraceError",
    "CompilationError",
]
