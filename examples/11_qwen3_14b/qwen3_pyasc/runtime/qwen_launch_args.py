# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read-only tiling metadata for Qwen prefill and decode recording."""
from contextlib import contextmanager
from contextvars import ContextVar

_argument_scope = ContextVar('qwen_launch_arguments', default=None)


class _Arguments:

    def __init__(self):
        self.readonly_structs = {}


def readonly_launch_argument(value):
    scope = _argument_scope.get()
    if scope is not None and id(value) not in scope.readonly_structs:
        scope.readonly_structs[id(value)] = (value, value.pack())
    return value


@contextmanager
def cached_launch_arguments():
    scope = _argument_scope.get()
    if scope is not None:
        yield scope
        return
    scope = _Arguments()
    token = _argument_scope.set(scope)
    try:
        yield scope
    finally:
        _argument_scope.reset(token)
