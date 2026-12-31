# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Trace UB2UB completion through the V token and emitted PIPE_V helper."""

import re

import asc
import pytest
from _toolchain import native_sync_headers_available
from asc.experimental import te
from asc.experimental.te._te_trace import compile_te_module, trace_te_module
from asc.language.core.dtype import half
from asc.runtime.config import KernelType
from asc.experimental.te.runtime import TeCompileOptions

pytestmark = pytest.mark.skipif(not native_sync_headers_available(), reason="needs current Tensor API sync headers")


def test_ub2ub_join_wait_emits_vector_pipe():

    def kernel(a: asc.GlobalAddress):
        src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype="half", offset=0),
                             te.make_nd_ext_layout(16, 16))
        dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype="half", offset=512),
                             te.make_nd_ext_layout(16, 16))
        first = te.advanced.copy(te.CopyUB2UB(), dst, src)
        second = te.advanced.copy(te.CopyUB2UB(), dst, src)
        te.advanced.wait(te.advanced.join(first, second))

    trace = trace_te_module(kernel, [half], func_name="ub2ub_join_wait")
    try:
        text = trace.finalize()
        assert re.search(r"!te\.async_token<\s*V\s*>", text)
        options = TeCompileOptions(kernel_type=KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
        cpp = compile_te_module(trace.module, "ub2ub_join_wait", options)
        # Same-resource joins are dependency-only markers and need no runtime
        # call. Both producers must still issue before the resource-wide wait.
        first_issue = cpp.index("PyAscTeIssueTokenV(")
        second_issue = cpp.index("PyAscTeIssueTokenV(", first_issue + 1)
        wait = cpp.index("PyAscTeWaitTokenV(")
        assert first_issue < second_issue < wait
        assert "PYASC_TE_DEFINE_ASYNC_TOKEN(V, PIPE_V)" in cpp
    finally:
        trace.close()
