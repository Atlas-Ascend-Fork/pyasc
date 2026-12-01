# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The extension-stack probe seam and how ``require_jit`` reports a mixed kernel."""

import pytest

from asc.common import stack_seam
from asc.common.stack_seam import active_extension_stack, register_stack_probe
from asc.language.core.utils import require_jit


@pytest.fixture()
def _restore_probes():
    saved = list(stack_seam._STACK_PROBES)
    yield
    stack_seam._STACK_PROBES[:] = saved


def test_no_probe_registered_means_language_stack(_restore_probes):
    stack_seam._STACK_PROBES[:] = []
    assert active_extension_stack() is None


def test_probe_naming_a_stack_is_reported(_restore_probes):
    stack_seam._STACK_PROBES[:] = []
    register_stack_probe(lambda: "Tensor API (asc.experimental.te)")
    assert active_extension_stack() == "Tensor API (asc.experimental.te)"


def test_a_none_probe_does_not_hide_a_later_probe(_restore_probes):
    stack_seam._STACK_PROBES[:] = []
    register_stack_probe(lambda: None)
    register_stack_probe(lambda: "second")
    assert active_extension_stack() == "second"


def test_a_raising_probe_is_skipped_not_propagated(_restore_probes):
    # A broken probe must not turn every require_jit call into its own failure.
    stack_seam._STACK_PROBES[:] = []

    def boom():
        raise RuntimeError("probe is broken")

    register_stack_probe(boom)
    register_stack_probe(lambda: "survivor")
    assert active_extension_stack() == "survivor"


def test_require_jit_outside_a_kernel_still_reports_the_missing_builder(_restore_probes):
    # The unchanged path: no extension stack, no builder, so the original error.
    stack_seam._STACK_PROBES[:] = []

    @require_jit
    def primitive():
        return None

    with pytest.raises(RuntimeError, match="without initialization of global builder"):
        primitive()


def test_require_jit_inside_an_extension_stack_names_both_stacks(_restore_probes):
    stack_seam._STACK_PROBES[:] = []
    register_stack_probe(lambda: "Tensor API (asc.experimental.te)")

    @require_jit
    def primitive():
        return None

    with pytest.raises(NotImplementedError) as excinfo:
        primitive()
    message = str(excinfo.value)
    assert "primitive" in message
    assert "Tensor API (asc.experimental.te)" in message
    # Names the other stack and says what to do about it.
    assert "language-stack" in message
    assert "split the work" in message
