# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import asc.runtime.config as config
import torch
import torch_npu  # noqa: F401

from kernels.verified_sampling import commit_greedy


def test_packed_rows_stop_at_first_rejection_and_preserve_bonus():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    # Logical target and bonus rows are deliberately interleaved in storage.
    meta = SimpleNamespace(num_draft_tokens=[0, 2, 3], max_spec_len=3, cu_num_draft_tokens=ids([0, 2, 5]),
                           draft_token_ids=ids([4, 5, 7, 9, 0]), target_logits_indices=ids([1, 3, 0, 6, 5]),
                           bonus_logits_indices=ids([4, 7, 2]))
    result = commit_greedy(ids([7, 4, 20, 5, 10, 0, 8, 6]), meta)
    assert result.cpu().tolist() == [[10, -1, -1, -1], [4, 5, 6, -1], [7, 8, -1, -1]]
