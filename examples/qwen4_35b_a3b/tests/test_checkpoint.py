# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen4_35b_a3b.model.checkpoint import _load_ngram_table


def test_ngram_table_uses_numeric_shard_order(tmp_path):
    path = str(tmp_path / "shards.safetensors")
    pieces = [torch.full((i + 1, 8), i, dtype=torch.bfloat16) for i in range(12)]
    save_file({f"shard_{i}": part for i, part in enumerate(pieces)}, path)
    with safe_open(path, framework="pt") as shard:
        parts = {int(key.split("_")[1]): shard.get_slice(key) for key in shard.keys()}
        torch.testing.assert_close(_load_ngram_table(parts, 12, "cpu"), torch.cat(pieces), rtol=0, atol=0)
        del parts[2]
        with pytest.raises(ValueError, match="Incomplete"):
            _load_ngram_table(parts, 12, "cpu")
