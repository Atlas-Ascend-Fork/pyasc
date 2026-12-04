# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Map the released checkpoint to vLLM's aligned hyper-connection storage."""

import torch
from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForConditionalGeneration


class Qwen4CheckpointForConditionalGeneration(AscendQwen4ExpForConditionalGeneration):

    @torch.no_grad()
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        for name, module in self.named_modules():
            merged = getattr(module, "input_mix_weight_down_block_inject", None)
            if merged is None or not module.pad_size:
                continue
            sizes = [module.hc_lowrank, module.hc_count, module.pad_size]
            if list(merged.output_sizes) != sizes or merged.weight.size(0) != sum(sizes):
                raise ValueError(f"Unexpected hyper-connection storage layout at {name}")
            param = f"{name}.input_mix_weight_down_block_inject.weight"
            # Shards 0 and 1 are learned. The checkpoint has no tensor for
            # shard 2, the trailing alignment rows discarded after projection.
            merged.weight.narrow(0, sizes[0] + sizes[1], sizes[2]).zero_()
            loaded.add(f"{param}.2")
        return loaded
