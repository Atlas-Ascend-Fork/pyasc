# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Load the sharded Qwen4 checkpoint within the host memory budget of one NPU."""

from contextlib import ExitStack

import torch
from safetensors import safe_open
from transformers import Qwen4MoeForConditionalGeneration


def _load_ngram_table(parts, expected_parts, device):
    if sorted(parts) != list(range(expected_parts)):
        raise ValueError("Incomplete Qwen4 n-gram table")
    shapes = [parts[i].get_shape() for i in range(expected_parts)]
    width = shapes[0][1]
    if any(len(shape) != 2 or shape[1] != width for shape in shapes):
        raise ValueError("Inconsistent n-gram embedding shapes")
    table = torch.empty((sum(s[0] for s in shapes), width), dtype=torch.bfloat16, device=device)
    offset = 0
    for i, (rows, _) in enumerate(shapes):
        part = parts[i]
        if part.get_dtype() != "BF16":
            raise ValueError("Expected BF16 n-gram weights")
        # pread materializes the backing tensor even for a slice. Read each part
        # only once, then limit each H2D transfer to 16 MiB.
        chunk_rows = max(1, (16 << 20) // (width * table.element_size()))
        cpu_part = part[...]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            table[offset + start:offset + end].copy_(cpu_part[start:end])
        del cpu_part
        offset += rows
    return table


class Qwen4OnNPU(Qwen4MoeForConditionalGeneration):

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        # Preserve the official loader for every other parameter and its completeness checks.
        # Give it one finished n-gram tensor instead of materializing all 128 CPU parts.
        if state_dict is not None or not checkpoint_files:
            raise ValueError("Expected a local sharded Qwen4 safetensors checkpoint")
        parts, tensors = {}, {}
        table_name = None
        with ExitStack() as stack:
            for path in checkpoint_files:
                # H2D transfers from private file mappings can retain a host page per
                # checkpoint page. pread gives each transfer a bounded, releasable buffer.
                shard = stack.enter_context(safe_open(path, framework="pt", device="cpu", backend="pread"))
                for name in shard.keys():
                    src = shard.get_slice(name)
                    if ".ngram_embedding.shard_" in name:
                        base, suffix = name.rsplit(".shard_", 1)
                        idx = int(suffix.removesuffix(".weight"))
                        if idx in parts or (table_name is not None and table_name != base + ".weight"):
                            raise ValueError(f"Unexpected n-gram tensor {name}")
                        table_name = base + ".weight"
                        parts[idx] = src
                    else:
                        tensors[name] = src
            table = _load_ngram_table(parts, model.config.text_config.split_ngram_parts, "npu:0")
            tensors[table_name] = table
            # The allocator warmup must only reserve space for weights still to be placed.
            pending = [
                key for key in (model.state_dict() if expected_keys is None else expected_keys) if key != table_name
            ]
            return Qwen4MoeForConditionalGeneration._load_pretrained_model(model, tensors, checkpoint_files,
                                                                           load_config, pending)


def load_checkpoint(path):
    """Load and validate the local BF16 checkpoint on the single visible NPU."""
    import os

    from asc.runtime import config

    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    model, info = Qwen4OnNPU.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "npu:0"},
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    for field in ("missing_keys", "mismatched_keys", "conversion_errors", "error_msgs"):
        if info.get(field):
            raise RuntimeError(f"Incomplete checkpoint load ({field}): {info[field]}")
    return model.eval()
