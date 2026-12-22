# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Expose each reordered request's original prompt length to the eager model adapter."""
import torch
from asc.runtime.launcher import torch_npu_launch_batch
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.worker.worker import NPUWorker

from qwen3_14b.kernels.sampling import greedy


class PyAscSampler(AscendSampler):

    @staticmethod
    def greedy_sample(logits):
        with torch_npu_launch_batch(synchronize=False):
            return greedy(logits.contiguous(), output_dtype=torch.int64)


class PromptLengthWorker(NPUWorker):

    def init_device(self):
        super().init_device()
        runner = self.model_runner
        runner.sampler = PyAscSampler(logprobs_mode=runner.sampler.logprobs_mode)
        self.checked_layouts = set()

    def load_model(self):
        super().load_model()
        self.get_model().request_metadata = self.request_metadata
        self.get_model().request_id = self.single_request_id
        self.get_model().consumes_only_ends = self.consumes_only_ends

    def consumes_only_ends(self, ends):
        runner = self.model_runner
        selected = getattr(runner, "logits_indices", None)
        return (not runner.use_cp and runner.input_batch.num_reqs == len(ends) and not runner.is_pooling_model
                and not runner.num_prompt_logprobs and not runner.use_aux_hidden_state_outputs
                and not runner.broadcast_pp_output and getattr(runner, "debugger", None) is None
                and selected is not None and selected.numel() == len(ends)
                and selected.tolist() == [end - 1 for end in ends])

    def single_request_id(self):
        return self.model_runner.input_batch.req_ids[0]

    def request_metadata(self, meta, positions, owners, rows):
        runner = self.model_runner
        batch = runner.input_batch
        lengths = batch.num_prompt_tokens[:owners].tolist()

        def device_values():
            return (meta.block_tables[:owners].tolist(), meta.slot_mapping[:rows].tolist(), positions[:rows].tolist())

        if runner.use_cp or batch.num_reqs != owners:
            return lengths, *device_values()
        block = batch.block_table[0]
        if (positions.data_ptr() != runner.positions.gpu.data_ptr()
                or meta.block_tables.data_ptr() != block.block_table.gpu.data_ptr()
                or meta.block_tables.stride() != block.block_table.gpu.stride()
                or meta.slot_mapping.data_ptr() != block.slot_mapping.gpu.data_ptr()
                or not meta.slot_mapping.is_contiguous() or not positions.is_contiguous()):
            return lengths, *device_values()
        width = meta.block_tables.size(1)
        values = (block.block_table.cpu[:owners, :width].tolist(), block.slot_mapping.cpu[:rows].tolist(),
                  runner.positions.cpu[:rows].tolist())
        layout = (meta.slot_mapping.dtype, positions.dtype, width)
        if layout not in self.checked_layouts:
            if values != device_values():
                raise ValueError("vLLM committed metadata differs from active device buffers")
            self.checked_layouts.add(layout)
        return lengths, *values
