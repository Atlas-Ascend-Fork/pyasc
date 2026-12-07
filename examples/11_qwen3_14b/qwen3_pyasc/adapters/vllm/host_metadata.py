# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reuse the vLLM 0.18 host tables that supplied the current device views."""
from functools import wraps

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

logger = init_logger('vllm.qwen3_pyasc')


def install_host_metadata(runner):
    forward = runner._model_forward
    checked_layouts = set()

    @wraps(forward)
    def invoke(num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
               **kwargs):
        model = runner.get_model()
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(model.names[0]) if isinstance(metadata, dict) else None
        batch = runner.input_batch
        host = None
        sample_only_rows = 0
        if meta is not None and positions is not None and batch.num_reqs and not runner.use_cp:
            block = batch.block_table[0]
            rows = meta.num_actual_tokens
            owners = len(meta.seq_lens_list)
            if (0 < rows <= positions.numel() and owners == batch.num_reqs
                    and positions.data_ptr() == runner.positions.gpu.data_ptr()
                    and meta.block_tables.data_ptr() == block.block_table.gpu.data_ptr()
                    and meta.slot_mapping.data_ptr() == block.slot_mapping.gpu.data_ptr()
                    and meta.block_tables.stride() == block.block_table.gpu.stride()
                    and meta.slot_mapping.is_contiguous() and positions.is_contiguous()):
                # The worker has already committed these buffers on its stream.
                # Capture only the live rows while the host owns this step.
                width = meta.block_tables.size(1)
                table = block.block_table.cpu[:owners, :width].tolist()
                slots = block.slot_mapping.cpu[:rows].tolist()
                pos = runner.positions.cpu[:rows].tolist()
                layout = (meta.slot_mapping.dtype, positions.dtype, width)
                if layout not in checked_layouts:
                    if (table != meta.block_tables[:owners].tolist() or slots != meta.slot_mapping[:rows].tolist()
                            or pos != positions[:rows].tolist()):
                        raise ValueError('vLLM committed metadata differs from its active device buffers')
                    checked_layouts.add(layout)
                    logger.info('Verified committed worker page, slot and position buffers, width=%d', width)
                host = (table, slots, pos)
                # vLLM 0.18 consumes only hidden_states[logits_indices] in
                # this generation branch. Pooling and prompt logprobs consume more rows.
                sampled = getattr(runner, 'logits_indices', None)
                if (owners == 1 and rows >= 512 and rows % 128 == 0 and rows == num_tokens_padded
                        and not runner.is_pooling_model and not runner.num_prompt_logprobs
                        and not runner.use_aux_hidden_state_outputs and not runner.broadcast_pp_output
                        and getattr(runner, 'debugger', None) is None and sampled is not None and sampled.numel() == 1
                        and sampled.item() == rows - 1):
                    sample_only_rows = rows
        model.worker_host_metadata = host
        model.worker_sample_only_rows = sample_only_rows
        try:
            return forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        finally:
            model.worker_host_metadata = None
            model.worker_sample_only_rows = 0

    runner._model_forward = invoke
