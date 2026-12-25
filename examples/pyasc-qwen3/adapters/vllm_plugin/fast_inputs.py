# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fast synchronous single-device input preparation without per-step pin_memory or Triton launches."""

import numpy as np
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
# Ascend registers DeviceOperator before importing its attention backend.
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.utils import lmhead_tp_enable

from .verification_graph import VerificationGraphs


def _lmhead_tp_enabled():
    try:
        return bool(lmhead_tp_enable())
    except RuntimeError:
        return False


class FastSyncInputPrep:
    """Replace NPUModelRunner._prepare_inputs on single-device synchronous speculative runs."""

    def __init__(self, runner):
        self.runner = runner
        self.original = runner._prepare_inputs
        self.spec_cpu = None
        self.spec_np = None
        self.spec_gpu = None
        self._capture_commit = False
        self.seq_lens_cpu = None
        self.seq_lens_np = None
        self._accepted_initialized = False
        options = getattr(getattr(runner, "vllm_config", None), "additional_config", {})
        self.fast_verify = options.get("pyasc_fast_verify_inputs", False)
        self._identity = None

    def _ensure_spec_buffers(self, needed):
        if self.spec_cpu is not None and self.spec_cpu.numel() >= needed:
            return
        # Minimum 16384 int32 (64 KiB) staging buffer avoids repeated reallocations on early steps.
        size = max(needed, 16384)
        pin = bool(getattr(self.runner, "pin_memory", False))
        self.spec_cpu = torch.empty(size, dtype=torch.int32, pin_memory=pin)
        self.spec_np = self.spec_cpu.numpy()
        self.spec_gpu = torch.empty(size, dtype=torch.int32, device=self.runner.device)

    def capture_spec_buffer(self):
        # Freeze an address before dummy runs. A later reallocation disables
        # graph commit so captured pointers cannot read stale metadata.
        self._capture_commit = True
        # Packed spec metadata holds 3*R + S + 2*(S - R) = R + 3*S <= 4 * max_bucket int32 words.
        self._ensure_spec_buffers(4 * VerificationGraphs.buckets[-1])
        return self.spec_gpu

    def _ensure_seq_lens_buffer(self, size):
        if self.seq_lens_cpu is not None and self.seq_lens_cpu.numel() >= size:
            return
        pin = bool(getattr(self.runner, "pin_memory", False))
        self.seq_lens_cpu = torch.zeros(size, dtype=torch.int32, pin_memory=pin)
        self.seq_lens_np = self.seq_lens_cpu.numpy()

    def _can_use_fast_path(self):
        r = self.runner
        # vLLM 0.23 allocates num_accepted_tokens_event for every speculative
        # runner. Ascend only schedules the producer for hybrid state updates.
        if (r.use_async_scheduling or r.use_async_spec_decode or r.pcp_size > 1 or r.use_cp or r.uses_mrope
                or r.uses_xdrope_dim > 0 or r._has_gdn or r.enable_prompt_embeds or r.input_batch.req_prompt_embeds
                or r.lora_config or r.need_accepted_tokens
                or getattr(getattr(r, "model_config", None), "is_hybrid", False)
                or r.input_batch.prev_sampled_token_ids is not None or _lmhead_tp_enabled()
                or not hasattr(r, "_positions_cpu_buf") or not hasattr(r, "_positions_np_buf")
                or not torch.is_tensor(r.positions)):
            return False
        bts = getattr(r.input_batch.block_table, "block_tables", None)
        if not bts or len(bts) != 1 or bts[0].block_size != 128 or bts[0].use_hybrid_blocks:
            return False
        return True

    def __call__(self, scheduler_output, num_scheduled_tokens):
        r = self.runner
        r._pyasc_padded_to = 0
        r._pyasc_commit_meta = None
        if not self._can_use_fast_path():
            return self.original(scheduler_output, num_scheduled_tokens)

        total = scheduler_output.total_num_scheduled_tokens
        num_reqs = r.input_batch.num_reqs
        bt = r.input_batch.block_table.block_tables[0]

        # Direct H2D copy from persistent pinned CpuGpuBuffer (no per-step .clone().pin_memory()).
        bt.block_table.gpu[:num_reqs].copy_(bt.block_table.cpu[:num_reqs], non_blocking=True)

        sched_spec = scheduler_output.scheduled_spec_decode_tokens
        if not sched_spec:
            num_valid_tokens = num_scheduled_tokens
        else:
            num_draft_tokens = np.fromiter(
                (len(sched_spec.get(req_id, ())) for req_id in r.input_batch.req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            num_valid_tokens = num_scheduled_tokens - num_draft_tokens
        attn_state = r._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)
        with_prefill = attn_state not in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        r.with_prefill = with_prefill
        # Scheduled requests have at least one row. Plain decode needs
        # neither a repeated owner vector nor a logits index H2D transfer.
        single = (self.fast_verify and not sched_spec and attn_state == AscendAttentionState.DecodeOnly
                  and total == num_reqs and np.all(num_scheduled_tokens == 1))
        owners = r.arange_np[:num_reqs]
        req_indices = owners if single else np.repeat(owners, num_scheduled_tokens)

        if single:
            r.query_pos.np[:total].fill(0)
            cu_num_tokens = owners + 1
        else:
            cu_num_tokens = r._get_cumsum_and_arange(num_scheduled_tokens, r.query_pos.np)
        positions_np = r._positions_np_buf[:total]
        np.add(
            r.input_batch.num_computed_tokens_cpu[req_indices],
            r.query_pos.np[:total],
            out=positions_np,
        )
        r._compute_prev_positions(num_reqs)
        r.query_lens = torch.from_numpy(num_scheduled_tokens)

        # Pad decode/verify steps to the verifier graph bucket on CPU so
        # VerificationGraphs can alias runner buffers with zero D2D copies.
        pad_to = total
        if not with_prefill and total <= VerificationGraphs.buckets[-1]:
            bucket = next((b for b in VerificationGraphs.buckets if total <= b), total)
            if (bucket <= r.input_ids.gpu.shape[0] and bucket <= r.positions.shape[0]
                    and bucket <= bt.slot_mapping.gpu.shape[0]):
                pad_to = bucket

        # Populate input_ids, positions, and slot_mapping on CPU and issue async H2D copies.
        # 128 = 2**7 tokens per KV page (>> 7 = page index, & 127 = offset); slot -1 skips KV writes.
        r.input_ids.np[:total] = r.input_batch.token_ids_cpu[req_indices, positions_np]
        blk_num = bt.block_table.np[req_indices, positions_np >> 7]
        bt.slot_mapping.np[:total] = (blk_num << 7) + (positions_np & 127)
        if pad_to > total:
            r.input_ids.np[total:pad_to] = 0
            r._positions_np_buf[total:pad_to] = 0
            bt.slot_mapping.np[total:pad_to] = -1
        r.input_ids.gpu[:pad_to].copy_(r.input_ids.cpu[:pad_to], non_blocking=True)
        r.positions[:pad_to].copy_(r._positions_cpu_buf[:pad_to], non_blocking=True)
        bt.slot_mapping.gpu[:pad_to].copy_(bt.slot_mapping.cpu[:pad_to], non_blocking=True)
        if not with_prefill:
            r._pyasc_padded_to = pad_to

        # query_start_loc: fill unused tail with -1 on CPU (no .clone().pin_memory() or NPU fill_).
        r.query_start_loc.np[0] = 0
        r.query_start_loc.np[1:num_reqs + 1] = cu_num_tokens
        r.query_start_loc.np[num_reqs + 1:] = -1
        r.query_start_loc.gpu.copy_(r.query_start_loc.cpu, non_blocking=True)

        # optimistic_seq_lens_cpu, seq_lens, and discard_request_indices.
        opt_np = r.optimistic_seq_lens_cpu.numpy()
        np.add(
            r.input_batch.num_computed_tokens_cpu[:num_reqs],
            num_scheduled_tokens,
            out=opt_np[:num_reqs],
        )
        opt_np[num_reqs:] = 0
        if hasattr(r, "seq_lens") and torch.is_tensor(r.seq_lens):
            sl_len = r.seq_lens.shape[0]
            self._ensure_seq_lens_buffer(sl_len)
            self.seq_lens_np[:num_reqs] = opt_np[:num_reqs]
            self.seq_lens_np[num_reqs:sl_len] = 0
            r.seq_lens.copy_(self.seq_lens_cpu[:sl_len], non_blocking=True)

        num_tokens_np = np.fromiter(
            (r.requests[req_id].num_tokens for req_id in r.input_batch.req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        discard_mask = opt_np[:num_reqs] < num_tokens_np
        r.num_discarded_requests = np.count_nonzero(discard_mask)
        if r.num_discarded_requests:
            r.discard_request_indices.np[:r.num_discarded_requests] = np.flatnonzero(discard_mask)
        r.discard_request_mask.np[:num_reqs] = discard_mask

        if not self._accepted_initialized:
            r.num_accepted_tokens.np.fill(1)
            r.num_accepted_tokens.gpu.fill_(1)
            self._accepted_initialized = True

        # Pack spec-decode metadata (or plain logits_indices) into ONE pinned H2D copy.
        if single:
            if self._identity is None or len(self._identity) < num_reqs:
                self._identity = torch.arange(len(r.query_start_loc.np) - 1, dtype=torch.int32, device=r.device)
            logits_indices = self._identity[:num_reqs]
            spec_decode_metadata = None
        elif not sched_spec:
            spec_decode_metadata = None
            self._ensure_spec_buffers(num_reqs)
            self.spec_np[:num_reqs] = cu_num_tokens - 1
            self.spec_gpu[:num_reqs].copy_(self.spec_cpu[:num_reqs], non_blocking=True)
            logits_indices = self.spec_gpu[:num_reqs]
        else:
            req_id_to_index = r.input_batch.req_id_to_index
            num_computed = r.input_batch.num_computed_tokens_cpu
            num_prompt = r.input_batch.num_prompt_tokens
            dec_draft_np = r.num_decode_draft_tokens.np
            # Sentinel -1 marks requests still in prefill (excluded from decode draft counts).
            dec_draft_np.fill(-1)
            for req_id, draft_ids in sched_spec.items():
                req_idx = req_id_to_index[req_id]
                if num_computed[req_idx] >= num_prompt[req_idx]:
                    dec_draft_np[req_idx] = len(draft_ids)

            num_sampled_tokens = num_draft_tokens + 1
            dense = ((self.fast_verify or self._capture_commit) and not with_prefill
                     and np.array_equal(num_sampled_tokens, num_scheduled_tokens))
            if self.fast_verify and dense:
                cu_num_sampled_np = cu_num_tokens
                logits_indices_np = r.arange_np[:total]
            else:
                cu_num_sampled_np = r._get_cumsum_and_arange(num_sampled_tokens, r._arange_scratch,
                                                             cumsum_dtype=np.int32)
                logits_indices_np = np.repeat(cu_num_tokens - num_sampled_tokens, num_sampled_tokens)
                logits_indices_np += r._arange_scratch[:len(logits_indices_np)]
            total_sampled = len(logits_indices_np)
            bonus_logits_indices_np = cu_num_sampled_np - 1
            # Exactly one bonus row per request, including zero-length drafts.
            # Draft j from owner i maps to sampled row j+i, even in mixed prefill.
            cu_num_draft_np = bonus_logits_indices_np - owners
            total_draft = total_sampled - num_reqs
            target_logits_indices_np = np.repeat(owners, num_draft_tokens)
            target_logits_indices_np += r.arange_np[:total_draft]
            draft_token_ids_np = r.input_ids.np[logits_indices_np[target_logits_indices_np + 1]]

            o1 = num_reqs
            o2 = o1 + num_reqs
            o3 = o2 + num_reqs
            o4 = o3 + total_sampled
            o5 = o4 + total_draft
            end = o5 + total_draft
            self._ensure_spec_buffers(end)
            buf_np = self.spec_np
            buf_np[0:o1] = cu_num_draft_np
            buf_np[o1:o2] = cu_num_sampled_np
            buf_np[o2:o3] = bonus_logits_indices_np
            buf_np[o3:o4] = logits_indices_np
            buf_np[o4:o5] = target_logits_indices_np
            buf_np[o5:end] = draft_token_ids_np
            self.spec_gpu[:end].copy_(self.spec_cpu[:end], non_blocking=True)

            cu_num_draft_gpu = self.spec_gpu[0:o1]
            cu_num_sampled_gpu = self.spec_gpu[o1:o2]
            bonus_logits_indices_gpu = self.spec_gpu[o2:o3]
            logits_indices = self.spec_gpu[o3:o4]
            target_logits_indices_gpu = self.spec_gpu[o4:o5]
            draft_token_ids_gpu = self.spec_gpu[o5:end]

            spec_decode_metadata = SpecDecodeMetadata(
                draft_token_ids=draft_token_ids_gpu,
                num_draft_tokens=num_draft_tokens.tolist(),
                cu_num_draft_tokens=cu_num_draft_gpu,
                cu_num_sampled_tokens=cu_num_sampled_gpu,
                target_logits_indices=target_logits_indices_gpu,
                bonus_logits_indices=bonus_logits_indices_gpu,
                logits_indices=logits_indices,
            )

            if self._capture_commit and dense and total_sampled == total:
                r._pyasc_commit_meta = spec_decode_metadata

        r.logits_indices = logits_indices
        return logits_indices, spec_decode_metadata, total
