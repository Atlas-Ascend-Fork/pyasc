# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify FastSyncInputPrep matches upstream input/spec-decode metadata exactly."""

from types import SimpleNamespace

import numpy as np
import torch

from adapters.vllm_plugin.fast_inputs import FastSyncInputPrep
from vllm_ascend.attention.attention_v1 import AscendAttentionState


class _FakeCpuGpuBuffer:

    def __init__(self, shape, dtype):
        self.cpu = torch.zeros(shape, dtype=dtype)
        self.gpu = torch.zeros(shape, dtype=dtype)
        self.np = self.cpu.numpy()


def _make_runner(max_reqs=8, max_tokens=256, max_blocks=16, max_model_len=2048):
    bt0 = SimpleNamespace(
        block_size=128,
        use_hybrid_blocks=False,
        block_table=_FakeCpuGpuBuffer((max_reqs, max_blocks), torch.int32),
        slot_mapping=_FakeCpuGpuBuffer((max_tokens, ), torch.int32),
    )
    token_ids_cpu = np.arange(max_reqs * max_model_len, dtype=np.int32).reshape(max_reqs, max_model_len)
    input_batch = SimpleNamespace(
        num_reqs=0,
        req_ids=[],
        req_id_to_index={},
        req_prompt_embeds={},
        prev_sampled_token_ids=None,
        block_table=SimpleNamespace(block_tables=[bt0]),
        num_computed_tokens_cpu=np.zeros(max_reqs, dtype=np.int32),
        num_prompt_tokens=np.zeros(max_reqs, dtype=np.int32),
        token_ids_cpu=token_ids_cpu,
    )
    pos_cpu = torch.zeros(max_tokens, dtype=torch.int64)

    def _get_cumsum_and_arange(arr, arange_buf, cumsum_dtype=np.int32):
        cu = np.cumsum(arr, dtype=cumsum_dtype)
        off = 0
        for count in arr:
            arange_buf[off:off + count] = np.arange(count, dtype=arange_buf.dtype)
            off += count
        return cu

    def _build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens):
        if np.all(input_batch.num_computed_tokens_cpu[:num_reqs] == 0):
            return AscendAttentionState.PrefillNoCache
        if np.all(num_scheduled_tokens == 1):
            return AscendAttentionState.DecodeOnly
        if np.all(num_valid_tokens == 1):
            return AscendAttentionState.SpecDecoding
        return AscendAttentionState.ChunkedPrefill

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        pin_memory=False,
        use_async_scheduling=False,
        use_async_spec_decode=False,
        pcp_size=1,
        use_cp=False,
        uses_mrope=False,
        uses_xdrope_dim=0,
        _has_gdn=False,
        enable_prompt_embeds=False,
        lora_config=None,
        need_accepted_tokens=False,
        num_accepted_tokens_event=None,
        input_batch=input_batch,
        requests={},
        arange_np=np.arange(max_tokens, dtype=np.int32),
        _arange_scratch=np.zeros(max_tokens, dtype=np.int32),
        input_ids=_FakeCpuGpuBuffer((max_tokens, ), torch.int32),
        positions=torch.zeros(max_tokens, dtype=torch.int64),
        _positions_cpu_buf=pos_cpu,
        _positions_np_buf=pos_cpu.numpy(),
        query_pos=_FakeCpuGpuBuffer((max_tokens, ), torch.int32),
        query_start_loc=_FakeCpuGpuBuffer((max_reqs + 1, ), torch.int32),
        optimistic_seq_lens_cpu=torch.zeros(max_reqs, dtype=torch.int32),
        seq_lens=torch.zeros(max_reqs, dtype=torch.int32),
        discard_request_indices=_FakeCpuGpuBuffer((max_reqs, ), torch.int64),
        discard_request_mask=_FakeCpuGpuBuffer((max_reqs, ), torch.bool),
        num_accepted_tokens=_FakeCpuGpuBuffer((max_reqs, ), torch.int32),
        num_decode_draft_tokens=_FakeCpuGpuBuffer((max_reqs, ), torch.int32),
        _get_cumsum_and_arange=_get_cumsum_and_arange,
        _build_attn_state=_build_attn_state,
        _compute_prev_positions=lambda n: None,
        _prepare_inputs=lambda sched, nst: ("fallback", None, 0),
    )
    return runner, bt0


def test_idle_spec_event_allows_dense_qwen_but_not_hybrid_updates():
    runner, _ = _make_runner()
    runner.num_accepted_tokens_event = object()
    runner.model_config = SimpleNamespace(is_hybrid=False)
    prep = FastSyncInputPrep(runner)
    assert prep._can_use_fast_path()
    runner.need_accepted_tokens = True
    assert not prep._can_use_fast_path()
    runner.need_accepted_tokens = False
    runner.model_config.is_hybrid = True
    assert not prep._can_use_fast_path()


def test_fast_sync_input_prep_spec_decode_and_padding():
    runner, bt0 = _make_runner()
    prep = FastSyncInputPrep(runner)

    packed = prep.capture_spec_buffer()

    # 3 requests: req0 (pos 130, 3 drafts -> 4 tok), req1 (pos 260, 0 drafts -> 1 tok), req2 (pos 385, 2 drafts -> 3 tok)
    # Total = 8 tokens; next bucket is 8 -> also test 7 tokens (bucket 8) for tail padding!
    bt0.block_table.np[0, :4] = [10, 11, 12, 13]
    bt0.block_table.np[1, :4] = [20, 21, 22, 23]
    bt0.block_table.np[2, :4] = [30, 31, 32, 33]
    runner.input_batch.num_reqs = 3
    runner.input_batch.req_ids = ["r0", "r1", "r2"]
    runner.input_batch.req_id_to_index = {"r0": 0, "r1": 1, "r2": 2}
    runner.input_batch.num_computed_tokens_cpu[:3] = [130, 260, 385]
    runner.input_batch.num_prompt_tokens[:3] = [100, 200, 300]
    runner.requests = {
        "r0": SimpleNamespace(num_tokens=134),
        "r1": SimpleNamespace(num_tokens=261),
        "r2": SimpleNamespace(num_tokens=387),
    }
    sched = SimpleNamespace(
        total_num_scheduled_tokens=7,
        num_scheduled_tokens={"r0": 4, "r1": 1, "r2": 2},
        scheduled_spec_decode_tokens={"r0": [1, 2, 3], "r2": [4]},
    )
    nst = np.array([4, 1, 2], dtype=np.int32)

    logits_indices, spec_meta, total = prep(sched, nst)
    assert total == 7
    assert runner._pyasc_padded_to == 8
    assert not runner.with_prefill
    assert runner.positions[:8].tolist() == [130, 131, 132, 133, 260, 385, 386, 0]
    # slot = block * 128 + offset: pos 130 -> blk 1 (11)*128 + 2 = 1410; pos 260 -> blk 2 (22)*128 + 4 = 2820; pos 385 -> blk 3 (33)*128 + 1 = 4225
    assert bt0.slot_mapping.gpu[:8].tolist() == [1410, 1411, 1412, 1413, 2820, 4225, 4226, -1]
    assert runner.input_ids.gpu[7].item() == 0
    assert runner.query_start_loc.gpu[:5].tolist() == [0, 4, 5, 7, -1]
    assert runner.seq_lens[:4].tolist() == [134, 261, 387, 0]
    assert runner.num_discarded_requests == 0

    assert spec_meta is not None
    assert runner._pyasc_commit_meta is spec_meta
    assert packed.data_ptr() == spec_meta.cu_num_draft_tokens.data_ptr()
    assert spec_meta.num_draft_tokens == [3, 0, 1]
    assert spec_meta.cu_num_draft_tokens.tolist() == [3, 3, 4]
    assert spec_meta.cu_num_sampled_tokens.tolist() == [4, 5, 7]
    assert spec_meta.bonus_logits_indices.tolist() == [3, 4, 6]
    assert spec_meta.logits_indices.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert spec_meta.target_logits_indices.tolist() == [0, 1, 2, 5]
    expected_drafts = runner.input_ids.gpu[logits_indices][spec_meta.target_logits_indices + 1]
    assert torch.equal(spec_meta.draft_token_ids, expected_drafts)
    assert runner.num_decode_draft_tokens.np[:4].tolist() == [3, -1, 1, -1]
    runner.pcp_size = 2
    assert prep(sched, nst) == ("fallback", None, 0)
    assert runner._pyasc_commit_meta is None


def test_fast_sync_input_prep_chunked_prefill_and_fallback():
    runner, bt0 = _make_runner()
    prep = FastSyncInputPrep(runner)

    bt0.block_table.np[0, :2] = [5, 6]
    runner.input_batch.num_reqs = 1
    runner.input_batch.req_ids = ["p0"]
    runner.input_batch.req_id_to_index = {"p0": 0}
    runner.input_batch.num_computed_tokens_cpu[:1] = [0]
    runner.input_batch.num_prompt_tokens[:1] = [200]
    runner.requests = {"p0": SimpleNamespace(num_tokens=200)}
    sched = SimpleNamespace(
        total_num_scheduled_tokens=128,
        num_scheduled_tokens={"p0": 128},
        scheduled_spec_decode_tokens={},
    )
    nst = np.array([128], dtype=np.int32)

    logits_indices, spec_meta, total = prep(sched, nst)
    assert total == 128
    assert runner.with_prefill
    assert runner._pyasc_padded_to == 0
    assert spec_meta is None
    assert logits_indices.tolist() == [127]
    assert runner.num_discarded_requests == 1
    assert runner.discard_request_indices.np[0] == 0

    # Unsupported flag triggers original fallback cleanly.
    runner.pcp_size = 2
    assert prep(sched, nst) == ("fallback", None, 0)
