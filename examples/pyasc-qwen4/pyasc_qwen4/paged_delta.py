# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 DeltaNet over vLLM's packed requests and engine-owned state slots."""

import torch

from .causal_conv import convolve_history
from .delta_gates import delta_gates
from .deltanet import chunk_prefill, recurrence


def run_requests(mixed, g, beta, weights, output, conv_cache, ssm_cache, starts, slots, has_state, *, decode=False,
                 checkpoints=None):
    """Each checkpoint is (offset inside this request, destination cache slot)."""
    if (conv_cache.shape[1] < 3 or conv_cache.shape[2] != 8192 or ssm_cache.shape[1:] != (32, 128, 128)
            or mixed.shape[-1] != 8192 or weights.shape != (4, 8192)):
        raise ValueError("Unexpected Qwen4 convolution or recurrent state geometry")
    if len(starts) != len(slots) + 1 or len(has_state) != len(slots) or starts[0] != 0 or starts[-1] != len(mixed):
        raise ValueError("DeltaNet request offsets must cover exactly the live packed tokens")
    for row, (lo, hi, slot, warm) in enumerate(zip(starts, starts[1:], slots, has_state)):
        length = hi - lo
        if length == 0:
            continue
        if length < 0 or (decode and length != 1) or slot <= 0 or slot >= len(ssm_cache):
            raise ValueError("Invalid live DeltaNet request span or state slot")
        raw = mixed[lo:hi]
        history = conv_cache[slot, :3] if warm else raw.new_zeros((3, raw.size(-1)))
        window = torch.cat((history, raw))
        convolved = convolve_history(window[None], weights, length)
        q, k, v = (t.reshape(1, length, -1, 128) for t in convolved.split((2048, 2048, 4096), -1))
        # The physical state page is [H,V,K], while both independent kernels consume [B,H,K,V].
        state = ssm_cache[slot].transpose(-1, -2).unsqueeze(0).float().contiguous() if warm else None
        offset, target = checkpoints[row] if checkpoints is not None else (0, 0)
        if offset and not (0 < offset <= length and 0 < target < len(ssm_cache)):
            raise ValueError("Invalid DeltaNet checkpoint offset or page")
        ends = [offset, length] if 0 < offset < length else [length]
        begin = 0
        for end in ends:
            rule = recurrence if end - begin == 1 and state is not None else chunk_prefill
            y, state = rule(q[:, begin:end], k[:, begin:end], v[:, begin:end], g[None, lo + begin:lo + end],
                            beta[None, lo + begin:lo + end], state)
            output[lo + begin:lo + end].copy_(y[0])
            if end == offset:
                # Cold continuation and a later cache hit must see the same precision.
                state = state.to(ssm_cache.dtype).float()
                ssm_cache[target].copy_(state[0].transpose(-1, -2))
                conv_cache[target, :3].copy_(window[end:end + 3])
            begin = end
        ssm_cache[slot].copy_(state[0].transpose(-1, -2))
        conv_cache[slot, :3].copy_(window[-3:])


def paged_delta_core(self, mixed_qkv, b, a, core_attn_out):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start

    metadata = get_forward_context().attn_metadata
    if metadata is None or self.prefix not in metadata:
        return
    meta = metadata[self.prefix]
    if meta.num_spec_decodes:
        return self.pyasc_original_core(mixed_qkv, b, a, core_attn_out)
    wait_for_kv_layer_from_connector(self.prefix)
    record_attention_compute_start()
    run_layer(self, meta, mixed_qkv, b, a, core_attn_out)
    maybe_save_kv_layer_to_connector(self.prefix, [])


def run_layer(self, meta, mixed_qkv, b, a, core_attn_out):
    from vllm_ascend.attention.gdn import _get_packed_conv_weights

    live, dec = meta.num_actual_tokens, meta.num_decode_tokens
    weights = _get_packed_conv_weights(self)
    conv, state = self.kv_cache[:2]
    g, beta = delta_gates(a[:live], b[:live], self.dt_bias.float(), -self.A_log.float().exp())
    if dec:
        n = meta.num_decodes
        slots = meta.non_spec_state_indices_tensor[:n].reshape(n, -1)[:, 0].tolist()
        # Ascend supplies a leading zero followed by each request's live token count.
        lengths = meta.non_spec_decode_metadata.actual_seq_lengths[:n + 1]
        starts = lengths.cumsum(0).tolist()
        run_requests(mixed_qkv[:dec], g[:dec], beta[:dec], weights, core_attn_out[:dec], conv, state, starts, slots,
                     [True] * n, decode=True)
    if meta.num_prefills:
        starts = meta.prefill_query_start_loc.tolist()
        slots = meta.prefill_state_indices.reshape(-1).tolist()
        warm = meta.prefill_has_initial_state.reshape(-1).tolist()
        checkpoints = None
        if meta.checkpoint is not None:
            checkpoints = list(zip(meta.checkpoint.checkpoint_offsets.tolist(), meta.checkpoint.state_indices.tolist()))
        run_requests(mixed_qkv[dec:live], g[dec:], beta[dec:], weights, core_attn_out[dec:live], conv, state, starts,
                     slots, warm, checkpoints=checkpoints)
