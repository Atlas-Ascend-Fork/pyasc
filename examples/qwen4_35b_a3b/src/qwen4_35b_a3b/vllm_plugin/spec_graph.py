# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream-private fixed-address replay for single-card uniform MTP batches."""

from copy import copy

import torch
from vllm.forward_context import get_forward_context

from qwen4_35b_a3b.kernels.runtime.decode_graph import _capture_lock, _capture_stream, retain_cube_buffers

from .paged_qsa import AttentionPages, step_tensors


def _bindings(metadata, batch, width, draft):
    # Cache owners can share a builder. Bind by owner, never by transient
    # data pointers or by an assumed common state-slot permutation.
    staged = dict(metadata)
    sources, targets, owners = [], [], {}
    for name, meta in metadata.items():
        if id(meta) in owners:
            staged[name] = owners[id(meta)]
            continue
        if isinstance(meta, AttentionPages):
            fields = ("block_table", "seq_lens")
        elif not draft and hasattr(meta, "spec_state_indices_tensor"):
            if (meta.num_spec_decodes != batch or meta.num_decodes or meta.num_prefills
                    or meta.num_spec_decode_tokens != batch * width):
                return None
            fields = ("spec_state_indices_tensor", "spec_query_start_loc", "num_accepted_tokens")
        else:
            continue
        static = copy(meta)
        staged[name] = owners[id(meta)] = static
        for field in fields:
            source = getattr(meta, field)
            count = batch + int(field == "spec_query_start_loc")
            fixed = source.new_zeros(source[:count].shape)
            setattr(static, field, fixed)
            targets.append(fixed)
            sources.append((name, field, count))
    return staged, sources, targets


def replay(owner, run, inputs, batch, width, limit, *, draft=False):
    """Return None for unsupported batches. Neither warmup nor capture touches a live page."""
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    caller = torch.npu.current_stream(inputs[1].device)
    key = (caller.stream_id, batch, width, limit, tuple((x.shape, x.dtype) if x is not None else None for x in inputs))
    entries = getattr(owner, "pyasc_verify_graphs", None)
    if entries is None:
        entries = owner.pyasc_verify_graphs = {}
    entry = entries.get(key)
    if entry is None:
        bindings = _bindings(metadata, batch, width, draft)
        if bindings is None:
            return None
        staged, sources, targets = bindings
        fixed = tuple(x.new_zeros(x.shape) if x is not None else None for x in inputs)

        def forward():
            # Rotary tables and length vectors must be produced inside the
            # graph. Never reuse a warmup tensor from the step-local cache.
            local = {"uniform": (batch, width, limit)}
            if not draft:
                local["reduction_groups"] = ((0, batch * width, 1), )
                local["group_small"] = True
            token = step_tensors.set(local)
            try:
                return run(*fixed)
            finally:
                step_tensors.reset(token)

        # Zero state indices suppress GDN and PLE writes. Zero sequence lengths
        # suppress both KV writes and speculative raw/compressed index updates.
        with _capture_lock:
            stream = _capture_stream(inputs[1].device)
            stream.wait_stream(caller)
            ctx.attn_metadata = staged
            try:
                with torch.npu.stream(stream):
                    forward()
                graph = torch.npu.NPUGraph()
                with retain_cube_buffers() as buffers, torch.npu.graph(graph, stream=stream,
                                                                       capture_error_mode="thread_local"):
                    output = forward()
            finally:
                ctx.attn_metadata = metadata
                caller.wait_stream(stream)
        entry = entries[key] = graph, fixed, sources, targets, output, buffers
    graph, fixed, sources, targets, output, _ = entry
    for target, value in zip(fixed, inputs, strict=True):
        if target is not None:
            target.copy_(value)
    for target, (name, field, count) in zip(targets, sources, strict=True):
        target.copy_(getattr(metadata[name], field)[:count])
    graph.replay()
    return output


def _limit(upper):
    return 2048 if upper <= 2048 else (8192 if upper <= 8192 else 16384)


def target_graph(text, run, inputs, spans):
    batch = len(spans)
    rows = inputs[1].size(-1)
    if not batch or rows > 64 or rows % batch or rows // batch not in (2, 3, 4):
        return None
    width = rows // batch
    if any(hi - lo != width or not start for lo, hi, start in spans):
        return None
    metadata = get_forward_context().attn_metadata
    if not metadata:
        return None
    state = metadata[text.pyasc_spec_prefix]
    if (state.num_spec_decodes != batch or state.num_prefills or state.num_decodes
            or state.num_spec_decode_tokens != rows):
        return None
    upper = max(start for _, _, start in spans) + width
    if upper > 16384 or state.spec_state_indices_tensor.size(1) != width:
        return None
    return replay(text, run, inputs, batch, width, _limit(upper))


def draft_graph(draft, run, inputs):
    metadata = get_forward_context().attn_metadata
    if not metadata:
        return None
    layer = draft.layers[0].self_attn
    pages = metadata[layer.layer_name]
    rows = inputs[1].size(-1)
    batch = pages.num_reqs
    width = pages.max_query_len
    if (not batch or width not in (1, 2, 3, 4) or batch * width != rows or rows > 64 or rows != pages.num_actual_tokens
            or not 0 < pages.max_seq_len <= 16384):
        return None
    # The first draft must materialize its group IDs if any following
    # iteration can need the sparse path. Preserve compact/skip semantics.
    if pages.max_seq_len >= 2046 and draft.pyasc_share_index:
        return None
    limit = _limit(pages.max_seq_len)
    return replay(draft, run, inputs, batch, width, limit, draft=True)
