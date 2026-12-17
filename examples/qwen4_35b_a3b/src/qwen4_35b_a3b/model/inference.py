# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Greedy BF16 text prefill and cached batched decoding for Qwen4."""

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from .indexer import visible_keys


@torch.inference_mode()
def generate_tokens(model, inputs, steps, *, stop_at_eos=True, output_logits=False, on_token=None):
    text = model.model.language_model
    media = None
    if any(inputs.get(key) is not None for key in ("pixel_values", "pixel_values_videos", "mm_encoder_outputs")):
        from .multimodal import generate_media, prepare_media

        media = prepare_media(model, inputs, steps, return_ple_ids=True)
        if media is None:
            return generate_media(model, inputs, steps, stop_at_eos, output_logits, on_token)
    tokens = inputs["input_ids"]
    batch, width = tokens.shape
    mask = inputs.get("attention_mask")
    cache = DynamicCache(config=text.config)
    cache.pyasc_owned_states = getattr(text, "pyasc_text_rope", None) is not None
    all_keys_fit = width + steps - 1 <= text.config.indexer_budget
    capacity = width + steps - 1
    left_padding = None
    layout = None
    bounded = (cache.pyasc_owned_states and tokens.dtype == torch.int64 and 0 < capacity <= len(text.pyasc_text_rope)
               and batch * capacity * 512 < 1 << 31)
    if bounded and mask is not None:
        host_mask = mask.detach().cpu()
        all_ones = bool((host_mask == 1).all())
        unpadded = bool(host_mask.all())
        if not unpadded:
            offsets = (host_mask == 0).sum(-1)
            if torch.equal(host_mask, torch.arange(width)[None] >= offsets[:, None]):
                left_padding = offsets.to(device=tokens.device, dtype=torch.int32)
            elif torch.equal(host_mask, host_mask.bool()):
                from qwen4_35b_a3b.kernels.attention.mask_layout import MaskLayout
                layout = MaskLayout(host_mask, steps, tokens.device)
            if ((left_padding is not None or layout is not None)
                    and mask.dtype not in (torch.bool, torch.int32, torch.int64)):
                mask = host_mask.to(dtype=torch.int32).to(tokens.device)
    else:
        all_ones = mask is None
        unpadded = mask is None or bool(mask.all())
    regular = bounded and (all_ones or left_padding is not None or layout is not None)
    if regular:
        from qwen4_35b_a3b.kernels.layers.token_positions import token_positions

        delta = None if media is None else media[2]
        if layout is None:
            counts, positions = token_positions(tokens, width + steps, left_padding, delta)
        else:
            from qwen4_35b_a3b.kernels.attention.mask_layout import mask_positions
            counts, positions = mask_positions(layout, delta)
            cache.pyasc_mask_layout = layout
        cache.pyasc_kv_capacity = capacity
        cache.pyasc_left_padding = left_padding
        if not all_keys_fit:
            cache.pyasc_index_buffers = {}
            cache.pyasc_index_padding = offsets.tolist() if left_padding is not None else None
    else:
        valid = F.pad(torch.ones_like(tokens) if mask is None else mask.long(), (0, steps), value=1)
        counts = F.pad(valid.cumsum(-1), (1, 0))
        positions = (counts[:, 1:] - 1).masked_fill(valid == 0, 0)
        if media is not None:
            positions = positions + media[2]
    cache.pyasc_track_selection = regular and not all_keys_fit
    prefill_mask = mask if width > 1 and not unpadded else None
    cache.pyasc_sparse_unpadded = unpadded and not all_keys_fit
    eos = model.generation_config.eos_token_id
    eos_values = tuple(eos if isinstance(eos, (tuple, list)) else (eos, )) if stop_at_eos and eos is not None else ()
    pad = model.generation_config.pad_token_id
    if pad is None and eos_values:
        pad = eos_values[0]
    rope = getattr(text, "pyasc_text_rope", None)
    if rope is not None:
        history = tokens.new_empty((batch, steps))
        finished = tokens.new_empty((batch, )) if eos_values else None
        ended = [False] * batch
    else:
        eos_ids = tokens.new_tensor(eos_values) if eos_values else None
        finished = torch.zeros(batch, dtype=torch.bool, device=tokens.device)
    chunk_width = min(width, 4096) if regular and capacity > 16384 else width
    fused_input = (rope is not None and tokens.dtype == torch.int64 and width + steps - 1 <= len(rope)
                   and batch * chunk_width <= (1 << 31) // 8192 and text.config.eos_token_id is not None)
    if fused_input:
        from qwen4_35b_a3b.kernels.layers.text_input import apply_decoder_layers, last_hidden, text_forward
    generated, logits = [], []
    start, prompt = 0, tokens
    chunks = (width + chunk_width - 1) // chunk_width
    for iteration in range(steps + chunks - 1 if steps else 0):
        step = max(0, iteration - chunks + 1)
        end = width + step if iteration >= chunks else min(width, start + chunk_width)
        if iteration < chunks:
            tokens = prompt[:, start:end]
        cache.pyasc_window_end = end
        prefix_counts = counts[:, :end + 1]
        if all_keys_fit or (cache.pyasc_track_selection and end <= text.config.indexer_budget):
            cache.pyasc_attention_mask = None
            if tokens.size(1) != 1 or prefill_mask is not None:
                dtype = model.lm_head.weight.dtype
                if layout is not None and dtype == torch.bfloat16:
                    from qwen4_35b_a3b.kernels.attention.mask_layout import physical_mask
                    cache.pyasc_attention_mask = physical_mask(layout, tokens.size(1), end, start)[:, None]
                elif regular and dtype == torch.bfloat16 and end <= 2048:
                    from qwen4_35b_a3b.kernels.attention.qsa_mask import causal_mask
                    cache.pyasc_attention_mask = causal_mask(tokens, end, left_padding)
                else:
                    visible = visible_keys(prefix_counts, tokens.size(1))[:, None]
                    cache.pyasc_attention_mask = torch.zeros_like(visible, dtype=dtype).masked_fill_(
                        ~visible,
                        torch.finfo(dtype).min)
        block_mask = prefill_mask[:, start:end] if step == 0 and prefill_mask is not None else None
        masks = {"indexed_attention": prefix_counts, "linear_attention": block_mask}
        step_positions = positions[:, start:end]
        if media is not None and step == 0:
            hidden, angles, _, ple_ids = media
            hidden = apply_decoder_layers(text, hidden[:, start:end], tuple(a[:, start:end] for a in angles),
                                          ple_ids[:, start:end], masks, cache)
            if end == width:
                media = None
        elif fused_input:
            hidden = text_forward(text, tokens, step_positions, masks, cache)
        else:
            hidden = text(input_ids=tokens, position_ids=step_positions, attention_mask=masks, cache=cache,
                          use_cache=True).last_hidden_state
        if end < width:
            start = end
            continue
        scores = model.lm_head(last_hidden(hidden) if fused_input else hidden[:, -1:])[:, 0]
        if output_logits:
            logits.append(scores.cpu().float())
        if rope is not None:
            from qwen4_35b_a3b.kernels.sampling.greedy import greedy_tokens
            next_id = greedy_tokens(scores, history, step, finished, eos_values, 0 if pad is None else pad)
            if on_token is not None or eos_values:
                ids = next_id.tolist()
                if on_token is not None:
                    on_token(ids)
                if eos_values:
                    ended = [done or token in eos_values for done, token in zip(ended, ids)]
                    if all(ended):
                        break
        else:
            next_id = scores.argmax(-1)
            if eos_ids is not None:
                next_id = torch.where(finished, pad, next_id)
                finished |= (next_id[:, None] == eos_ids).any(-1)
            generated.append(next_id)
            if on_token is not None:
                on_token(next_id.tolist())
            if eos_ids is not None and bool(finished.all()):
                break
        start = end
        tokens = next_id[:, None]
    if rope is not None:
        return history[:, :step + 1] if steps else history, logits
    return torch.stack(generated, dim=1), logits
