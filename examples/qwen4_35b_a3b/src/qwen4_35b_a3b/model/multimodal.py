# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run Qwen4's multimodal generation protocol with the installed NPU layers."""

from itertools import groupby
from typing import NamedTuple

import torch


class Span(NamedTuple):
    batch: int
    first: int
    count: int
    kind: int
    position: int
    height: int
    width: int
    source: int


def media_spans(token_types, masks, image_grids, video_grids, merge_size):
    # Timestamps split videos into consecutive single-frame spatial grids.
    grids = {1: iter(image_grids), 2: iter((1, h, w) for t, h, w in video_grids for _ in range(t))}
    consumed = {1: 0, 2: 0}
    spans, deltas = [], []
    for batch, (types, mask) in enumerate(zip(token_types, masks, strict=True)):
        kinds = (kind if valid else -1 for kind, valid in zip(types, mask, strict=True))
        first, position, valid_tokens = 0, 0, 0
        for kind, run in groupby(kinds):
            count = sum(1 for _ in run)
            height, width, source = 1, 1, 0
            advance = count if kind == 0 else 0
            if kind > 0:
                grid = next(grids[kind], None) if kind in grids else None
                if grid is None:
                    return None
                frames, height, width = grid
                if min(grid) < 1 or height % merge_size or width % merge_size:
                    return None
                height, width = height // merge_size, width // merge_size
                if frames * height * width != count:
                    return None
                advance = max(height, width)
                source = consumed[kind]
                consumed[kind] += count
            spans.append(Span(batch, first, count, kind, position, height, width, source))
            first += count
            position += advance
            valid_tokens += count if kind >= 0 else 0
        if not valid_tokens:
            return None
        deltas.append(position - valid_tokens)
    if any(next(it, None) is not None for it in grids.values()):
        return None
    return spans, deltas, consumed


def prepare_media(model, inputs, steps, *, return_ple_ids=False):
    text, visual = model.model.language_model, model.model.visual
    table = getattr(text, "pyasc_text_rope", None)
    tokens = inputs.get("input_ids")
    known = {
        "input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw", "pixel_values_videos",
        "video_grid_thw", "mm_encoder_outputs"
    }
    if (table is None or text.config.eos_token_id is None or tokens is None or tokens.ndim != 2
            or tokens.dtype != torch.int64 or inputs.get("mm_token_type_ids") is None or not set(inputs).issubset(known)
            or tokens.numel() * 8192 >= 1 << 31 or tokens.size(1) + steps > len(table)):
        return None
    rows = tokens.tolist()
    types = inputs["mm_token_type_ids"].tolist()
    mask = inputs.get("attention_mask")
    masks = mask.tolist() if mask is not None else [[1] * len(row) for row in rows]
    for row, kinds, mask in zip(rows, types, masks, strict=True):
        for word, kind, valid in zip(row, kinds, mask, strict=True):
            expected = 1 if word == model.config.image_token_id else 2 if word == model.config.video_token_id else 0
            if kind != expected or (not valid and kind):
                return None
    image_grid, video_grid = inputs.get("image_grid_thw"), inputs.get("video_grid_thw")
    layout = media_spans(types, masks, [] if image_grid is None else image_grid.tolist(),
                         [] if video_grid is None else video_grid.tolist(), visual.spatial_merge_size)
    if layout is None:
        return None
    spans, deltas, consumed = layout
    features = {}
    encoded = inputs.get("mm_encoder_outputs")
    if encoded is not None and (inputs.get("pixel_values") is not None
                                or inputs.get("pixel_values_videos") is not None):
        raise ValueError("Pass pixel values or precomputed encoder outputs separately")
    for kind, name, grid in ((1, "pixel_values", image_grid), (2, "pixel_values_videos", video_grid)):
        if encoded is not None:
            value = encoded.get("image" if kind == 1 else "video")
            if value is None:
                if consumed[kind]:
                    return None
                continue
            parts = value.pooler_output
            if not isinstance(parts, (tuple, list)) or any(t.ndim != 2 or t.size(1) != 2048 for t in parts):
                return None
            if sum(len(t) for t in parts) != consumed[kind]:
                raise ValueError(f"Unexpected number of precomputed visual embeddings for {name}")
            from qwen4_35b_a3b.kernels.linear.vision_projection import cast_patches
            features[kind] = tuple(cast_patches(t.to(tokens.device), table.dtype).contiguous() for t in parts)
            continue
        pixels = inputs.get(name)
        if (pixels is None) != (consumed[kind] == 0):
            return None
        if pixels is not None:
            merged = visual(pixels, grid_thw=grid).pooler_output
            if merged.shape != (consumed[kind], 2048):
                raise ValueError(f"Unexpected number of visual embeddings for {name}")
            features[kind] = merged.contiguous()
    from qwen4_35b_a3b.kernels.vision.media_input import gather_media

    ple_ids = torch.empty_like(tokens) if return_ple_ids and any(span.kind < 0 for span in spans) else None
    eos = text.config.eos_token_id
    hidden, angles = gather_media(text, tokens, features, spans, ple_ids, eos[0] if isinstance(eos, list) else eos)
    result = hidden, angles, tokens.new_tensor(deltas)[:, None]
    return (*result, tokens if ple_ids is None else ple_ids) if return_ple_ids else result


class TokenStreamer:

    def __init__(self, emit):
        self.prompt = True
        self.emit = emit

    def put(self, ids):
        if self.prompt:
            self.prompt = False
        else:
            self.emit(ids.reshape(-1).tolist())

    def end(self):
        pass


def generate_media(model, inputs, steps, stop_at_eos, output_logits, on_token):
    options = {} if stop_at_eos else {"eos_token_id": []}
    result = model.generate(
        **inputs,
        max_new_tokens=steps,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=output_logits,
        streamer=TokenStreamer(on_token) if on_token is not None else None,
        **options,
    )
    width = inputs["input_ids"].size(1)
    logits = [x.float().cpu() for x in result.logits] if output_logits else []
    return result.sequences[:, width:], logits
