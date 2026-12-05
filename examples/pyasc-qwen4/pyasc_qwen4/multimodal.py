# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 visual feature insertion and packed temporal/height/width positions."""
import ctypes
from types import MethodType

import asc
import asc.runtime.config as config
import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeBaseModelOutputWithPast
from transformers.utils import can_return_tuple
from transformers.utils.generic import accepts_precomputed_kwargs


def stream(x):
    return ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def placeholder_rows(ids: asc.GlobalAddress, mapping: asc.GlobalAddress, count: asc.GlobalAddress, size: int,
                     token: int):
    src, dst, total = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ids)
    dst.set_global_buffer(mapping)
    total.set_global_buffer(count)
    found = size - size
    for i in asc.range(size):
        if src.get_value(i) == token:
            dst.set_value(i, found)
            found += 1
        else:
            dst.set_value(i, -1)
    total.set_value(0, found)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def splice_rows(text: asc.GlobalAddress, visual: asc.GlobalAddress, mapping: asc.GlobalAddress, dest: asc.GlobalAddress,
                start: int):
    row = start + asc.get_block_idx()
    words, features, indices, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    words.set_global_buffer(text + row * 2048)
    features.set_global_buffer(visual)
    indices.set_global_buffer(mapping)
    out.set_global_buffer(dest + row * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 4096)
    data = buf.get(asc.int16)
    index = indices.get_value(row)
    if index >= 0:
        asc.data_copy(data, features[index * 2048:], count=2048)
    else:
        asc.data_copy(data, words, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, data, count=2048)


def insert_features(ids, text, chunks, token):
    features = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    features = features.to(text).contiguous()
    if text.dtype != torch.bfloat16 or text.shape != (*ids.shape, 2048) or features.shape[1:] != (2048, ):
        raise ValueError("Expected Qwen4 BF16 text and visual rows of width 2048")
    mapping = ids.new_empty(ids.shape, dtype=torch.int32)
    count = mapping.new_empty(1)
    placeholder_rows[1, stream(text)](ids.contiguous(), mapping, count, ids.numel(), token)
    found = count.item()
    if found != len(features):
        raise ValueError(f"Found {found} placeholders for {len(features)} visual features")
    words = text.contiguous().view(torch.int16)
    out = torch.empty_like(words)
    for start in range(0, ids.numel(), 65535):
        splice_rows[min(ids.numel() - start, 65535), stream(text)](words, features.view(torch.int16), mapping, out,
                                                                   start)
    return out.view(text.dtype)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def grid_positions(types: asc.GlobalAddress, mask: asc.GlobalAddress, images: asc.GlobalAddress,
                   videos: asc.GlobalAddress, pos: asc.GlobalAddress, deltas: asc.GlobalAddress,
                   status: asc.GlobalAddress, batch: int, length: int, n_images: int, n_videos: int,
                   masked: asc.ConstExpr[bool]):
    kind, keep, ig, vg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    dst, offsets, ok = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    kind.set_global_buffer(types)
    keep.set_global_buffer(mask)
    ig.set_global_buffer(images)
    vg.set_global_buffer(videos)
    dst.set_global_buffer(pos)
    offsets.set_global_buffer(deltas)
    ok.set_global_buffer(status)
    # Keep scan state in scalar UB. Every modality run advances one grid cursor.
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 64)
    state = buf.get(asc.int32)
    image, video, frame, valid = 0, 1, 2, 3
    base, patch, span, height, width, previous, tokens, limit = 4, 5, 6, 7, 8, 9, 10, 11
    for slot in asc.range(12):
        state.set_value(slot, 0)
    state.set_value(valid, 1)
    for b in asc.range(batch):
        for slot in asc.range(4, 12):
            state.set_value(slot, 0)
        for j in asc.range(length):
            i = b * length + j
            keep_token = length - length + 1
            if masked:
                if keep.get_value(i) == 0:
                    keep_token = length - length
            if keep_token != 0:
                mode = kind.get_value(i)
                if mode != state.get_value(previous):
                    if state.get_value(previous) != 0:
                        if state.get_value(patch) != state.get_value(span):
                            state.set_value(valid, 0)
                        if state.get_value(height) > state.get_value(width):
                            state.set_value(base, state.get_value(base) + state.get_value(height))
                        else:
                            state.set_value(base, state.get_value(base) + state.get_value(width))
                    state.set_value(patch, 0)
                    state.set_value(previous, mode)
                    if mode == 1:
                        idx = state.get_value(image)
                        if idx < n_images:
                            state.set_value(height, ig.get_value(idx * 3 + 1) // 2)
                            state.set_value(width, ig.get_value(idx * 3 + 2) // 2)
                            state.set_value(span,
                                            ig.get_value(idx * 3) * state.get_value(height) * state.get_value(width))
                            state.set_value(image, idx + 1)
                        else:
                            state.set_value(valid, 0)
                    elif mode == 2:
                        idx = state.get_value(video)
                        if idx < n_videos:
                            state.set_value(height, vg.get_value(idx * 3 + 1) // 2)
                            state.set_value(width, vg.get_value(idx * 3 + 2) // 2)
                            state.set_value(span, state.get_value(height) * state.get_value(width))
                            state.set_value(frame, state.get_value(frame) + 1)
                            if state.get_value(frame) == vg.get_value(idx * 3):
                                state.set_value(video, idx + 1)
                                state.set_value(frame, 0)
                        else:
                            state.set_value(valid, 0)
                    elif mode != 0:
                        state.set_value(valid, 0)
                t = state.get_value(base)
                y = state.get_value(base)
                x = state.get_value(base)
                if mode == 0:
                    state.set_value(base, t + 1)
                else:
                    h, w, p = state.get_value(height), state.get_value(width), state.get_value(patch)
                    if h > 0 and w > 0:
                        t = t + p // (h * w)
                        y = y + (p // w) % h
                        x = x + p % w
                    else:
                        state.set_value(valid, 0)
                    state.set_value(patch, p + 1)
                if t >= state.get_value(limit):
                    state.set_value(limit, t + 1)
                if y >= state.get_value(limit):
                    state.set_value(limit, y + 1)
                if x >= state.get_value(limit):
                    state.set_value(limit, x + 1)
                state.set_value(tokens, state.get_value(tokens) + 1)
                dst.set_value(i, t)
                dst.set_value(batch * length + i, y)
                dst.set_value(2 * batch * length + i, x)
            else:
                dst.set_value(i, 0)
                dst.set_value(batch * length + i, 0)
                dst.set_value(2 * batch * length + i, 0)
        if state.get_value(previous) != 0 and state.get_value(patch) != state.get_value(span):
            state.set_value(valid, 0)
        offsets.set_value(b, state.get_value(limit) - state.get_value(tokens))
    if (state.get_value(image) != n_images or state.get_value(video) != n_videos) or state.get_value(frame) != 0:
        state.set_value(valid, 0)
    ok.set_value(0, state.get_value(valid))


def rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None,
               **kwargs):
    batch, length = input_ids.shape
    types = mm_token_type_ids.int().contiguous()
    positions = input_ids.new_empty((3, batch, length))
    deltas = input_ids.new_empty((batch, 1))
    status = input_ids.new_empty(1, dtype=torch.int32)
    # Unused pointers are never read by the specialized kernel.
    images = types if image_grid_thw is None else image_grid_thw.int().contiguous()
    videos = types if video_grid_thw is None else video_grid_thw.int().contiguous()
    mask = types if attention_mask is None else attention_mask.contiguous()
    grid_positions[1, stream(types)](types, mask, images, videos, positions, deltas, status, batch, length,
                                     0 if image_grid_thw is None else len(images),
                                     0 if video_grid_thw is None else len(videos), attention_mask is not None)
    if not status.item():
        raise ValueError("Visual placeholder runs do not match image/video grids")
    return positions, deltas


@can_return_tuple
def multimodal_forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                       pixel_values=None, pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None,
                       mm_token_type_ids=None, mm_encoder_outputs=None, **kwargs):
    media = pixel_values is not None or pixel_values_videos is not None or bool(mm_encoder_outputs)
    if not media or input_ids is None:
        return self.pyasc_original_forward(input_ids=input_ids, inputs_embeds=inputs_embeds,
                                           attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                                           pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
                                           image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                                           mm_token_type_ids=mm_token_type_ids, mm_encoder_outputs=mm_encoder_outputs,
                                           **kwargs)
    if inputs_embeds is not None or (mm_encoder_outputs is not None and
                                     (pixel_values is not None or pixel_values_videos is not None)):
        raise ValueError("Provide token IDs and either media pixels or precomputed visual features")
    embeddings = self.get_input_embeddings()(input_ids)
    outputs = {} if mm_encoder_outputs is None else dict(mm_encoder_outputs)
    for key, pixels, grid, encoder, token in (("image", pixel_values, image_grid_thw, self.get_image_features,
                                               self.config.image_token_id),
                                              ("video", pixel_values_videos, video_grid_thw, self.get_video_features,
                                               self.config.video_token_id)):
        if pixels is not None:
            outputs[key] = encoder(pixels, grid, return_dict=True, **kwargs)
        if outputs.get(key) is not None:
            embeddings = insert_features(input_ids, embeddings, outputs[key].pooler_output, token)
    if position_ids is None:
        position_ids = self.compute_3d_position_ids(input_ids=input_ids, image_grid_thw=image_grid_thw,
                                                    video_grid_thw=video_grid_thw, inputs_embeds=embeddings,
                                                    attention_mask=attention_mask, cache=cache,
                                                    mm_token_type_ids=mm_token_type_ids)
    language = self.language_model(input_ids=None, position_ids=position_ids, attention_mask=attention_mask,
                                   cache=cache, inputs_embeds=embeddings, ple_input_ids=input_ids, **kwargs)
    return Qwen4MoeBaseModelOutputWithPast(**language, image_outputs=outputs.get("image"),
                                           video_outputs=outputs.get("video"))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def merged_lengths(grid: asc.GlobalAddress, lengths: asc.GlobalAddress, count: int, merge: int):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(grid)
    dst.set_global_buffer(lengths)
    for i in asc.range(count):
        size = src.get_value(3 * i) * src.get_value(3 * i + 1) * src.get_value(3 * i + 2)
        dst.set_value(i, size // (merge * merge))


@accepts_precomputed_kwargs(modality="image")
@can_return_tuple
def image_features(self, pixel_values, image_grid_thw=None, **kwargs):
    result = self.visual(pixel_values.to(self.visual.dtype), grid_thw=image_grid_thw, **kwargs)
    if len(image_grid_thw) == 1:
        result.pooler_output = (result.pooler_output, )
    else:
        grid = image_grid_thw.contiguous()
        sizes = grid.new_empty(len(grid))
        merged_lengths[1, stream(grid)](grid, sizes, len(grid), self.visual.spatial_merge_size)
        result.pooler_output = result.pooler_output.split(sizes.tolist())
    return result


def install_multimodal(model):
    if not hasattr(model, "pyasc_original_forward"):
        model.pyasc_original_forward = model.forward
    model.get_rope_index = MethodType(rope_index, model)
    model.get_image_features = MethodType(image_features, model)
    model.forward = MethodType(multimodal_forward, model)
