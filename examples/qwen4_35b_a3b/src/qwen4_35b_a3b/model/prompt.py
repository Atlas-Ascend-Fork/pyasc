# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


def chat_inputs(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=True,
        return_tensors="pt",
    )


def media_inputs(processor, prompt, images, videos, *, content=None):
    from transformers.image_utils import load_image

    if content is None:
        content = [{"type": "image", "image": path} for path in images]
        content.extend({"type": "video", "video": path} for path in videos)
        content.append({"type": "text", "text": prompt})
    ids = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    options = {}
    if videos:
        from transformers.video_utils import load_video

        clips = [
            load_video(path, backend="pyav", sample_indices_fn=processor.video_processor.sample_frames)
            for path in videos
        ]
        options.update(videos=[frames for frames, _ in clips], video_metadata=[meta for _, meta in clips],
                       do_sample_frames=False)
    inputs = processor(input_ids=ids, images=[load_image(path) for path in images] or None, return_tensors="pt",
                       **options)
    # The processor has already inserted sampled frame timestamps into input_ids.
    inputs.pop("video_metadata", None)
    return inputs
