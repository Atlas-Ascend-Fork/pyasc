# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Render chat through the checkpoint's native segment encoder before vLLM media processing."""

import asyncio

from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.renderers.hf import HfRenderer


class Qwen4Renderer(HfRenderer):

    def _parsed(self, parsed, params):
        conversation, media, uuids = parsed
        options = params.get_apply_chat_template_kwargs()
        options.pop("chat_template", None)
        options["tokenize"] = True
        ids = self.get_tokenizer().apply_chat_template(conversation, **options)
        prompt = {"prompt_token_ids": ids}
        if media is not None:
            prompt["multi_modal_data"] = media
        if uuids is not None:
            prompt["multi_modal_uuids"] = uuids
        return conversation, prompt

    def render_messages(self, messages, params):
        parsed = parse_chat_messages(messages, self.model_config, content_format="openai",
                                     media_io_kwargs=params.media_io_kwargs,
                                     mm_processor_kwargs=params.mm_processor_kwargs)
        return self._parsed(parsed, params)

    async def render_messages_async(self, messages, params):
        parsed = await parse_chat_messages_async(messages, self.model_config, content_format="openai",
                                                 media_io_kwargs=params.media_io_kwargs,
                                                 mm_processor_kwargs=params.mm_processor_kwargs)
        return await asyncio.to_thread(self._parsed, parsed, params)
