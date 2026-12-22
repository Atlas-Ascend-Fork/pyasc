# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Preserve vLLM's individual DELTA outputs if the OpenAI streaming consumer falls behind."""
import asyncio
from functools import wraps


class _Deltas:

    def __init__(self):
        self.items = asyncio.Queue()

    def put(self, output):
        if isinstance(output, Exception):
            while not self.items.empty():
                self.items.get_nowait()
        self.items.put_nowait(output)

    @staticmethod
    def checked(item):
        if isinstance(item, Exception):
            raise item
        return item

    async def get(self):
        return self.checked(await self.items.get())

    def get_nowait(self):
        return None if self.items.empty() else self.checked(self.items.get_nowait())


def preserve_deltas(processor):
    register = processor.add_request

    @wraps(register)
    def add(request, prompt, parent_req=None, request_index=0, queue=None):
        if (queue is not None and queue.aggregate and parent_req is None
                and request.request_id not in processor.request_states and not hasattr(queue, "qwen_deltas")):
            # Registration precedes the first engine step. Preserve the original
            # collector identity, cancellation, request ID and input-stream ownership.
            deltas = _Deltas()
            queue.qwen_deltas = deltas
            queue.put, queue.get, queue.get_nowait = deltas.put, deltas.get, deltas.get_nowait
        return register(request, prompt, parent_req, request_index, queue)

    processor.add_request = add


class TokenStreamMiddleware:

    def __init__(self, app):
        self.app = app
        self.ready = False

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not self.ready:
            state = scope["app"].state
            if getattr(state, "engine_client", None) is not None:
                if "PyAscQwen3ForCausalLM" in state.vllm_config.model_config.hf_config.architectures:
                    preserve_deltas(state.engine_client.output_processor)
                self.ready = True
        await self.app(scope, receive, send)
