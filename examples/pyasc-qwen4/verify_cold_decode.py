# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture the long request's third-token forward in the live single-worker engine."""

from unittest.mock import patch

import torch


class ColdDecodeTrace:

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        self.row = None
        self.batch_index = None
        self.tensors = {}
        self.slots = {}
        self.metadata = {}
        self.expected = {"input_id"}

    def batch(self, rows, requests, starts, input_ids):
        self.row = self.batch_index = None
        for i, (req_id, length) in enumerate(rows):
            if req_id not in requests:
                continue
            name, prompt_length, reference = requests[req_id]
            if name == "a" and length == prompt_length + 2:
                lo, hi = int(starts[i]), int(starts[i + 1])
                if hi - lo != 1:
                    raise AssertionError("Expected one decode token for the long request")
                self.row, self.batch_index = lo, i
                self.tensors["input_id"] = input_ids[lo].detach().clone()
                self.metadata = dict(request=req_id, position=length - 1, batch=list(rows),
                                     forced_ids=reference[:2].argmax(-1).tolist(), ssm_layout="H,V,K")

    def install(self, stack, model):
        from pyasc_qwen4 import deltanet, paged_delta

        run_layer = paged_delta.run_layer
        run_requests = paged_delta.run_requests
        recurrence = paged_delta.recurrence
        normalize = deltanet.l2norm128
        layer_name = None

        def layer(module, *args, **kwargs):
            nonlocal layer_name
            layer_name = module.prefix
            return run_layer(module, *args, **kwargs)

        def requests(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kwargs):
            if self.row is None or not kwargs.get("decode"):
                return run_requests(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kwargs)

            # Ascend places single-token decodes before the prefill requests.
            slot = slots[self.batch_index]
            self.slots[layer_name] = slot
            self.tensors[layer_name + ".ssm.in"] = state[slot].clone()
            self.tensors[layer_name + ".conv.in"] = conv[slot, :3].clone()
            live = iter(i for i, (lo, hi) in enumerate(zip(starts, starts[1:])) if lo < hi)

            def trace_recurrence(q, k, *args):
                if next(live) != self.batch_index:
                    return recurrence(q, k, *args)

                def trace_norm(x):
                    y = normalize(x)
                    tag = layer_name + (".key" if x is k else ".query")
                    self.tensors[tag + ".in"] = x.detach().clone()
                    self.tensors[tag + ".norm"] = y.detach().clone()
                    return y

                with patch.object(deltanet, "l2norm128", trace_norm):
                    return recurrence(q, k, *args)

            with patch.object(paged_delta, "recurrence", trace_recurrence):
                result = run_requests(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kwargs)
            self.tensors[layer_name + ".ssm.out"] = state[slot].clone()
            self.tensors[layer_name + ".conv.out"] = conv[slot, :3].clone()
            self.tensors[layer_name + ".core"] = output[self.row].clone()
            return result

        def hook(name):

            def capture(module, args, kwargs, output):
                if self.row is not None:
                    x = kwargs.get("hidden_states", args[0] if args else None)
                    if isinstance(x, torch.Tensor):
                        self.tensors[name + ".in"] = x[self.row].detach().clone()
                    y = output[0] if isinstance(output, tuple) else output
                    self.tensors[name + ".out"] = y[self.row].detach().clone()

            return capture

        stack.enter_context(patch.object(paged_delta, "run_layer", layer))
        stack.enter_context(patch.object(paged_delta, "run_requests", requests))
        for i, decoder in enumerate(model.language_model.model.layers):
            attention = decoder.linear_attn if hasattr(decoder, "linear_attn") else decoder.self_attn
            if hasattr(decoder, "linear_attn"):
                self.expected.update(attention.prefix + "." + field
                                     for field in ("ssm.in", "ssm.out", "conv.in", "conv.out", "core", "key.in",
                                                   "key.norm", "query.in", "query.norm"))
            for name, module in (("attention", attention), ("moe", decoder.mlp)):
                self.expected.update((f"{i}.{name}.in", f"{i}.{name}.out"))
                handle = module.register_forward_hook(hook(f"{i}.{name}"), with_kwargs=True)
                stack.callback(handle.remove)

    def save(self, actual, expected):
        # Copy after the raw logits exist so disk I/O cannot serialize the forward under study.
        tensors = {name: value.cpu() for name, value in self.tensors.items()}
        torch.save(dict(**self.metadata, slots=self.slots, tensors=tensors, actual=actual, expected=expected),
                   self.folder / "long-step3.pt")
        self.tensors.clear()
        if missing := self.expected.difference(tensors):
            raise AssertionError(f"Incomplete third-step trace, missing {sorted(missing)}")
