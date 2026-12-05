# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare all token rows at all decoder boundaries, in execution order."""

from collections import deque
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F


class LayerParity:

    def __init__(self, num_layers, minimum_cosine=0.99):
        self.num_layers = num_layers
        self.minimum_cosine = minimum_cosine
        self.reference = deque()
        self.compared = 0
        self.worst = (float("inf"), None)

    @contextmanager
    def record(self, layers):
        with ExitStack() as stack:
            for idx, layer in enumerate(layers):

                def observe(module, args, output, index=idx):
                    self.reference.append((index, output.detach().to("cpu", copy=True)))

                stack.callback(layer.register_forward_hook(observe).remove)
            yield

    def compare(self, idx, actual):
        step, expected_idx = divmod(self.compared, self.num_layers)
        if not self.reference or expected_idx != idx:
            raise AssertionError(f"Unexpected decoder boundary at step={step}, layer={idx}")
        ref_idx, ref = self.reference.popleft()
        if ref_idx != idx or ref.shape != actual.shape:
            raise AssertionError(f"Decoder shape/order mismatch at step={step}, layer={idx}")
        actual = actual.detach().float().cpu().reshape(-1, actual.size(-1))
        ref = ref.float().reshape_as(actual)
        if not (actual.isfinite().all() and ref.isfinite().all()):
            raise AssertionError(f"Nonfinite hidden state at step={step}, layer={idx}")
        cosine = F.cosine_similarity(actual, ref, dim=-1)
        cosine = torch.where((actual == ref).all(-1), 1.0, cosine)
        minimum, token = cosine.min(0)
        location = (step, idx, int(token))
        if not minimum >= self.minimum_cosine:
            raise AssertionError(f"Layer cosine {minimum.item()} at step/layer/token={location}")
        if minimum.item() < self.worst[0]:
            self.worst = (minimum.item(), location)
        self.compared += 1

    @contextmanager
    def compare_forwards(self, layers):
        with ExitStack() as stack:
            for idx, layer in enumerate(layers):

                def check(module, args, output, index=idx):
                    self.compare(index, output)

                stack.callback(layer.register_forward_hook(check).remove)
            yield

    def finish(self, expected_steps):
        if self.reference or self.compared != expected_steps * self.num_layers:
            raise AssertionError(f"Incomplete decoder trace: {self.compared} boundaries compared")
        print(
            f"Layer boundaries={self.compared}, minimum cosine={self.worst[0]:.8f}, "
            f"step/layer/token={self.worst[1]}", flush=True)


class IndexParity:
    """Compare physical KV selections. Equal-scoring groups may exchange order."""

    def __init__(self, layers):
        self.indexers = [(idx, layer.self_attn.indexer)
                         for idx, layer in enumerate(layers)
                         if hasattr(layer, "self_attn")]
        self.reference = deque()
        self.rows = 0
        self.calls = 0

    @contextmanager
    def observe(self, *, reference):
        with ExitStack() as hooks:
            for idx, indexer in self.indexers:

                def check(module, args, output, layer=idx):
                    indices = output.detach().to("cpu", copy=True).sort(dim=-1).values
                    if reference:
                        self.reference.append((layer, indices))
                    else:
                        expected_layer, expected = self.reference.popleft()
                        if layer != expected_layer or indices.shape != expected.shape:
                            raise AssertionError(f"Unexpected QSA indexer shape/order at layer {layer}")
                        mismatch = (indices != expected).any(-1)
                        if mismatch.any():
                            row = mismatch.nonzero()[0].tolist()
                            raise AssertionError(f"Different QSA KV selection at layer={layer}, batch/token={row}")
                        self.rows += indices.numel() // indices.size(-1)
                        self.calls += 1

                hooks.callback(indexer.register_forward_hook(check).remove)
            yield

    def finish(self, steps):
        if self.reference or self.calls != steps * len(self.indexers):
            raise AssertionError(f"Incomplete QSA indexer trace: {self.calls} calls")
        print(f"QSA indexer calls={self.calls}, identical KV selections={self.rows}", flush=True)


@contextmanager
def compare_indexer_inputs(model):
    """Replay each native indexer invocation with a private PyAsc compression cache."""
    from transformers.cache_utils import DynamicCache
    from experts import install_indexer

    cache = DynamicCache(config=model.config.text_config)
    rows = calls = 0
    with ExitStack() as hooks:
        for layer in model.model.language_model.layers:
            if not hasattr(layer, "self_attn"):
                continue
            original = layer.self_attn.indexer
            # Construct fresh modules so other reference observers are not copied and invoked twice.
            weight = original.index_qk_proj.weight
            replica = type(original)(model.config.text_config,
                                     original.layer_idx).to(device=weight.device, dtype=weight.dtype).eval()
            replica.load_state_dict(original.state_dict())
            install_indexer(replica)

            def compare(module, args, kwargs, result, candidate=replica):
                nonlocal rows, calls
                native_cache = kwargs["cache"]
                actual = candidate(*args, **{**kwargs, "cache": cache})
                idx = module.layer_idx
                if actual.shape != result.shape:
                    raise AssertionError(f"QSA selection shape differs at layer {idx}")
                for start in range(0, result.size(1), 64):
                    ref = result[:, start:start + 64].sort(-1).values
                    observed = actual[:, start:start + 64].sort(-1).values
                    if not torch.equal(ref, observed):
                        raise AssertionError(f"QSA selection differs at layer {idx}, rows starting at {start}")
                torch.testing.assert_close(cache.get_compression_tail(idx), native_cache.get_compression_tail(idx),
                                           atol=0, rtol=0)
                torch.testing.assert_close(cache.layers[idx].compressed_states["indexer"],
                                           native_cache.layers[idx].compressed_states["indexer"], atol=0, rtol=0)
                calls += 1
                rows += result.numel() // result.size(-1)

            hooks.callback(original.register_forward_hook(compare, with_kwargs=True).remove)
        yield
    if not calls:
        raise AssertionError("No native QSA invocation observed")
    print(f"Same-input QSA calls={calls}, identical KV selections={rows}, compression caches match", flush=True)


def state_reference(model, prompts):
    """Record consecutive teacher-forced scores using independent native request caches."""
    saved = []
    trace = IndexParity(model.model.language_model.layers)
    for prompt, continuation in prompts:
        scores = []
        cache = None
        for ids in (prompt, *continuation.split(1, dim=1)):
            with trace.observe(reference=True):
                out = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
            scores.append((out.logits[:, -1].float().cpu(), list(trace.reference)))
            trace.reference.clear()
        saved.append(scores)
    return saved


def compare_request_states(model, prompts, reference):
    from standalone import TextForward

    entry = TextForward(model)
    trace = IndexParity(entry.text.layers)
    active = {}
    minimum = 1.0
    worst = None
    # B starts while A is decoding. C reuses A's prompt after A finishes.
    for request, source, step in (("a", 0, 0), ("a", 0, 1), ("b", 1, 0), ("b", 1, 1), ("a", 0, 2), ("c", 0, 0),
                                  ("b", 1, 2), ("c", 0, 1), ("c", 0, 2)):
        prompt, continuation = prompts[source]
        expected, selected = reference[source][step]
        trace.reference.extend(selected)
        with trace.observe(reference=False):
            if step == 0:
                scores, active[request] = entry.prefill(prompt)
            else:
                scores = entry.decode(continuation[:, step - 1:step], active[request])
        if trace.reference:
            raise AssertionError(f"Incomplete QSA selection trace for request {request}, step={step}")
        state = active[request]
        if state.length != prompt.size(1) + step:
            raise AssertionError(f"Wrong position for request {request}, step={step}")
        actual = scores.float().cpu()
        cosine = F.cosine_similarity(actual, expected).min().item()
        if not cosine >= 0.99 or not actual.argmax(-1).equal(expected.argmax(-1)):
            raise AssertionError(f"Request {request}, step={step}, logits cosine={cosine}")
        if cosine < minimum:
            minimum, worst = cosine, (request, step)
        if step == continuation.size(1):
            entry.release(state)
            if state.usable or state.cache is not None:
                raise AssertionError("Finished request retained its cache")
            del active[request]
    print(f"Interleaved requests a/b and repeated prompt c passed, minimum logits cosine={minimum:.8f}, "
          f"request/step={worst}")
