# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-request text forward. The caller owns the prefill/decode cache."""

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask


@dataclass
class TextState:
    cache: DynamicCache | None
    owner: object
    length: int = 0
    usable: bool = True


class TextForward:
    """Run a loaded text backbone directly, with dense unpadded token IDs."""

    def __init__(self, model, layer_observer=None):
        self.text = model.model.language_model
        self.lm_head = model.lm_head
        self.layer_observer = layer_observer
        self._owner = object()

    @classmethod
    def from_pretrained(cls, path):
        from checkpoint import load_checkpoint
        from experts import install_pyasc

        model = load_checkpoint(path)
        install_pyasc(model)
        return cls(model)

    def release(self, state):
        """Discard all KV, convolution, PLE and recurrent tensors for this request."""
        if state.owner is not self._owner:
            raise ValueError("This request belongs to a different text forward")
        state.usable = False
        state.cache = None

    def prefill(self, input_ids):
        """Start a request and return [1, vocab] last-position logits and its state."""
        state = TextState(DynamicCache(config=self.text.config), self._owner)
        return self._forward(input_ids, state), state

    def decode(self, token, state):
        """Append one token to this request and return [1, vocab] logits."""
        if token.shape != (1, 1):
            raise ValueError("Decode expects one token shaped [1, 1]")
        return self._forward(token, state)

    @torch.inference_mode()
    def _forward(self, ids, state):
        if state.owner is not self._owner or not state.usable:
            raise ValueError("Expected a valid request state from this text forward")
        if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) < 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a nonempty, unpadded integer token matrix [1, length]")
        if ids.device != self.text.embed_tokens.weight.device:
            raise ValueError("Token IDs and embedding weights must be on the same device")
        # A failed layer may have written only part of the cache.
        state.usable = False
        h = self.text.embed_tokens(ids)
        pos = torch.arange(state.length, state.length + ids.size(1), device=ids.device)
        rotary = self.text.rotary_emb(h, pos.view(1, 1, -1).expand(3, 1, -1))
        mask = create_compression_mask(self.text.config, h, None, cache=state.cache)
        h = h.repeat(1, 1, self.text.config.hc_count)
        for idx, layer in enumerate(self.text.layers):
            if layer.ple is not None:
                h = h + layer.ple(h, ids, state.cache, conv_mask=None)
            x, residual, inject = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                x = layer.linear_attn(x, cache=state.cache, attention_mask=None)
            else:
                x, _ = layer.self_attn(x, rotary, attention_mask=mask, cache=state.cache)
            h = residual + (x.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
            x, residual, inject = layer.mlp_hyper_connection(h)
            x = layer.mlp(x)
            h = residual + (x.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
            if self.layer_observer is not None:
                self.layer_observer(idx, h)
        logits = self.lm_head(self.text.hyper_connection_mixer(h)[:, -1])
        state.length += ids.size(1)
        state.usable = True
        return logits


def greedy_text(model, inputs, steps, layer_observer=None):
    """Match the single-request greedy verification protocol used by generate.py."""
    entry = TextForward(model, layer_observer=layer_observer)
    logits, state = entry.prefill(inputs.input_ids)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, (tuple, list)) else (eos, )
    tokens, scores = [], []
    for i in range(steps):
        token = logits.argmax(-1, keepdim=True)
        tokens.append(token)
        scores.append(logits.float().cpu())
        if i + 1 == steps or token.item() in eos:
            break
        logits = entry.decode(token, state)
    entry.release(state)
    return torch.cat(tokens, dim=1), scores
