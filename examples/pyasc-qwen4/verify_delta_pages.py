# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Record live OOT DeltaNet layers and replay their request histories with native Transformers."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch


class PageTrace:

    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=False)
        self.events = []
        self.owners = {}
        self.positions = {}
        self.reuses = []
        self.reorders = []
        self.layers = {}
        self.live = set()

    def install(self, stack):
        from pyasc_qwen4 import paged_delta
        from pyasc_qwen4.vllm_model import PyAscQwen4ModelState
        prepare = PyAscQwen4ModelState.prepare_inputs
        kernel = paged_delta.run_requests
        run_layer = paged_delta.run_layer

        def batch(state, inputs, req_states):
            self.ids = list(inputs.req_ids[:inputs.num_reqs])
            self.lengths = inputs.seq_lens[:inputs.num_reqs].tolist()
            for i, name in enumerate(self.ids):
                if name in self.positions and i != self.positions[name]:
                    self.reorders.append((name, self.positions[name], i))
                self.positions[name] = i
            return prepare(state, inputs, req_states)

        def layer_call(module, meta, mixed, b, a, output):
            self.layer_name = module.prefix
            self.num_decodes = meta.num_decodes
            return run_layer(module, meta, mixed, b, a, output)

        def record(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kw):
            name = self.layer_name
            if name not in self.layers:
                self.layers[name] = len(self.layers)
                torch.save(weights.cpu(), self.folder / f"weights-{self.layers[name]}.pt")
            layer = self.layers[name]
            first = 0 if kw.get("decode") else self.num_decodes
            entries = []
            for i, (lo, hi, slot) in enumerate(zip(starts, starts[1:], slots)):
                if lo == hi:
                    continue
                name = self.ids[first + i]
                offset, target = (kw.get("checkpoints") or [(0, 0)] * len(slots))[i]
                info = dict(layer=layer, name=name, start=self.lengths[first + i] - (hi - lo), length=hi - lo,
                            slot=slot, warm=bool(warm[i]), decode=bool(kw.get("decode")), checkpoint=offset)
                old = self.owners.get((layer, slot))
                if layer == 0 and old is not None and old != name and old not in self.live:
                    self.reuses.append((slot, old, name))
                self.owners[layer, slot] = name
                data = dict(raw=mixed[lo:hi].cpu(), g=g[lo:hi].cpu(), beta=beta[lo:hi].cpu(), before=state[slot].cpu(),
                            history=conv[slot, :3].cpu())
                entries.append((info, data, lo, hi, target))
            result = kernel(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kw)
            for info, data, lo, hi, target in entries:
                slot = info["slot"]
                data.update(output=output[lo:hi].cpu(), final=state[slot].cpu(), tail=conv[slot, :3].cpu())
                if info["checkpoint"]:
                    data.update(snapshot=state[target].cpu(), snapshot_tail=conv[target, :3].cpu())
                torch.save(data, self.folder / f"{len(self.events)}.pt")
                self.events.append(info)
            return result

        stack.enter_context(patch.object(PyAscQwen4ModelState, "prepare_inputs", batch))
        stack.enter_context(patch.object(paged_delta, "run_layer", layer_call))
        stack.enter_context(patch.object(paged_delta, "run_requests", record))

    def finish(self):
        manifest = dict(events=self.events, reuses=self.reuses, reorders=self.reorders, layers=len(self.layers),
                        layer_names=list(self.layers))
        (self.folder / "trace.json").write_text(json.dumps(manifest))
        if len(self.layers) != 30 or not self.reuses or not self.reorders:
            raise AssertionError("Incomplete DeltaNet layer, batch reordering or finished-slot reuse coverage")


@torch.inference_mode()
def replay(folder):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
    trace = json.loads((folder / "trace.json").read_text())
    layer_weights = [torch.load(folder / f"weights-{i}.pt", map_location="npu:0") for i in range(trace["layers"])]
    histories, prefixes, resumed, decoded = {}, {}, set(), set()
    totals = {}
    max_state_error = 0.0
    for i, event in enumerate(trace["events"]):
        data = torch.load(folder / f"{i}.pt", map_location="npu:0")
        name, start, size = event["name"], event["start"], event["length"]
        layer = event["layer"]
        weights = layer_weights[layer]
        context = f"{name}, DeltaNet layer {layer}, request position {start}"
        raw, dtype = data["raw"], data["final"].dtype
        if (layer, name) in histories:
            pos, tail, h = histories[layer, name]
            assert pos == start and event["warm"], (name, start, pos)
        elif event["warm"]:
            candidates = prefixes.get((layer, start), [])
            match = next(((t, h) for t, h in candidates if torch.equal(t, data["history"])
                          and torch.allclose(h[0].transpose(-1, -2), data["before"].float(), atol=2e-5, rtol=2e-5)),
                         None)
            if match is None:
                raise AssertionError(f"Unrecognized restored prefix: {name} at {start}")
            tail, h = match
            resumed.add(name)
        else:
            assert start == 0, (name, start)
            tail, h = torch.zeros_like(data["history"]), None
        if h is not None:
            torch.testing.assert_close(h[0].transpose(-1, -2), data["before"].float(), atol=2e-5, rtol=2e-5,
                                       msg=lambda m: f"Restored state at {context}: {m}")
            assert torch.equal(tail, data["history"])
        window = torch.cat((tail, raw))
        x = sum(window[j:j + size].float() * w.float() for j, w in enumerate(weights))
        x = torch.nn.functional.silu(x.bfloat16().float()).bfloat16()
        q, k, v = (t.reshape(1, size, -1, 128) for t in x.split((2048, 2048, 4096), -1))
        offset = event["checkpoint"]
        lo = 0
        for hi in ([offset, size] if 0 < offset < size else [size]):
            rule = torch_recurrent_gated_delta_rule if hi - lo == 1 and h is not None else torch_chunk_gated_delta_rule
            y, h = rule(q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], data["g"][None, lo:hi], data["beta"][None, lo:hi],
                        initial_state=h, output_final_state=True, use_qk_l2norm_in_kernel=True)
            torch.testing.assert_close(y[0], data["output"][lo:hi], atol=0, rtol=0,
                                       msg=lambda m: f"Token output at {context}: {m}")
            h = h.to(dtype).float()
            tail = window[hi:hi + 3]
            if hi == offset:
                torch.testing.assert_close(h[0].transpose(-1, -2), data["snapshot"].float(), atol=2e-5, rtol=2e-5)
                assert torch.equal(tail, data["snapshot_tail"])
            prefixes.setdefault((layer, start + hi), []).append((tail.clone(), h.clone()))
            lo = hi
        assert torch.equal(tail, data["tail"])
        expected_page = h[0].transpose(-1, -2)
        max_state_error = max(max_state_error, (expected_page - data["final"].float()).abs().max().item())
        torch.testing.assert_close(expected_page, data["final"].float(), atol=2e-5, rtol=2e-5,
                                   msg=lambda m: f"Written state at {context}: {m}")
        histories[layer, name] = (start + size, tail, h)
        if layer == 0:
            totals[name] = totals.get(name, 0) + size
        if event["decode"] and name in resumed:
            decoded.add(name)
    if not decoded or not trace["reuses"] or not trace["reorders"]:
        raise AssertionError("Missing prefix-hit decode, finished slot reuse or reordered request")
    print(f"DeltaNet request parity: {totals}, layers={trace['layers']}, layer spans={len(trace['events'])}, "
          f"tokens={sum(totals.values())}, max_state_abs_error={max_state_error}, "
          f"reorders={trace['reorders']}, reused slots={trace['reuses']}, prefix-hit decode={sorted(decoded)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)
