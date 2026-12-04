# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Trace actual wide Linear dispatch and compare each output on the same prefill inputs."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from checkpoint import load_checkpoint
from experts import install_pyasc
from standalone import TextForward


@torch.inference_mode()
def verify(model, rows, report, samples=None, require_pyasc=False):
    modules = {
        m: n
        for n, m in model.model.language_model.named_modules()
        if isinstance(m, torch.nn.Linear) and m.in_features > 2048 and m.bias is None
    }
    names = {id(m.weight): n for m, n in modules.items()}
    native_linear = F.linear
    calls, native, module_hits = Counter(), Counter(), Counter()
    entry = TextForward(model)
    if samples:
        samples.mkdir(parents=True, exist_ok=True)

    def key(x, w):
        return (w.size(0), w.size(1), x.numel() // w.size(1))

    def observe_linear(x, w, *args, **kwargs):
        if id(w) in names:
            native[key(x, w)] += 1
        return native_linear(x, w, *args, **kwargs)

    def check(module, args, output):
        x = args[0]
        w = module.weight
        shape = key(x, w)
        ref = native_linear(x, w)
        if not torch.equal(output, ref):
            error = (output.float() - ref.float()).abs()
            raise AssertionError(f"{modules[module]} {shape}: {(error != 0).sum().item()} different, "
                                 f"max_abs={error.max().item()}")
        if samples and not calls[shape]:
            torch.save(dict(x=x.cpu(), weight=w.cpu(), expected=ref.cpu()),
                       samples / ("-".join(map(str, shape)) + ".pt"))
        calls[shape] += 1
        module_hits[modules[module], shape] += 1

    result = []
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(F, "linear", observe_linear))
        for module in modules:
            hooks.callback(module.register_forward_hook(check).remove)
        for size in rows:
            ids = (torch.arange(size, device="npu", dtype=torch.long) % 73 + 42)[None]
            _, state = entry.prefill(ids)
            entry.release(state)
            for shape, count in sorted(calls.items()):
                if shape[-1] == size:
                    row = dict(weight=list(shape[:2]), rows=size, calls=count, native=native[shape], max_abs=0,
                               modules={name: hits
                                        for (name, s), hits in module_hits.items()
                                        if s == shape})
                    result.append(row)
                    print({k: v for k, v in row.items() if k != "modules"}, flush=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    if not result or any(not any(r["rows"] == size for r in result) for size in rows):
        raise AssertionError("No wide projection observed for a requested prefill")
    if require_pyasc and any(r["native"] for r in result):
        raise AssertionError("A wide Linear used native execution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--require-pyasc", action="store_true")
    args = parser.parse_args()
    if len(set(args.rows)) != len(args.rows) or min(args.rows) < 1:
        parser.error("--rows must contain distinct positive input lengths")
    model = load_checkpoint(args.model)
    install_pyasc(model)
    verify(model, args.rows, args.report, args.samples, args.require_pyasc)
