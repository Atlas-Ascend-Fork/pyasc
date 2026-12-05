# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Record PyTorch dispatches and successful PyAsc launches for a single generate call."""
import json
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
from asc.runtime.launcher import Launcher
from torch.utils._python_dispatch import TorchDispatchMode


@lru_cache(maxsize=None)
def _source(filename):
    name = filename.replace("\\", "/")
    for prefix in ("/pyasc-qwen4/", "/site-packages/transformers/", "/site-packages/torch_npu/"):
        if prefix in name:
            return name.split(prefix)[-1]
    return None


def _site():
    frame = sys._getframe(2)
    while frame:
        source = _source(frame.f_code.co_filename)
        if source and source != "forward_trace.py":
            return f"{source}:{frame.f_lineno}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "framework"


def _signature(value):
    if isinstance(value, torch.Tensor):
        return f"{value.device.type}:{str(value.dtype).removeprefix('torch.')}:{tuple(value.shape)}"
    if isinstance(value, (tuple, list)):
        return tuple(_signature(x) for x in value)
    if isinstance(value, dict):
        return tuple((k, _signature(v)) for k, v in value.items())
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    return type(value).__name__


class ForwardTrace(TorchDispatchMode):

    def __init__(self):
        super().__init__()
        self.phase = "prefill_setup"
        self.steps = []
        self.cache_types = []
        self.events = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        self.events[self.phase, "dispatch",
                    str(func),
                    _site(),
                    _signature(args),
                    _signature(kwargs),
                    _signature(result)] += 1
        return result

    @contextmanager
    def observe(self, model):
        launch = Launcher.run

        def counted(launcher, kernel, name, *args, **kwargs):
            result = launch(launcher, kernel, name, *args, **kwargs)
            self.events[self.phase, "pyasc", name, _site(), _signature(args), _signature(kwargs), ()] += 1
            return result

        def enter(module, args, kwargs):
            self.phase = "decode" if self.steps else "prefill"
            tokens = kwargs.get("input_ids")
            if tokens is None:
                tokens = kwargs.get("inputs_embeds") if not args else args[0]
            self.steps.append(tuple(tokens.shape[:2]))
            cache = kwargs.get("cache", kwargs.get("past_key_values"))
            self.cache_types.append(type(cache).__name__ if cache is not None else None)

        def leave(module, args, output):
            self.phase = "between_forwards"

        with ExitStack() as stack:
            stack.callback(model.register_forward_pre_hook(enter, with_kwargs=True).remove)
            stack.callback(model.register_forward_hook(leave).remove)
            stack.enter_context(patch.object(Launcher, "run", counted))
            stack.enter_context(self)
            yield
            torch.npu.synchronize()

    def write(self, path):
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "input_shapes":
                    self.steps, "cache_types":
                    self.cache_types, "records": [
                        dict(phase=p, backend=b, op=op, site=site, args=a, kwargs=k, output=o, count=n)
                        for (p, b, op, site, a, k, o), n in sorted(self.events.items(), key=lambda item: str(item[0]))
                    ]
                }, f, ensure_ascii=False, separators=(",", ":"))
