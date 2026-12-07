# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fixed-storage NPU graphs for vLLM-owned paged Qwen execution."""
import ctypes
from contextlib import contextmanager

import torch
from asc.language.core.struct import Struct
from asc.runtime.device_struct import DeviceStruct
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from qwen3_pyasc.runtime.launch import service_stream


class GraphLaunches:

    def __init__(self, device):
        self.constants = {}
        self.launch_count = 0
        self.device = device

    @contextmanager
    def on_stream(self):
        self.stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        token = service_stream.set(self)
        try:
            yield
        finally:
            service_stream.reset(token)

    def launch(self, kernel, blocks, args):
        bound = []
        for arg in args:
            if isinstance(arg, Struct):
                key = type(arg), bytes(arg.pack())
                if key not in self.constants:
                    self.constants[key] = DeviceStruct(arg, self.device)
                arg = self.constants[key]
            bound.append(arg)
        kernel[blocks, self.stream](*bound)
        self.launch_count += 1


class WindowGraph(GraphLaunches):

    def __init__(self, inputs, arena, forward):
        super().__init__(inputs[0].device)
        self.inputs = tuple(x.clone() for x in inputs)
        self.hits = 0
        self.graph = torch.npu.NPUGraph()
        # Reuse the warmup scratch during capture. Every operation (including
        # torch input preparation) runs on the current worker stream.
        with arena.activate(), self.on_stream(), torch_npu_launch_batch():
            forward(*self.inputs)
        with torch.npu.graph(self.graph), arena.activate(), self.on_stream(), torch_npu_graph_capture():
            self.output = forward(*self.inputs)
        self.arena = arena

    def first_output(self):
        # Graph capture uses the same scratch as warmup. Publish the result
        # produced by the same executable that serves subsequent requests.
        self.graph.replay()
        return self.output.clone()

    def replay(self, inputs):
        for stable, live in zip(self.inputs, inputs):
            stable.copy_(live)
        self.graph.replay()
        self.hits += 1
        return self.output.clone()

    def close(self):
        torch.npu.synchronize(self.device)
        self.graph.reset()
        self.arena.clear()
