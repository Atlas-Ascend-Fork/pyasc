# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Time the compact verifier commit in isolation on a single NPU."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def benchmark(bs, iters):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch
    from kernels.verified_sampling import commit_greedy_pairs

    # Use the same fixed 32-request capacity as PackedStep in the 8B profiler.
    selected = torch.arange(512, dtype=torch.int32, device="npu")
    tokens = torch.zeros_like(selected)
    ends = torch.zeros(32, dtype=torch.int32, device="npu")
    header = torch.tensor([bs, bs, 64 + bs, 0], dtype=torch.int32, device="npu")
    pairs = torch.empty(32, 2, dtype=torch.int32, device="npu")
    host = torch.empty(bs, 2, dtype=torch.int32, pin_memory=True)
    ends[:bs].copy_(selected[:bs] + 1)

    def commit():
        commit_greedy_pairs(selected, tokens, ends, header, pairs)

    with torch_npu_launch_batch():
        commit()
    graph = torch.npu.NPUGraph()
    start = perf_counter()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        commit()
    capture_us = (perf_counter() - start) * 1e6
    for drafts in (0, 7):
        # Change acceptance lengths across replays, including all-accept and first rejection.
        for shift in range(drafts + 1):
            ids, stops, expected = [], [], []
            for row in range(bs):
                begin = len(ids)
                accepted = (row + shift) % (drafts + 1)
                ids.append(0)
                ids.extend(begin + i if i < accepted else -1 for i in range(drafts))
                stops.append(len(ids))
                expected.append([accepted, begin + accepted])
            tokens[:len(ids)].copy_(torch.tensor(ids, dtype=torch.int32))
            ends[:bs].copy_(torch.tensor(stops, dtype=torch.int32))
            header[1] = len(ids)
            graph.replay()
            host.copy_(pairs[:bs])
            if host.tolist() != expected:
                raise AssertionError((bs, drafts, shift, host.tolist(), expected))
        samples = []
        for _ in range(5):
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) * 1000 / iters)
        host.copy_(pairs[:bs])
        if host.tolist() != expected:
            raise AssertionError("Repeated commit changed results")
        print(
            json.dumps(
                dict(bs=bs, drafts=drafts, checked_pairs=bs * (drafts + 1), bit_exact=True, capture_host_us=capture_us,
                     replay_us=median(samples), samples_us=samples, d2h_bytes=host.numel() * host.element_size(),
                     iters=iters)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    import asc.runtime.config as config

    torch.npu.set_device(args.device)
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    with torch.inference_mode():
        for batch in (1, 8, 32):
            benchmark(batch, args.iters)
