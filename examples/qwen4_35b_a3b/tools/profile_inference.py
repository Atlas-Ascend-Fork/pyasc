# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture Ascend device tasks for a complete request or one inference stage."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch_npu.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

from qwen4_35b_a3b.model.inference import generate_tokens
from qwen4_35b_a3b.model.loader import install_pyasc, load_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--stage", choices=("vision", "prefill", "decode", "request"), required=True)
    p.add_argument("--image", action="append", default=[])
    p.add_argument("--video", action="append", default=[])
    p.add_argument("--input-tokens", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--decode-steps", type=int, default=8,
                   help="Cached decode steps following the first token produced by prefill")
    p.add_argument("--result-dir", type=Path, required=True)
    args = p.parse_args()
    if min(args.input_tokens, args.batch, args.decode_steps) < 1:
        p.error("Batch, input length and decode steps must be positive")
    if args.stage == "vision" and not (args.image or args.video):
        p.error("Vision profiling requires an image or video")
    if (args.image or args.video) and args.batch != 1:
        p.error("Pass multiple media files in a single profiling prompt")
    if args.result_dir.exists() and any(args.result_dir.iterdir()):
        p.error("Use a fresh result directory")
    model = load_model(args.model)
    install_pyasc(model)
    if args.image or args.video:
        from transformers import AutoProcessor
        from qwen4_35b_a3b.model.prompt import media_inputs

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        inputs = media_inputs(processor, "Describe what you see.", args.image, args.video).to("npu:0")
    else:
        rng = torch.Generator().manual_seed(17)
        ids = torch.randint(10, 10000, (args.batch, args.input_tokens), generator=rng).npu()
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    steps = 1 if args.stage == "prefill" else args.decode_steps + 1

    def run(on_token=None):
        if args.stage == "vision":
            if "pixel_values" in inputs:
                model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
            if "pixel_values_videos" in inputs:
                model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
        else:
            generate_tokens(model, inputs, steps, stop_at_eos=False, on_token=on_token)

    run()
    torch.npu.synchronize()
    profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU], record_shapes=True,
                       schedule=schedule(wait=0, warmup=0, active=1,
                                         repeat=1), on_trace_ready=tensorboard_trace_handler(str(args.result_dir)))
    started = False

    def start_capture(_=None):
        nonlocal started
        if not started:
            torch.npu.synchronize()
            profiler.start()
            started = True

    if args.stage != "decode":
        start_capture()
    try:
        run(start_capture if args.stage == "decode" else None)
        torch.npu.synchronize()
        profiler.step()
    finally:
        if started:
            profiler.stop()
    report(args.result_dir, loaded_kernel_names())


def loaded_kernel_names():
    from asc.runtime.jit import JITFunction

    return {
        obj.fn.__name__
        for name, module in tuple(sys.modules.items())
        if module is not None and name.startswith("qwen4_35b_a3b.kernels.") for obj in vars(module).values()
        if isinstance(obj, JITFunction) and "kernel_type" in obj.default_options
    }


def report(result_dir, pyasc_names):
    durations = defaultdict(float)
    counts = defaultdict(int)
    for path in result_dir.rglob("kernel_details.csv"):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = row["Name"]
                durations[name] += float(row["Duration(us)"])
                counts[name] += 1
    if not durations:
        raise RuntimeError(f"No kernel_details.csv records under {result_dir}")
    total = sum(durations.values())
    pyasc_us = sum(duration for name, duration in durations.items() if name in pyasc_names)
    pyasc_calls = sum(count for name, count in counts.items() if name in pyasc_names)
    ordered = sorted(durations, key=durations.get, reverse=True)
    summary = {
        "total_calls": sum(counts.values()),
        "total_duration_us": total,
        "pyasc_calls": pyasc_calls,
        "pyasc_duration_us": pyasc_us,
        "kernels": {
            name: {"calls": counts[name], "duration_us": durations[name], "pyasc": name in pyasc_names}
            for name in ordered
        },
    }
    (result_dir / "device_tasks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PyAsc device tasks {pyasc_calls}/{summary['total_calls']}, cumulative duration "
          f"{pyasc_us / 1000:.2f}/{total / 1000:.2f} ms ({100 * pyasc_us / total:.2f}%)")
    print("kernel\tcalls\ttotal_ms\tdevice_task_share")
    for name in ordered[:10]:
        print(f"{name}\t{counts[name]}\t{durations[name] / 1000:.2f}\t{100 * durations[name] / total:.1f}%")


if __name__ == "__main__":
    main()
