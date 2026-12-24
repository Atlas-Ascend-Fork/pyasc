# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Offline vLLM 0.23 single-card B/Z/C diagnostic. Run only on a reserved card.

  python tests/perf/profile_sync_bubble.py --model /path/to/8B --device 0 \
      --draft-model /path/to/0.6B --output baseline.json
  Repeat with --fast and a different --output. Use the same --additional-config.

Each worker owns a single in-process engine. No HTTP, SSH or per-step profiler
synchronization. A packet's NPU event times and the host wall spans overlap.
The exposed interval is a target-stream gap proxy, not a hardware idle counter.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from threading import local
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class Step:

    def __init__(self, output, bs, elapsed):
        self.us = defaultdict(float, CPU_sched=elapsed)
        self.counts = defaultdict(int)
        self.rows = output.total_num_scheduled_tokens
        scheduled = output.num_scheduled_tokens
        drafts = output.scheduled_spec_decode_tokens
        self.steady = (len(scheduled) == bs and not output.scheduled_new_reqs and not output.finished_req_ids
                       and all(count == 1 + len(drafts.get(req, ())) for req, count in scheduled.items()))
        self.begin = self.end = None
        self.transfers = []
        self.small = None
        self.fast = False

    def report(self, previous):

        def elapsed(a, b):
            return 1000 * a.elapsed_time(b)

        u = self.us
        h2d = sum(elapsed(a, b) for direction, a, b, _ in self.transfers if direction == "H2D")
        # Only a nonblocking copy on the target stream has clean in-stream
        # boundaries. A blocking .tolist() also includes the host's wakeup.
        async_d2h = sum(elapsed(a, b) for direction, a, b, same in previous.transfers if direction == "D2H" and same)
        gap = elapsed(previous.end, self.begin)
        draft_span = elapsed(*previous.small) if previous.small else 0
        wait = u["blocking_read"] + u["event_wait"]
        return dict(rows=self.rows, fast=self.fast, CPU_sched=u["CPU_sched"], CPU_prep=u["execute"] - u["forward"],
                    CPU_update_states=u["states"], CPU_allocate_slots=u["allocate"], CPU_InputBatch=u["batch"],
                    CPU_BlockTable=u["table"], CPU_draft_update=u["draft_update"], CPU_forward_submit=u["forward"],
                    CPU_input_prep=u["inputs"], H2D=h2d, NPU_exec=elapsed(self.begin, self.end), D2H_wait=wait,
                    CPU_propose=u["propose"],
                    CPU_post=u["sample"] + u["update"] + u["async_output"] + u["draft_update"] - u["propose"] - wait,
                    CPU_sched_update=u["update"], CPU_bookkeeping=u["bookkeeping"], CPU_async_output=u["async_output"],
                    CPU_copy_submit=u["H2D_submit"], H2D_calls=self.counts["H2D"], D2H_calls=self.counts["D2H"],
                    H2D_bytes=self.counts["H2D_bytes"], D2H_bytes=self.counts["D2H_bytes"], prior_async_D2H=async_d2h,
                    prior_small_span=draft_span, target_gap=gap,
                    exposed_host_bubble_ms=max(0., gap - h2d - async_d2h - draft_span) / 1000)


class Timeline(ExitStack):
    """Match scheduler outputs by identity so queued B batches cannot shift timers."""

    def __init__(self, torch, scheduler, runner, bs, batch_queue=None):
        super().__init__()
        self.torch, self.scheduler, self.runner, self.bs = torch, scheduler, runner, bs
        self.steps, self.pending, self.async_steps = [], {}, {}
        # Async B may still have a warmup batch awaiting scheduler bookkeeping.
        # Exclude only those outputs already queued when the trace began.
        self.warmup_outputs = {id(entry[1]) for entry in (batch_queue or ())}
        self.context = local()
        self.last_update = self.executing = None
        self.alloc_us = 0.
        self.copy_depth = self.in_proposal = 0
        self.async_classes = set()

    @property
    def active(self):
        return getattr(self.context, "step", None)

    @active.setter
    def active(self, row):
        self.context.step = row

    def wrap(self, obj, name, hook):
        original = getattr(obj, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            return hook(original, *args, **kwargs)

        self.enter_context(patch.object(obj, name, wrapped))
        return wrapped

    def mark(self):
        event = self.torch.npu.Event(enable_timing=True)
        event.record()
        return event

    @staticmethod
    def timed(step, key, fn, *args, **kw):
        start = perf_counter_ns()
        try:
            return fn(*args, **kw)
        finally:
            step.us[key] += (perf_counter_ns() - start) / 1000

    def schedule(self, fn, *args, **kw):
        self.alloc_us = 0.
        start = perf_counter_ns()
        output = fn(*args, **kw)
        row = Step(output, self.bs, (perf_counter_ns() - start) / 1000)
        row.us["allocate"] = self.alloc_us
        self.steps.append(row)
        self.pending[id(output)] = row
        return output

    def allocate(self, fn, *args, **kw):
        start = perf_counter_ns()
        result = fn(*args, **kw)
        self.alloc_us += (perf_counter_ns() - start) / 1000
        return result

    def update(self, fn, scheduler_output, *args, **kw):
        if id(scheduler_output) in self.warmup_outputs:
            self.warmup_outputs.remove(id(scheduler_output))
            return fn(scheduler_output, *args, **kw)
        row = self.pending.pop(id(scheduler_output))
        self.last_update = row
        return self.timed(row, "update", fn, scheduler_output, *args, **kw)

    def execute(self, fn, scheduler_output, *args, **kw):
        row = self.executing = self.active = self.pending[id(scheduler_output)]
        self.stream = self.torch.npu.current_stream()
        try:
            return self.timed(row, "execute", fn, scheduler_output, *args, **kw)
        finally:
            self.active = None

    def sample(self, fn, *args, **kw):
        row = self.active = self.executing
        try:
            result = self.timed(row, "sample", fn, *args, **kw)
            if hasattr(result, "get_output"):
                self.async_steps[id(result)] = row
                if type(result) not in self.async_classes:
                    self.wrap(type(result), "get_output", self.async_output)
                    self.async_classes.add(type(result))
            return result
        finally:
            self.active = None

    def async_output(self, fn, obj, *args, **kw):
        row = self.async_steps.pop(id(obj))
        self.context.async_row = row
        try:
            return self.timed(row, "async_output", fn, obj, *args, **kw)
        finally:
            self.context.async_row = None

    def forward(self, fn, *args, **kw):
        row = self.active
        row.begin = self.mark()
        return self.timed(row, "forward", fn, *args, **kw)

    def replay(self, fn, *args, **kw):
        row = self.active
        # The normal verifier stages descriptors *inside* _model_forward.
        # Only the direct path skips that method and the runner's _sample.
        row.fast = row.begin is None
        row.begin = self.mark()
        if row.fast:
            result = self.timed(row, "forward", fn, *args, **kw)
            row.end = self.mark()
            return result
        return fn(*args, **kw)

    def sampled(self, fn, *args, **kw):
        result = fn(*args, **kw)
        self.active.end = self.mark()
        return result

    def propose(self, fn, *args, **kw):
        self.in_proposal += 1
        try:
            return self.timed(self.active, "propose", fn, *args, **kw)
        finally:
            self.in_proposal -= 1

    def small_propose(self, fn, *args, **kw):
        start = self.mark()
        result = fn(*args, **kw)
        self.active.small = start, self.mark()
        return result

    def transfer(self, method, fn, tensor, *args, **kw):
        row = self.active
        if row is None or self.copy_depth or self.in_proposal:
            return fn(tensor, *args, **kw)
        src = tensor
        blocking = not kw.get("non_blocking", False)
        if method == "copy_":
            src = args[0] if args else kw.get("src")
            dst = tensor.device.type
            if len(args) > 1:
                blocking = not args[1]
        elif method == "to":
            target = args[0] if args else kw.get("device")
            if isinstance(target, self.torch.Tensor):
                target = target.device
            dst = str(target).split(":")[0]
            if len(args) > 2 and isinstance(args[2], bool):
                blocking = not args[2]
        else:
            dst = "cpu"
        source = src.device.type
        if (source, dst) not in (("cpu", "npu"), ("npu", "cpu")):
            return fn(tensor, *args, **kw)
        direction = "H2D" if source == "cpu" else "D2H"
        self.copy_depth += 1
        try:
            same = self.torch.npu.current_stream() == self.stream
            start = self.mark()
            key = "blocking_read" if direction == "D2H" and blocking and row.end is not None else direction + "_submit"
            result = self.timed(row, key, fn, tensor, *args, **kw)
            row.transfers.append((direction, start, self.mark(), same and not blocking))
            row.counts[direction] += 1
            row.counts[direction + "_bytes"] += src.numel() * src.element_size()
            return result
        finally:
            self.copy_depth -= 1

    def install(self):
        from functools import partial

        r, s = self.runner, self.scheduler
        self.wrap(s, "schedule", self.schedule)
        manager = getattr(s, "kv_cache_manager", None)
        if hasattr(manager, "allocate_slots"):
            self.wrap(manager, "allocate_slots", self.allocate)
        self.wrap(s, "update_from_output", self.update)
        self.wrap(
            s, "update_draft_token_ids", lambda fn, *a, **k: self.timed(self.last_update, "draft_update", fn, *a, **k)
            if self.last_update else fn(*a, **k))
        self.wrap(r, "execute_model", self.execute)
        self.wrap(r, "sample_tokens", self.sample)
        self.wrap(r, "_model_forward", self.forward)
        self.wrap(r, "_sample", self.sampled)
        for name, key in (("_update_states", "states"), ("_prepare_inputs", "inputs"), ("_bookkeeping_sync",
                                                                                        "bookkeeping")):
            original = getattr(r, name)
            hook = self.wrap(r, name, lambda fn, *a, key=key, **k: self.timed(self.active, key, fn, *a, **k))
            if hasattr(original, "_can_use_fast_path"):
                hook._can_use_fast_path = original._can_use_fast_path
        # These are nested spans, not additional costs to sum into prep.
        batch = getattr(r, "input_batch", None)
        table = getattr(batch, "block_table", None)
        for obj, key, methods in (
            (batch, "batch", ("add_request", "remove_request", "condense", "refresh_metadata",
                              "update_req_spec_token_ids", "swap_states")),
            (table, "table", ("append_row", "add_row", "move_row", "swap_row", "commit_block_table")),
            (getattr(r, "_pyasc_fast_step", None), "inputs", ("prepare", )),
        ):
            for name in methods:
                if hasattr(obj, name):
                    self.wrap(
                        obj, name, lambda fn, *a, key=key, **k: self.timed(self.active, key, fn, *a, **k)
                        if self.active else fn(*a, **k))
        drafter = getattr(r, "drafter", None)
        if drafter is not None:
            self.wrap(drafter, "propose", self.propose)
            if drafter.small_draft is not None:
                self.wrap(drafter.small_draft, "propose", self.small_propose)
            graphs = r._model_forward.__wrapped__.graphs
            for key, entry in list(graphs.items()):
                self.callback(graphs.__setitem__, key, entry)
                graphs[key] = (Replay(entry[0], self), *entry[1:])
        for name in ("copy_", "to", "cpu", "tolist", "item"):
            self.wrap(self.torch.Tensor, name, partial(self.transfer, name))
        for owner in (self.torch.npu.Event, getattr(self.torch.npu, "Stream", None), self.torch.npu):
            if hasattr(owner, "synchronize"):
                self.wrap(owner, "synchronize", self.event_wait)

    def event_wait(self, fn, *args, **kw):
        async_row = getattr(self.context, "async_row", None)
        row = async_row or self.active
        if (row is None or row.end is None or getattr(self.context, "in_wait", False)
                or (async_row is None and (self.in_proposal or self.copy_depth))):
            return fn(*args, **kw)
        self.context.in_wait = True
        try:
            return self.timed(row, "event_wait", fn, *args, **kw)
        finally:
            self.context.in_wait = False

    def results(self, skip):
        self.torch.npu.synchronize()
        pairs = [(a, b) for a, b in zip(self.steps, self.steps[1:]) if a.steady and b.steady]
        if not pairs[skip:]:
            raise RuntimeError("No consecutive full decode batches. Increase --tokens or reduce --skip.")
        if any(s.begin is None or s.end is None for pair in pairs for s in pair):
            raise RuntimeError("Missing vLLM 0.23 model or sampling hook")
        return [b.report(a) for a, b in pairs[skip:]]


class Replay:

    def __init__(self, graph, timeline):
        self.graph, self.timeline = graph, timeline

    def replay(self):
        return self.timeline.replay(self.graph.replay)


def summarize(rows):
    result = {}
    for key in rows[0]:
        values = sorted(float(row[key]) for row in rows)
        result[key] = dict(mean=mean(values), median=median(values), p95=values[(95 * len(values) - 1) // 100])
    return result


def engine_args(args, spec):
    from adapters.vllm_plugin.serve import serve_command
    from vllm.config import CompilationConfig

    argv = [args.model, "--additional-config", json.dumps(args.additional_config)]
    if spec:
        argv += ["--speculative-config", '{"method":"ngram"}']
    cmd, _ = serve_command(argv, CompilationConfig._attention_ops)

    def option(name):
        return cmd[cmd.index("--" + name) + 1]

    return dict(model=args.model, worker_cls=option("worker-cls"), scheduler_cls=option("scheduler-cls"),
                additional_config=json.loads(option("additional-config")), async_scheduling=not spec,
                compilation_config=json.loads(option("compilation-config")), enforce_eager=spec,
                speculative_config=json.loads(option("speculative-config")) if spec else None, max_model_len=int(
                    option("max-model-len")), gpu_memory_utilization=float(option("gpu-memory-utilization")),
                max_num_seqs=32, max_num_batched_tokens=4608, dtype="bfloat16", seed=17, enable_prefix_caching=False,
                distributed_executor_backend="uni")


def source_inventory(core, runner):
    """Identify installed hook owners, including inherited and interposed methods."""
    from importlib.metadata import version
    import inspect

    result = {
        "versions": {name: version(name)
                     for name in ("vllm", "vllm-ascend", "torch", "torch-npu")}, "VLLM_VERSION":
        os.getenv("VLLM_VERSION"), "hooks": {}
    }
    for obj, names in (
        (core, ("step", "step_with_batch_queue", "post_step")),
        (core.scheduler, ("schedule", "_update_after_schedule", "update_from_output", "update_draft_token_ids")),
        (runner, ("execute_model", "_update_states", "_prepare_inputs", "_model_forward", "_sample",
                  "_bookkeeping_sync", "sample_tokens", "propose_draft_token_ids", "take_draft_token_ids")),
        (runner.input_batch, ("refresh_metadata", "update_req_spec_token_ids")),
    ):
        for name in names:
            for owner in (obj, *type(obj).__mro__):
                if name not in vars(owner):
                    continue
                fn = vars(owner)[name]
                if not inspect.isroutine(fn):
                    fn = fn.__call__
                try:
                    lines, start = inspect.getsourcelines(fn)
                    result["hooks"][fn.__qualname__] = dict(file=inspect.getsourcefile(fn), line=start,
                                                            sha256=hashlib.sha256("".join(lines).encode()).hexdigest())
                except (TypeError, OSError, AttributeError):
                    pass
    return result


def run(args):
    from adapters.vllm_plugin.serve import configure_vllm_version

    configure_vllm_version()
    import torch
    import torch_npu  # noqa: F401
    import vllm
    from vllm import LLM, SamplingParams
    from adapters.vllm_plugin import register

    if not vllm.__version__.startswith("0.23.0"):
        raise RuntimeError("This profiler targets vLLM 0.23.0")
    register()
    spec = args.worker == "spec"
    engine = LLM(**engine_args(args, spec))
    client = engine.llm_engine.engine_core
    core = getattr(client, "engine_core", client)
    driver = core.model_executor.driver_worker
    runner = getattr(driver, "worker", driver).model_runner
    if runner.use_async_scheduling == spec:
        raise RuntimeError("Unexpected scheduling mode")
    if spec and args.fast and not hasattr(runner, "_pyasc_fast_step"):
        raise RuntimeError("Fast step was requested but is unavailable in this runner")
    inventory = source_inventory(core, runner)
    proposer = runner.drafter.propose if spec else None
    prompt = "def count_values(values):\n    counts = {}\n    for value in values:\n        "
    tokenizer = engine.get_tokenizer()
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    # With pure repetition, C can accept 63 drafts at a time and finish
    # before a full batch exists. Keep the original stress case selectable.
    suffix = []
    if args.prompt_style == "explain":
        suffix = tokenizer.encode(
            "\n\n# Review the code above. Explain how to count frequencies in a stream of values. "
            "Discuss two algorithms, their time and space complexity, and how to handle an "
            "unbounded stream. Include a worked example and Python code.\n\nExplanation:\n", add_special_tokens=False)
    reports = []
    for mode in args.modes:
        if (mode != "B") != spec:
            continue
        if spec:
            runner.drafter.propose = (
                lambda sampled_token_ids, *a, **k: [[] for _ in sampled_token_ids]) if mode == "Z" else proposer
        for bs in args.bs:
            body = (prefix * (1 + args.length // len(prefix)))[1:args.length - len(suffix)]
            prompts = [dict(prompt_token_ids=[1000 + i] + body + suffix) for i in range(bs)]

            def generate(tokens):
                params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=tokens, detokenize=False)
                return engine.generate(prompts, params, use_tqdm=False)

            generate(8)
            with Timeline(torch, core.scheduler, runner, bs, getattr(core, "batch_queue", None)) as trace:
                trace.install()
                results = generate(args.tokens)
            rows = trace.results(args.skip)
            ids = [list(req.outputs[0].token_ids) for req in results]
            if len(ids) != bs or any(len(tokens) != args.tokens for tokens in ids):
                raise RuntimeError("Incomplete decode")
            summary = summarize(rows)
            report = dict(mode=mode, bs=bs, steps=len(rows), summary=summary, rows=rows, inventory=inventory,
                          token_ids=ids, token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
            print(json.dumps({k: v
                              for k, v in report.items()
                              if k not in ("rows", "inventory", "token_ids")}), flush=True)
            reports.append(report)
    args.part.write_text(json.dumps(reports), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", type=int, required=True,
                        help="0 uses the existing logical device mapping. Nonzero selects a physical card.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draft-model")
    parser.add_argument("--modes", choices=list("BZC"), nargs="+", default=list("BZC"))
    parser.add_argument("--bs", type=int, choices=(1, 8, 32), nargs="+", default=[1, 8, 32])
    parser.add_argument("--length", type=int, choices=(1024, 4096), default=1024)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--prompt-style", choices=("explain", "repeat"), default="explain")
    parser.add_argument("--skip", type=int, default=2)
    parser.add_argument("--additional-config", type=json.loads, default={})
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--worker", choices=("plain", "spec"), help=argparse.SUPPRESS)
    parser.add_argument("--part", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.skip < 0 or args.tokens <= args.skip + 2 or args.device < 0:
        parser.error("Expected nonnegative device and skip, with enough tokens to profile")
    if args.length == 4096 and 32 in args.bs:
        parser.error("32 x 4096 exceeds single-card KV capacity. Select --bs 1 8.")
    if args.output.exists():
        parser.error("Choose a new output file")
    args.additional_config["pyasc_fast_spec_step"] = args.fast
    if args.worker:
        return run(args)

    import tempfile
    reports = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, modes in (("plain", "B"), ("spec", "ZC")):
            if not set(modes).intersection(args.modes):
                continue
            env = dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="0", PYASC_OPS="1", VLLM_NO_USAGE_STATS="1",
                       HF_HUB_OFFLINE="1")
            if args.device:
                env["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)
            env.pop("PYASC_CAUSAL_DRAFT", None)
            if args.draft_model and kind == "spec":
                env["PYASC_CAUSAL_DRAFT"] = args.draft_model
            part = Path(tmp) / (kind + ".json")
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", kind, "--part",
                            str(part)], env=env, check=True)
            reports.extend(json.loads(part.read_text(encoding="utf8")))
    mismatch = [bs for bs in args.bs if len({r["token_sha256"] for r in reports if r["bs"] == bs}) > 1]
    with args.output.open("x", encoding="utf8") as f:
        json.dump(
            dict(options=vars(args), units="us unless _ms, bytes, calls, rows or fast", mismatched_bs=mismatch,
                 reports=reports), f, default=str, indent=2)
    if mismatch:
        raise SystemExit(f"Greedy token mismatch at bs={mismatch}")


if __name__ == "__main__":
    main()
