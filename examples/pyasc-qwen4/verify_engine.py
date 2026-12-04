# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the installed vLLM plugin with overlapping and repeated text requests."""

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def check_transformers(model_path, path, save_tokens, save_logits=None):
    import torch
    from checkpoint import load_checkpoint

    model = load_checkpoint(model_path)
    cases = json.loads(path.read_text())
    mismatches = []
    reference = {}
    with torch.inference_mode():
        for name, case in cases.items():
            tokens = torch.tensor([case["prompt"]], dtype=torch.long, device="npu")
            cache = None
            generated = []
            scores = []
            for _ in case["output"]:
                output = model(input_ids=tokens, cache=cache, use_cache=True, logits_to_keep=1)
                cache = output.cache
                if save_logits:
                    scores.append(output.logits[0, -1].detach().cpu())
                tokens = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(tokens.item())
            print(f"{name}: Transformers={generated}, engine={case['output']}", flush=True)
            first = next((i for i, (x, y) in enumerate(zip(generated, case["output"])) if x != y), None)
            if first is not None:
                mismatches.append(f"{name} at output {first + 1}")
            case["output"] = generated
            if save_logits:
                reference[name] = {"prompt": case["prompt"], "logits": torch.stack(scores)}
    if save_logits:
        torch.save(reference, save_logits)
    if save_tokens:
        save_tokens.write_text(json.dumps(cases) + "\n")
    if mismatches:
        raise AssertionError("First greedy differences: " + ", ".join(mismatches))


class GreedyLogits:
    """Check the unsampled full vocabulary, including after a prefix-cache hit."""

    def __init__(self, reference, cold_trace=None):
        import torch
        self.reference = torch.load(reference, map_location="cpu", weights_only=True)
        self.requests = {}
        self.checked = set()
        self.expected = set()
        self.rows = []
        self.cold_trace = cold_trace
        self.prefix_errors = []

    def add(self, internal_id, name, prompt, steps):
        case = name.removesuffix("-repeat")
        if case not in ("a", "b"):
            return
        record = self.reference[case]
        if list(prompt) != record["prompt"] or steps != len(record["logits"]):
            raise ValueError(f"Input or output length differs from logits reference for {name}")
        self.requests[internal_id] = (name, len(prompt), record["logits"])
        self.expected.update((name, step) for step in range(steps))

    def install(self, stack):
        import torch
        from pyasc_qwen4.vllm_model import PyAscQwen4ForConditionalGeneration, PyAscQwen4ModelState

        prepare = PyAscQwen4ModelState.prepare_inputs
        compute = PyAscQwen4ForConditionalGeneration.compute_logits

        def capture_batch(state, batch, req_states):
            inputs = prepare(state, batch, req_states)
            self.rows = list(zip(batch.req_ids[:batch.num_reqs], batch.seq_lens[:batch.num_reqs].tolist()))
            if self.cold_trace:
                self.cold_trace.batch(self.rows, self.requests, batch.query_start_loc_np, batch.input_ids)
            return inputs

        def compare(model, *args, **kwargs):
            logits = compute(model, *args, **kwargs)
            if logits is None:
                return logits
            for row, (request, length) in enumerate(self.rows):
                if request not in self.requests:
                    continue
                name, prompt_len, reference = self.requests[request]
                step = length - prompt_len
                if step < 0:
                    continue
                actual = logits[row].detach().float().cpu()
                if self.cold_trace and name == "a" and step == 2:
                    self.cold_trace.save(actual, reference[step])
                try:
                    torch.testing.assert_close(actual, reference[step].float(), atol=0, rtol=0,
                                               msg=lambda m: f"{name}, output {step + 1}: {m}")
                except AssertionError as error:
                    if not self.cold_trace or step >= 2:
                        raise
                    self.prefix_errors.append(str(error))
                self.checked.add((name, step))
                if self.cold_trace and step < 2:
                    expected_id = reference[step].argmax().item()
                    logits[row].fill_(-torch.inf)
                    logits[row, expected_id] = 0
            return logits

        stack.enter_context(patch.object(PyAscQwen4ModelState, "prepare_inputs", capture_batch))
        stack.enter_context(patch.object(PyAscQwen4ForConditionalGeneration, "compute_logits", compare))

    def finish(self):
        if self.prefix_errors:
            raise AssertionError("\n".join(self.prefix_errors))
        if self.checked != self.expected or not self.expected:
            raise AssertionError(f"Missing full-vocabulary steps: {self.expected - self.checked}")
        print(f"Exact full-vocabulary logits: {len(self.checked)} request steps including repeats")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--save-tokens", type=Path, help="Write prompt and output token IDs for a second run")
    parser.add_argument("--compare-tokens", type=Path, help="Require identical prompt and output IDs to a saved run")
    parser.add_argument("--check-transformers", type=Path, help="Check saved engine tokens using native Transformers")
    parser.add_argument("--internal-checkpoints", action="store_true",
                        help="Exercise vllm-ascend's in-prefill DeltaNet checkpoint export")
    parser.add_argument("--trace-delta-pages", type=Path,
                        help="Capture all 30 DeltaNet layers and request turnover for separate Transformers replay")
    parser.add_argument("--save-reference-logits", type=Path, help="Save the full vocabulary at each Transformers step")
    parser.add_argument("--compare-logits", type=Path, help="Compare cold and repeated OOT requests with saved logits")
    parser.add_argument("--capture-third-step", type=Path,
                        help="Pin the first two reference IDs and save the long decode's layers, pages and logits")
    args = parser.parse_args()
    if args.capture_third_step and not args.compare_logits:
        parser.error("--capture-third-step requires --compare-logits")
    if args.save_reference_logits and not args.check_transformers:
        parser.error("--save-reference-logits requires --check-transformers")
    if args.compare_logits and (args.check_transformers or os.environ.get("PYASC_QWEN4_BACKEND", "pyasc") != "pyasc"):
        parser.error("--compare-logits requires OOT engine inference")
    if args.check_transformers:
        check_transformers(args.model, args.check_transformers, args.save_tokens, args.save_reference_logits)
        return
    if args.trace_delta_pages and os.environ.get("PYASC_QWEN4_BACKEND", "pyasc") != "pyasc":
        parser.error("--trace-delta-pages requires the PyAsc backend")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import EngineArgs, LLMEngine

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=1,
            enforce_eager=True,
            skip_tokenizer_init=True,
            trust_remote_code=True,
            language_model_only=True,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            max_num_seqs=3,
            max_model_len=3072,
            max_num_batched_tokens=1536,
            gpu_memory_utilization=0.94,
            additional_config={"gdn_internal_prefill_checkpoints": args.internal_checkpoints},
            num_gpu_blocks_override=128 if args.trace_delta_pages else None,
        ))
    try:
        check_engine(engine, args)
    finally:
        engine.engine_core.shutdown()


def check_engine(engine, args):
    from vllm import SamplingParams

    core = engine.engine_core.engine_core
    schedule = core.scheduler.schedule
    cold_trace = None
    if args.capture_third_step:
        from verify_cold_decode import ColdDecodeTrace
        cold_trace = ColdDecodeTrace(args.capture_third_step)
    logits_check = GreedyLogits(args.compare_logits, cold_trace) if args.compare_logits else None
    batches = []
    outputs = {}
    counts = Counter()
    state_requests = Counter()
    page_trace = None
    if args.trace_delta_pages:
        from verify_delta_pages import PageTrace
        page_trace = PageTrace(args.trace_delta_pages)

    def observe(*args, **kwargs):
        phases = {
            key: "prefill" if r.num_computed_tokens < r.num_prompt_tokens else "decode"
            for key, r in core.scheduler.requests.items()
        }
        if page_trace is not None:
            page_trace.live = set(phases)
        decision = schedule(*args, **kwargs)
        kinds = {phases[req_id] for req_id, count in decision.num_scheduled_tokens.items() if count}
        batches.append(kinds)
        return decision

    def submit(name, ids, steps):
        params = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True, detokenize=False)
        internal_id = engine.add_request(name, {"prompt_token_ids": ids}, params)
        if logits_check:
            logits_check.add(internal_id, name, ids, steps)

    def step():
        for result in engine.step():
            outputs[result.request_id] = result

    def finish():
        while engine.has_unfinished_requests():
            step()

    # A full reusable page, distinct request lengths and enough decode steps
    # for the scheduler to interleave the next request's prefill.
    cache = engine.vllm_config.cache_config
    page = max(cache.block_size, cache.mamba_block_size or 0)
    if page + 23 > 3072:
        raise ValueError(f"The configured 3072-token window cannot exercise a {page}-token cache page")
    a = [42 + i % 11 for i in range(page + 17)]
    b = [231 + i % 7 for i in range(41)]
    pyasc = os.environ.get("PYASC_QWEN4_BACKEND", "pyasc") == "pyasc"
    with ExitStack() as checks:
        checks.enter_context(patch.object(core.scheduler, "schedule", observe))
        if pyasc:
            from asc.runtime.launcher import Launcher
            from pyasc_qwen4 import paged_delta
            launch = Launcher.run
            run = paged_delta.run_requests

            def observed_delta(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kwargs):
                result = run(mixed, g, beta, weights, output, conv, state, starts, slots, warm, **kwargs)
                for lo, hi, restored in zip(starts, starts[1:], warm):
                    if hi > lo:
                        phase = "decode" if kwargs.get("decode") else "restored prefill" if restored else "cold prefill"
                        state_requests[phase] += 1
                state_requests["checkpoint writes"] += sum(offset > 0
                                                           for offset, _ in (kwargs.get("checkpoints") or ()))
                return result

            def counted(launcher, kernel, name, *launch_args, **kwargs):
                result = launch(launcher, kernel, name, *launch_args, **kwargs)
                counts[name] += 1
                return result

            checks.enter_context(patch.object(Launcher, "run", counted))
            checks.enter_context(patch.object(paged_delta, "run_requests", observed_delta))
            if page_trace is not None:
                page_trace.install(checks)
        if logits_check:
            logits_check.install(checks)
        if cold_trace:
            runner = core.model_executor.driver_worker.worker.model_runner
            cold_trace.install(checks, runner.model)
        submit("a", a, 6)
        while "a" not in outputs or not outputs["a"].outputs[0].token_ids:
            if not engine.has_unfinished_requests():
                raise AssertionError("Request a ended before its first token")
            step()
        submit("b", b, 3)
        finish()
        if {"prefill", "decode"} not in batches:
            raise AssertionError("Scheduler did not execute a mixed prefill/decode step")
        submit("a-repeat", a, 6)
        finish()
        submit("b-repeat", b, 3)
        finish()
        if page_trace is not None:
            submit("turnover-short", [61, 62, 63], 2)
            submit("turnover-long", [81, 82, 83, 84], 6)
            finish()
            for i in range(128):
                if page_trace.reuses and page_trace.reorders:
                    break
                submit(f"turnover-{i}", [500 + i, 90, 91], 2)
                finish()
            page_trace.finish()
    if logits_check:
        logits_check.finish()
    for name, count in (("a", 6), ("b", 3)):
        first, repeat = outputs[name], outputs[name + "-repeat"]
        if not first.finished or not repeat.finished or len(first.outputs[0].token_ids) != count:
            raise AssertionError(f"Incomplete request {name}")
        if first.outputs[0].token_ids != repeat.outputs[0].token_ids:
            raise AssertionError(f"Different tokens after request completion and reuse: {name}")
    if (outputs["a-repeat"].num_cached_tokens or 0) <= 0:
        raise AssertionError("No prefix cache hit on the repeated request")
    if pyasc:
        required = {
            "hash_rows", "lookup", "gated_rms128", "matmul_kernel", "select_groups", "softmax_rows", "conv4",
            "delta_gates32", "solve_unit64", "delta_state", "reduce_keys", "_norm", "_rotate", "route_top8", "_swiglu"
        }
        if missing := required.difference(counts):
            raise AssertionError(f"No request-time launches of {sorted(missing)}")
        if missing := {"cold prefill", "restored prefill", "decode"}.difference(state_requests):
            raise AssertionError(f"Missing DeltaNet slot transitions: {sorted(missing)}")
        if args.internal_checkpoints and not state_requests["checkpoint writes"]:
            raise AssertionError("The scheduler did not export an in-prefill DeltaNet checkpoint")
        print("Request-time PyAsc launches:", dict(counts))
        print("Request-time DeltaNet state transitions:", dict(state_requests))
    tokens = {
        name: {"prompt": list(ids), "output": list(outputs[name].outputs[0].token_ids)}
        for name, ids in (("a", a), ("b", b))
    }
    if args.save_tokens:
        args.save_tokens.write_text(json.dumps(tokens) + "\n")
    if args.compare_tokens and tokens != json.loads(args.compare_tokens.read_text()):
        raise AssertionError("Engine request tokens differ from the saved reference")
    print("Greedy output IDs:", {name: case["output"] for name, case in tokens.items()})
    print("Mixed prefill/decode passed. Repeated requests matched.", "Cached prefix tokens:",
          outputs["a-repeat"].num_cached_tokens)


if __name__ == "__main__":
    main()
