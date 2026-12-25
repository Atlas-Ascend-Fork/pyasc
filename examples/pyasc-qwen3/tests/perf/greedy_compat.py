# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture actual streaming greedy token IDs for the seed-17 replay dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from threading import local
import time
from urllib.request import Request, urlopen
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_serve import CASES

SEED17_CASES_SHA256 = "2b64af49a76519957fb5a0f508246bdc28f292046e313967c8adda24e9534854"


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def capture_request(base, model, prompt, expected_input, expected_output, request_id):
    body = dict(model=model, prompt=prompt, temperature=0, max_tokens=expected_output, seed=17, ignore_eos=True,
                stream=True, return_token_ids=True)
    request = Request(
        base.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Request-Id": request_id})
    start = time.monotonic_ns()
    prompt_ids, ids, events, text = None, [], [], []
    finish = response_id = None
    done = False
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            data = json.loads(payload)
            if "error" in data:
                raise RuntimeError(data["error"])
            if response_id is not None and response_id != data["id"]:
                raise ValueError(f"{request_id}: response ID changed")
            response_id = data["id"]
            for choice in data["choices"]:
                if choice["index"] != 0:
                    raise ValueError(f"{request_id}: unexpected choice")
                if choice.get("prompt_token_ids") is not None:
                    current = choice["prompt_token_ids"]
                    if prompt_ids is not None and prompt_ids != current:
                        raise ValueError(f"{request_id}: prompt IDs changed")
                    prompt_ids = current
                group = choice.get("token_ids") or []
                if group:
                    events.append([time.monotonic_ns(), len(group)])
                    ids.extend(group)
                text.append(choice.get("text") or "")
                finish = choice.get("finish_reason") or finish
    valid_prompt = bool(prompt_ids) and (expected_input is None or len(prompt_ids) == expected_input)
    if not done or finish != "length" or not valid_prompt or len(ids) != expected_output:
        raise ValueError(
            f"{request_id}: incomplete stream, finish={finish}, lengths={len(prompt_ids or [])}/{len(ids)}")
    if isinstance(prompt, list) and prompt_ids != prompt:
        raise ValueError(f"{request_id}: submitted and returned prompt IDs differ")
    return dict(request=request_id, response=response_id, start_ns=start, end_ns=time.monotonic_ns(),
                prompt_ids=prompt_ids, ids=ids, text="".join(text), events=events, finish_reason=finish,
                stream_done=done)


def select_cases(selected):
    cases = {"c{}_in{}_out{}".format(*case): case for case in CASES}
    if selected and set(selected) - cases.keys():
        raise ValueError("unknown case")
    return {name: case for name, case in cases.items() if not selected or name in selected}


def capture(args):
    dataset = read(args.dataset)
    digest = hashlib.sha256(json.dumps(dataset["cases"], sort_keys=True).encode()).hexdigest()
    if dataset["seed"] != 17 or dataset["dataset_sha256"] != digest or digest != SEED17_CASES_SHA256:
        raise ValueError("expected the verified seed-17 benchmark prompts")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "dataset.json", dict(sha256=digest, seed=17))
    prefix = uuid.uuid4().hex
    for key, (c, p, o) in select_cases(args.case).items():
        prompts = dataset["cases"][key]
        if len(prompts) != 4 * c:
            raise ValueError(f"incomplete dataset for {key}")
        for i in range(2):
            capture_request(args.base_url, args.model, prompts[i], p, o, f"{prefix}-{key}-warmup{i}")
        lane = local()

        def run(i):
            row = capture_request(args.base_url, args.model, prompts[i], p, o, f"{prefix}-{key}-i{i}")
            row.update(index=i, predecessor=getattr(lane, "previous", None))
            lane.previous = i
            return row

        with ThreadPoolExecutor(max_workers=c) as pool:
            rows = list(pool.map(run, range(len(prompts))))
        save(args.output / (key + ".json"), rows)
        print(key, len(rows), "requests", flush=True)


def compare_case(left, right, case):
    c, p, o = case
    if len(left) != 4 * c or len(right) != len(left):
        raise ValueError("invalid request count")
    differences = []
    equal_positions = 0
    for index, (a, b) in enumerate(zip(left, right)):
        if a["index"] != index or b["index"] != index or a["prompt_ids"] != b["prompt_ids"]:
            raise ValueError(f"request {index}: mismatched identity or input")
        if len(a["prompt_ids"]) != p or len(a["ids"]) != o or len(b["ids"]) != o:
            raise ValueError(f"request {index}: invalid sequence length")
        equal_positions += sum(x == y for x, y in zip(a["ids"], b["ids"]))
        for j, (x, y) in enumerate(zip(a["ids"], b["ids"])):
            if x != y:
                common = a["prompt_ids"] + a["ids"][:j]
                differences.append(
                    dict(index=index, output_index=j, reference_id=x, candidate_id=y,
                         history_sha256=hashlib.sha256(json.dumps(common).encode()).hexdigest()))
                break
    return dict(requests=len(left), equal_requests=len(left) - len(differences), positions=len(left) * o,
                equal_positions=equal_positions, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--dataset", type=Path, required=True)
    cap.add_argument("--base-url", required=True)
    cap.add_argument("--model", default="Qwen3-8B")
    cmp = sub.add_parser("compare")
    cmp.add_argument("--reference", type=Path, required=True)
    cmp.add_argument("--candidate", type=Path, required=True)
    for action in (cap, cmp):
        action.add_argument("--case", action="append")
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "capture":
        capture(args)
        return 0
    if read(args.reference / "dataset.json") != read(args.candidate / "dataset.json"):
        raise ValueError("dataset manifests differ")
    cases = {
        k: compare_case(read(args.reference / (k + ".json")), read(args.candidate / (k + ".json")), case)
        for k, case in select_cases(args.case).items()
    }
    save(args.output, cases)
    return int(any(item["differences"] for item in cases.values()))


if __name__ == "__main__":
    raise SystemExit(main())
