# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Summarize a completed EvalScope run without including generated reasoning."""

import argparse
import json
from pathlib import Path


def read_items(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    by_index = {row["index"]: row for row in rows}
    if len(rows) != 30 or set(by_index) != set(range(30)):
        raise ValueError(f"Expected each index from 0 through 29 exactly once in {path}")
    return by_index


def summarize(run, model, dataset):
    filename = f"{dataset}_default.jsonl"
    reviews = read_items(run / "reviews" / model / filename)
    predictions = read_items(run / "predictions" / model / filename)
    report = json.loads((run / "reports" / model / f"{dataset}.json").read_text(encoding="utf-8"))
    samples = []
    for index in sorted(reviews):
        score = reviews[index]["sample_score"]["score"]
        output = predictions[index]["model_output"]
        correct = score["value"]["acc"]
        if score["status"] != "success" or correct not in (0, 1) or output["error"]:
            raise ValueError(f"Incomplete model response or review at {dataset}[{index}]")
        samples.append({
            "index": index,
            "correct": bool(correct),
            "answer": score["extracted_prediction"],
            "output_tokens": output["usage"]["output_tokens"],
            "finish_reason": output["choices"][0]["stop_reason"],
        })
    metric, = [m for m in report["metrics"] if m["identity"]["name"] == "accuracy"]
    hits = sum(item["correct"] for item in samples)
    if (metric["num"], metric["num_correct"]) != (len(samples), hits):
        raise ValueError(f"Review counts disagree with the EvalScope report for {dataset}")
    return {"correct": hits, "total": len(samples), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Timestamped directory containing the EvalScope reports")
    parser.add_argument("--model", default="Qwen3-8B", help="Name of the directory under reports/")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {name: summarize(args.run, args.model, name) for name in ("aime24", "aime25")}
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, score in results.items():
        print(f"{name} {score['correct']}/{score['total']} ({score['correct'] / score['total']:.2%})")


if __name__ == "__main__":
    main()
