#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Attach msprof op_summary device durations to an ir_optimization report."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np


def stats(values):
    return {
        "count": len(values),
        "min_us": min(values),
        "median_us": statistics.median(values),
        "mean_us": statistics.fmean(values),
        "p95_us": float(np.percentile(values, 95)),
        "max_us": max(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="directory containing compare.py's report.json")
    parser.add_argument("--profile", type=Path, required=True, help="msprof output root")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report_path = args.artifacts / "report.json"
    report = json.loads(report_path.read_text())
    csv_files = sorted(args.profile.glob("**/op_summary*.csv"))
    if not csv_files:
        raise RuntimeError(f"no op_summary CSV under {args.profile}")
    rows = []
    for path in csv_files:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    for sample, sample_report in report["samples"].items():
        kernel = sample_report["kernel"]
        for label, variant in sample_report["variants"].items():
            symbol = kernel + ("_ir_opt" if label == "optimized" else "")
            matching = [
                float(row["Task Duration(us)"])
                for row in rows
                if (row.get("Op Name") or row.get("Name") or "") == symbol
            ]
            cursor = 0
            variant["device_by_case"] = {}
            for case in sample_report["cases"]:
                count = case["launches_per_variant"]
                block = matching[cursor:cursor + count]
                if len(block) != count:
                    raise RuntimeError(f"{sample}/{symbol}/{case['name']}: expected {count} task rows, "
                                       f"found {len(block)} at offset {cursor} of {len(matching)}")
                cursor += count
                measured = block[1 + report["warmup"]:]
                if len(measured) != report["repeat"]:
                    raise RuntimeError(f"{sample}/{symbol}/{case['name']}: incorrect measured row count")
                variant["device_by_case"][case["name"]] = stats(measured)
            if cursor != len(matching):
                raise RuntimeError(f"{sample}/{symbol}: {len(matching) - cursor} unexpected task rows")
        for case in sample_report["cases"]:
            name = case["name"]
            baseline = sample_report["variants"]["baseline"]["device_by_case"][name]["median_us"]
            optimized = sample_report["variants"]["optimized"]["device_by_case"][name]["median_us"]
            case["baseline_median_us"] = baseline
            case["optimized_median_us"] = optimized
            case["median_reduction_percent"] = (baseline - optimized) / baseline * 100.0
            case["baseline_over_optimized_median_ratio"] = baseline / optimized
    output = args.output or args.artifacts / "summary.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                sample: [{
                    key: value
                    for key, value in case.items()
                    if key in ("name", "baseline_median_us", "optimized_median_us", "median_reduction_percent")
                }
                         for case in data["cases"]]
                for sample, data in report["samples"].items()
            }, indent=2))


if __name__ == "__main__":
    main()
