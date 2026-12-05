# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Print recorded ops, source locations and tensor signatures as tab-separated rows."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="A generate.py JSON trace or compressed set of named cases")
    parser.add_argument("--case")
    parser.add_argument("--phase", choices=["prefill_setup", "prefill", "decode", "between_forwards"])
    parser.add_argument("--backend", choices=["dispatch", "pyasc"])
    parser.add_argument("--op", help="Substring of the operator or kernel name")
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt", encoding="utf-8") as f:
        cases = json.load(f)
    if "records" in cases:
        cases = {args.trace.stem: cases}
    if args.case and args.case not in cases:
        parser.error(f"Available cases: {', '.join(cases)}")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("case", "phase", "backend", "op", "site", "calls", "args", "kwargs", "output"))
    for name, trace in cases.items():
        if args.case and name != args.case:
            continue
        for row in trace["records"]:
            if args.phase and row["phase"] != args.phase or args.backend and row["backend"] != args.backend:
                continue
            if args.op and args.op not in row["op"]:
                continue
            writer.writerow([
                name, row["phase"], row["backend"], row["op"], row["site"], row["count"],
                *(json.dumps(row[key], separators=(",", ":")) for key in ("args", "kwargs", "output"))
            ])


if __name__ == "__main__":
    main()
