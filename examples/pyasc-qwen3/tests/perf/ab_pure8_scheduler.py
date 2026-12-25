# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run paired Pure 8B services on an allocated Linux device with the frozen measure.py client."""
import argparse
from contextlib import contextmanager, suppress
import gzip
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

SAMPLE = Path(__file__).resolve().parents[2]
LAYER2 = ("code/c8_in1024_out256", "seed17/c16_in1024_out256", "code/c32_in1024_out256", "code/c8_in4096_out128")


@contextmanager
def service(model, arm, log):
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    url = f"http://{host}:{port}"
    cmd = [sys.executable, "-m", "adapters.vllm_plugin.serve", str(model), "--host", host, "--port", str(port)]
    if arm == "balanced":
        cmd += ["--additional-config", json.dumps({"pyasc_pure_ttft_policy": arm})]
    env = os.environ.copy()
    env.pop("PYASC_CAUSAL_DRAFT", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SAMPLE), env.get("PYTHONPATH"))))
    with log.open("x") as stream:
        proc = subprocess.Popen(cmd, cwd=SAMPLE, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 1800
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=2):
                        break
                except OSError:
                    time.sleep(2)
            else:
                raise RuntimeError(f"service failed to become ready, see {log}")
            yield url
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def read_case(folder):
    metrics = json.loads((folder / "result.json").read_text())
    with gzip.open(folder / "requests.json.gz") as stream:
        rows = json.load(stream)
    tokens = {r["index"]: (r["input_sha256"], r["output_ids"]) for r in rows}
    if len(tokens) != len(rows) or len(rows) != metrics["requests"]:
        raise ValueError(f"missing or duplicate requests in {folder}")
    return metrics, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path, help="directory with measure.py and inputs.json.gz")
    parser.add_argument("--out", required=True, type=Path, help="fresh results directory")
    parser.add_argument("--full", action="store_true", help="use all 11 cases")
    args = parser.parse_args()
    inputs = args.audit / "inputs.json.gz"
    with gzip.open(inputs) as stream:
        manifest = json.load(stream)["cases"]
    cases = list(manifest) if args.full else LAYER2
    client = args.audit / "measure.py"
    if not client.is_file() or len(manifest) != 11 or any(c not in manifest for c in cases):
        parser.error("expected the frozen measure.py and 11-case manifest")
    args.out.mkdir(parents=True)
    failures = []
    for arm in ("default", "balanced"):
        log = args.out / f"{arm}.log"
        with service(args.model.resolve(), arm, log) as url:
            cmd = [
                sys.executable,
                str(client), "--model",
                str(args.model.resolve()), "--url", url, "--out",
                str(args.out / arm), "--inputs",
                str(inputs)
            ]
            for name in cases:
                cmd.extend(("--case", name))
            subprocess.run(cmd, check=True)
        text = log.read_text(errors="replace")
        if ("Enabled PyAsc balanced Pure 8B scheduling" in text) != (arm == "balanced"):
            failures.append(f"unexpected scheduler policy, check loaded source in {log}")
        _, marker, live = text.partition("Warmed 24 equal-prompt graphs")
        if not marker or "Captured PyAsc prefill" in live or "Captured ragged attention" in live:
            failures.append(f"check warmup and live graph captures in {log}")

    print("case                         default -> balanced TTFT ms / output tok/s")
    for name in cases:
        a, ref = read_case(args.out / "default" / name)
        b, test = read_case(args.out / "balanced" / name)
        print(f"{name:28} {a['ttft_ms']:.1f}/{a['out_tok_s']:.1f} -> {b['ttft_ms']:.1f}/{b['out_tok_s']:.1f}")
        if ref != test or len(ref) != 4 * manifest[name]["bs"]:
            failures.append(f"{name} input, output token IDs or request counts differ")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
