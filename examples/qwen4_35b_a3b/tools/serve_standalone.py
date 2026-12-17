# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Serve greedy text and single-turn multimodal requests on one Ascend NPU."""

import argparse
import base64
import json
import queue
import socket
import threading
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoProcessor

from qwen4_35b_a3b.model.inference import generate_tokens
from qwen4_35b_a3b.model.loader import install_pyasc, load_model
from qwen4_35b_a3b.model.multimodal import TokenStreamer
from qwen4_35b_a3b.model.prompt import media_inputs


@dataclass
class Request:
    ids: list[int]
    steps: int
    ignore_eos: bool
    features: dict = field(default_factory=dict)
    output: queue.Queue = field(default_factory=queue.Queue)


class Engine:

    def __init__(self, args):
        self.args = args
        self.processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.model = load_model(args.model, eager=args.backend == "pyasc")
        if args.backend == "pyasc":
            install_pyasc(self.model)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.queue = queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        torch.npu.set_device(0)
        pending = None
        while True:
            first = pending or self.queue.get()
            pending = None
            batch = [first]
            width = len(first.ids)
            deadline = time.monotonic() + self.args.batch_wait_ms / 1000
            while len(batch) < self.args.max_batch_size:
                try:
                    item = self.queue.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                width = max(width, len(item.ids))
                if (item.steps != first.steps or item.ignore_eos != first.ignore_eos
                        or width * (len(batch) + 1) > self.args.max_batch_tokens):
                    pending = item
                    break
                batch.append(item)
            try:
                self.run_batch(batch)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                for req in batch:
                    req.output.put(exc)
            finally:
                for req in batch:
                    req.output.put(None)

    @torch.inference_mode()
    def run_batch(self, batch):
        width = max(len(req.ids) for req in batch)
        ids = torch.full((len(batch), width), self.model.generation_config.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, req in enumerate(batch):
            ids[i, -len(req.ids):] = torch.tensor(req.ids)
            mask[i, -len(req.ids):] = 1
        inputs = {"input_ids": ids.npu(), "attention_mask": mask.npu()}
        if any("mm_token_type_ids" in r.features for r in batch):
            types = torch.zeros_like(ids)
            for i, req in enumerate(batch):
                if "mm_token_type_ids" in req.features:
                    types[i, -len(req.ids):] = req.features["mm_token_type_ids"][0]
            inputs["mm_token_type_ids"] = types.npu()
        for name in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            parts = [req.features[name] for req in batch if name in req.features]
            if parts:
                inputs[name] = torch.cat(parts).npu()
        finished = set()

        def emit(tokens):
            for i, (req, token) in enumerate(zip(batch, tokens, strict=True)):
                if i in finished:
                    continue
                req.output.put(token)
                if not req.ignore_eos and token in self.eos:
                    finished.add(i)
                    req.output.put(None)

        first = batch[0]
        if self.args.backend == "pyasc":
            generate_tokens(self.model, inputs, first.steps, stop_at_eos=not first.ignore_eos, on_token=emit)
        else:
            eos = [] if first.ignore_eos else self.model.generation_config.eos_token_id
            self.model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=first.steps, eos_token_id=eos,
                                streamer=TokenStreamer(emit))


def chat_features(processor, messages):
    if not isinstance(messages, list) or len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("The standalone sample accepts one user message")
    parts = messages[0]["content"]
    if isinstance(parts, str):
        parts = [{"type": "text", "text": parts}]
    files = {"image": [], "video": []}
    content = []
    with TemporaryDirectory() as folder:
        for i, part in enumerate(parts):
            tag = part["type"]
            if tag == "text":
                content.append({"type": "text", "text": part["text"]})
                continue
            if tag not in ("image_url", "video_url"):
                raise ValueError("Expected text, image_url or video_url")
            kind = tag.removesuffix("_url")
            header, encoded = part[tag]["url"].split(",", 1)
            if not header.startswith(f"data:{kind}/") or not header.endswith(";base64"):
                raise ValueError("Expected an inline base64 media URL")
            path = Path(folder, f"item-{i}")
            path.write_bytes(base64.b64decode(encoded, validate=True))
            files[kind].append(str(path))
            content.append({"type": kind, kind: str(path)})
        return media_inputs(processor, "", files["image"], files["video"], content=content)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def json_reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self.json_reply(
                200, {"object": "list", "data": [{"id": self.server.engine.args.served_model_name, "object": "model"}]})
        elif self.path == "/health":
            self.json_reply(200, {"status": "ok"})
        else:
            self.json_reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            self.json_reply(404, {"error": "Unknown endpoint"})
            return
        engine = self.server.engine
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if data["model"] != engine.args.served_model_name or data.get("temperature", 0) != 0:
                raise ValueError("Expected the served model and temperature 0")
            features = {}
            if chat:
                features = chat_features(engine.processor, data["messages"])
                ids = features.pop("input_ids")[0].tolist()
                features.pop("attention_mask", None)
            else:
                prompt = data["prompt"]
                ids = engine.tokenizer.encode(prompt, add_special_tokens=False) if isinstance(prompt, str) else prompt
            if not isinstance(ids, list) or not ids or any(
                    type(i) is not int or not 0 <= i < len(engine.tokenizer) for i in ids):
                raise ValueError("Expected a text prompt or a list of token IDs")
            steps = int(data.get("max_completion_tokens", data.get("max_tokens", 16)))
            if steps < 1 or len(ids) + steps > engine.args.max_model_len:
                raise ValueError("Request exceeds the configured context or output length")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self.json_reply(400, {"error": str(exc)})
            return
        req = Request(ids, steps, bool(data.get("ignore_eos", False)), features)
        engine.queue.put(req)
        stream = data.get("stream", False)
        ident = "cmpl-" + uuid.uuid4().hex
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        tokens, text = [], ""
        kind = "text_completion"
        if chat:
            kind = "chat.completion.chunk" if stream else "chat.completion"
        base = {"id": ident, "object": kind, "created": int(time.time()), "model": engine.args.served_model_name}

        def event(obj):
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()

        try:
            while (item := req.output.get()) is not None:
                if isinstance(item, Exception):
                    if stream:
                        event({"error": str(item)})
                    else:
                        self.json_reply(500, {"error": str(item)})
                    return
                tokens.append(item)
                if stream:
                    decoded = engine.tokenizer.decode(tokens, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False).rstrip("\ufffd")
                    delta = decoded[len(text):]
                    text = decoded
                    piece = {"delta": {"content": delta}} if chat else {"text": delta}
                    event({**base, "choices": [{"index": 0, **piece, "token_ids": [item], "finish_reason": None}]})
            usage = {
                "prompt_tokens": len(ids), "completion_tokens": len(tokens), "total_tokens": len(ids) + len(tokens)
            }
            reason = "stop" if tokens and not req.ignore_eos and tokens[-1] in engine.eos else "length"
            decoded = engine.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            final = decoded[len(text):] if stream else decoded
            if not chat:
                piece = {"text": final}
            elif stream:
                piece = {"delta": {"content": final}}
            else:
                piece = {"message": {"role": "assistant", "content": final}}
            choice = {"index": 0, **piece, "finish_reason": reason}
            if stream:
                event({**base, "choices": [choice]})
                event({**base, "choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                if data.get("return_token_ids"):
                    choice["token_ids"] = tokens
                    base["prompt_token_ids"] = ids
                self.json_reply(200, {**base, "choices": [choice], "usage": usage})
        except (BrokenPipeError, ConnectionResetError):
            return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=("pyasc", "transformers"), default="pyasc")
    p.add_argument("--served-model-name", default="Qwen4-35B-A3B")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-batch-size", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=8192, help="Maximum padded input tokens per batch")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--batch-wait-ms", type=float, default=4)
    args = p.parse_args()
    if min(args.max_batch_size, args.max_batch_tokens, args.max_model_len) < 1 or args.batch_wait_ms < 0:
        p.error("Invalid batch or context limits")
    engine = Engine(args)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.engine = engine
        print(f"Serving {args.served_model_name} on {args.host}:{args.port} using {args.backend}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
