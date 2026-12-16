# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card Qwen3-14B prefill and decode with PyAsc kernels.

PyAsc kernels execute the model on the NPU. The Torch backend provides
a CPU reference for the small smoke case.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from qwen3_pyasc.adapters.ops import PyAscOps, TorchOps
from qwen3_pyasc.model.config import Qwen3Config
from qwen3_pyasc.model.runner import PyAscQwen3Runner, Qwen3Runner
from qwen3_pyasc.model.weights import LayerWeights as LayerWeights, ModelWeights as ModelWeights
from qwen3_pyasc.model.weights import SafetensorsStore as SafetensorsStore, load_weights, random_weights


def _smoke_config() -> Qwen3Config:
    return Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=64, vocab_size=256, max_position_embeddings=64,
                       rope_theta=10000.0)


def smoke(backend: str, platform: str | None, device: torch.device) -> None:
    config = _smoke_config()
    ops = TorchOps() if backend == "Torch" else PyAscOps(backend, platform, device_id=device.index)
    runner_type = Qwen3Runner if backend == "Torch" else PyAscQwen3Runner
    runner = runner_type(config, random_weights(config, device), ops, max_context=64, prefill_chunk=3)
    reference = Qwen3Runner(config, random_weights(config, torch.device("cpu")), TorchOps(), max_context=64,
                            prefill_chunk=3)
    prompt = [1, 7, 12, 5, 29]
    for step, tokens in enumerate((prompt, [11])):
        actual = runner.forward(torch.tensor([tokens], dtype=torch.int32, device=device), runner.length)
        expected = reference.forward(torch.tensor([tokens], dtype=torch.int32), reference.length)
        torch.testing.assert_close(actual.float().cpu(), expected.float(), rtol=3e-2, atol=3e-2)
        print(f"step {step}: PyAsc/Torch logits match; argmax={int(actual.argmax())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local HuggingFace Qwen3-14B safetensors directory")
    parser.add_argument("--backend", choices=("Model", "NPU", "Torch"), default="Model")
    parser.add_argument("--platform", help="PyAsc SoC name, for example Ascend910B1")
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument('--weight-layout', choices=('auto', 'oi', 'io', 'nz'), default='auto',
                        help='NPU full-width inference defaults to one-time BF16 NZ prepacking')
    parser.add_argument('--numerics', choices=('native', 'hf'), default=None,
                        help='Select the BF16 numerical mode (full-width NPU default: hf)')
    parser.add_argument("--prompt-ids", default="1,2,3", help="comma-separated token IDs")
    parser.add_argument("--prompt", help="text prompt; requires locally installed transformers/tokenizer")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="run a two-layer synthetic model against Torch")
    args = parser.parse_args()

    if args.backend == "NPU":
        import torch_npu  # noqa: F401  # Registers the npu device with PyTorch.
        torch.npu.set_device(args.device)
        device = torch.device(f"npu:{args.device}")
    else:
        device = torch.device("cpu")
    if args.smoke:
        smoke(args.backend, args.platform, device)
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --smoke is set")
    config = Qwen3Config.from_checkpoint(args.checkpoint)
    ops = TorchOps() if args.backend == "Torch" else PyAscOps(args.backend, args.platform,
                                                              device_id=args.device if args.backend == "NPU" else None)
    max_context = min(args.max_context, config.max_position_embeddings)
    runner_type = Qwen3Runner if args.backend == "Torch" else PyAscQwen3Runner
    layout = args.weight_layout
    if layout == 'auto':
        layout = ('nz' if args.backend == 'NPU' and config.head_dim == 128 and config.hidden_size % 256 == 0
                  and config.intermediate_size % 256 == 0 else 'oi')
    if args.backend == 'Torch' and layout != 'oi':
        parser.error('The Torch numeric reference requires ordinary OI weights')
    options = {} if args.backend == 'Torch' else dict(numerics=args.numerics)
    if args.prompt is not None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True, trust_remote_code=False)
        prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    else:
        prompt_ids = [int(part.strip()) for part in args.prompt_ids.split(",") if part.strip()]
        tokenizer = None
    if runner_type is PyAscQwen3Runner:
        if not prompt_ids or args.max_new_tokens < 1 or len(prompt_ids) + args.max_new_tokens > max_context:
            parser.error('prompt and requested output must fit max_context')
        options['kv_capacity'] = len(prompt_ids) + args.max_new_tokens - 1
    join_gate_up = (args.backend == 'NPU' and layout == 'nz'
                    and (args.numerics or os.environ.get('PYASC_NUMERICS', 'hf')) == 'hf')
    runner = runner_type(
        config, load_weights(args.checkpoint, config, device, projection_layout=layout, join_gate_up=join_gate_up), ops,
        max_context=max_context, prefill_chunk=args.prefill_chunk, **options)
    if hasattr(runner, 'paged'):
        print('numerical mode:', runner.paged.numerics)
    generated = runner.generate(prompt_ids, args.max_new_tokens)
    print("generated token IDs:", generated)
    if tokenizer is not None:
        print("generated text:", tokenizer.decode(generated, skip_special_tokens=True))
    if hasattr(runner, 'close'):
        runner.close()


if __name__ == "__main__":
    main()
