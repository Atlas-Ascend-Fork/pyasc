# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Guard the sample's target, verifier and optional draft against fused operator fallbacks."""
import ast
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1]
TORCH_COMPUTE = {
    "addmm",
    "argmax",
    "baddbmm",
    "bmm",
    "einsum",
    "embedding",
    "layer_norm",
    "linear",
    "matmul",
    "mm",
    "multinomial",
    "rms_norm",
    "scaled_dot_product_attention",
    "silu",
    "softmax",
    "topk",
}
HIGH_LEVEL = (
    "aclnn",
    "atb.",
    "torch.ops.atb.",
    "torch.ops.npu.",
    "torch.ops.npu_ext.",
    "torch_npu.npu_",
    "torch_npu.contrib.",
    "asc.adv.",
    "asc.lib.",
    "asc.Matmul",
    "asc.MatMul",
    "asc.SoftMax",
    "asc.RmsNorm",
    "asc.FlashAttention",
    "torch.nn.Linear",
    "torch.nn.Embedding",
    "torch.nn.RMSNorm",
    "transformers.AutoModel",
    "vllm_ascend.sample.rejection_sampler.",
)


def qualified(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return qualified(node.value, aliases) + "." + node.attr
    return ""


def forbidden_calls(source):
    tree = ast.parse(source)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split(".")[0]] = item.name if item.asname else item.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            yield node.lineno, "@"
        if isinstance(node, ast.Call):
            name = qualified(node.func, aliases)
            leaf = name.rsplit(".", 1)[-1]
            torch_op = name.startswith("torch.") and leaf in TORCH_COMPUTE
            tensor_op = isinstance(node.func,
                                   ast.Attribute) and leaf in {"argmax", "matmul", "mm", "bmm", "softmax", "topk"}
            if torch_op or tensor_op or name.startswith(HIGH_LEVEL):
                yield node.lineno, name


def test_forward_sources_use_primitive_operators():
    found = []
    for directory in ("adapters", "kernels", "models"):
        for source in sorted((SAMPLE / directory).rglob("*.py")):
            for line, name in forbidden_calls(source.read_text(encoding="utf8")):
                found.append(f"{source.relative_to(SAMPLE)}:{line} {name}")
    assert not found, "\n".join(found)


def test_scan_recognizes_aliased_and_tensor_calls():
    source = """from torch.nn.functional import linear as projection
from torch.nn.functional import scaled_dot_product_attention as attention
import asc as dsl
import torch_npu as accelerator
projection(x, w)
attention(q, k, v)
dsl.FlashAttention(q, k, v)
accelerator.npu_rms_norm(x, w)
x.argmax(-1)
x @ w
"""
    assert [name for _, name in forbidden_calls(source)] == [
        "torch.nn.functional.linear",
        "torch.nn.functional.scaled_dot_product_attention",
        "asc.FlashAttention",
        "torch_npu.npu_rms_norm",
        "x.argmax",
        "@",
    ]
