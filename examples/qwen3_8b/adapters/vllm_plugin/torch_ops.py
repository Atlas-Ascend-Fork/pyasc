# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from kernels.activation.fused_swiglu import fused_swiglu
from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm, supports_packed_norm


def launch_context():
    if torch.npu.is_current_stream_capturing():
        return torch_npu_graph_capture()
    return torch_npu_launch_batch(synchronize=False)


@torch.library.custom_op("pyasc_qwen3::swiglu", mutates_args=(), device_types="npu")
def swiglu(x: torch.Tensor) -> torch.Tensor:
    with launch_context():
        return fused_swiglu(x)


@swiglu.register_fake
def _(x):
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


@torch.library.custom_op("pyasc_qwen3::attention", mutates_args=("output", ), device_types="npu")
def qwen_attention(packed: torch.Tensor, positions: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
                   rope: torch.Tensor, layer_name: str, output: torch.Tensor) -> None:
    from .attention_backend import attention

    with launch_context():
        attention(packed, positions, qw, kw, rope, layer_name, output)


@qwen_attention.register_fake
def _(packed, positions, qw, kw, rope, layer_name, output):
    return None


@torch.library.custom_op("pyasc_qwen3::project", mutates_args=(), device_types="npu")
def project(x: torch.Tensor, w: torch.Tensor, after_norm: bool = False) -> torch.Tensor:
    from kernels.gemm.decode_gemv import decode_matmul
    from kernels.gemm.prefill_matmul import prefill_matmul

    with launch_context():
        if 0 < len(x) <= 64:
            return decode_matmul(x, w, nz=True)
        return prefill_matmul(x, w, nz=True, packed_input=after_norm and supports_packed_norm(len(x)))


@project.register_fake
def _(x, w, after_norm=False):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op("pyasc_qwen3::mlp", mutates_args=(), device_types="npu")
def mlp(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, after_norm: bool = False,
        panel_gate: bool = False) -> torch.Tensor:
    from models.qwen3_8b.prefill_fwd import feed_forward

    with launch_context():
        return feed_forward(x, gate_up, down, nz=True, packed_input=after_norm and supports_packed_norm(len(x)),
                            panel_gate=panel_gate)


@mlp.register_fake
def _(x, gate_up, down, after_norm=False, panel_gate=False):
    return x.new_empty((x.shape[0], down.shape[0]))


@torch.library.custom_op("pyasc_qwen3::add_norm", mutates_args=(), device_types="npu")
def add_norm(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor,
             before_projection: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    with launch_context():
        return fused_add_rmsnorm(x, residual, w, packed_output=before_projection and supports_packed_norm(len(x)))


@add_norm.register_fake
def _(x, residual, w, before_projection=False):
    return torch.empty_like(x), torch.empty_like(residual)


@torch.library.custom_op("pyasc_qwen3::embed", mutates_args=(), device_types="npu")
def embed(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from kernels.embedding import embedding

    with launch_context():
        return embedding(w, ids)


@embed.register_fake
def _(ids, w):
    return w.new_empty((*ids.shape, 4096))


@torch.library.custom_op("pyasc_qwen3::panel_project", mutates_args=(), device_types="npu")
def panel_project(x: torch.Tensor, w: torch.Tensor, after_norm: bool = False) -> torch.Tensor:
    from kernels.gemm.panel_projection import serving_projection

    with launch_context():
        return serving_projection(x, w, packed_input=after_norm and supports_packed_norm(len(x)))


@panel_project.register_fake
def _(x, w, after_norm=False):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.custom_op("pyasc_qwen3::panel_head", mutates_args=(), device_types="npu")
def panel_head(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from kernels.gemm.group_head import head

    with launch_context():
        return head(x, w)


@panel_head.register_fake
def _(x, w):
    return x.new_empty((x.size(0), w.size(0)))
