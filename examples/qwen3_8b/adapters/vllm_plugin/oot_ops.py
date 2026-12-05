# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Model-scoped vLLM operators. Other models keep the platform's registrations."""

from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from .torch_ops import project, swiglu


class Qwen3SiluAndMul(SiluAndMul):
    pass


@CustomOp.register_oot(name="Qwen3SiluAndMul")
class PyAscSiluAndMul(Qwen3SiluAndMul):

    def forward_native(self, x):
        return swiglu(x)

    forward_oot = forward_native


class PyAscLinearMethod(UnquantizedLinearMethod):
    """Convert a loaded BF16 projection once to the layout read by Cube."""

    def __init__(self, *, after_norm=False):
        super().__init__()
        self.after_norm = after_norm

    def process_weights_after_loading(self, layer):
        from kernels.gemm.prefill_matmul import pack_nz

        layer.weight.data = pack_nz(layer.weight.data)

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Qwen3-8B projections are bias-free")
        return project(x, layer.weight, self.after_norm)


class PyAscPanelMethod(PyAscLinearMethod):

    def process_weights_after_loading(self, layer):
        from kernels.gemm.panel_projection import PANEL_CONFIG, pack_weight
        panel = PANEL_CONFIG[layer.weight.size(0)][0]
        layer.weight.data = pack_weight(layer.weight.data, panel)

    def apply(self, layer, x, bias=None):
        from .torch_ops import panel_project
        if bias is not None:
            raise ValueError("Qwen3 projections are bias-free")
        return panel_project(x, layer.weight, self.after_norm)


class PyAscPanelHeadMethod(UnquantizedLinearMethod):
    verified = None

    def process_weights_after_loading(self, layer):
        from kernels.gemm.group_head import pack_head
        self.verified = None
        layer.weight.data = pack_head(layer.weight.data)

    def apply(self, layer, x, bias=None):
        from .torch_ops import panel_head
        if bias is not None:
            raise ValueError("Qwen3 vocabulary projection is bias-free")
        if self.verified is not None:
            import torch

            hidden, logits, row = self.verified
            self.verified = None
            # vLLM gathers the hidden row into new storage before projecting.
            # Check its contents, including after a rejected draft or a new request.
            if (x.shape == hidden[row:row + 1].shape and x.dtype == hidden.dtype and x.device == hidden.device
                    and not torch.npu.is_current_stream_capturing() and torch.equal(x, hidden[row:row + 1])):
                if row + 1 < len(hidden):
                    self.verified = (hidden, logits, row + 1)
                return logits[row:row + 1].clone()
        return panel_head(x, layer.weight)
