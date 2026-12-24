# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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

from .torch_ops import swiglu


class Qwen3SiluAndMul(SiluAndMul):
    pass


@CustomOp.register_oot(name="Qwen3SiluAndMul")
class PyAscSiluAndMul(Qwen3SiluAndMul):

    def forward_native(self, x):
        return swiglu(x)

    forward_oot = forward_native


class PyAscLinearMethod(UnquantizedLinearMethod):
    """Publish one checkpoint layout shared by every batch size."""

    def __init__(self, *, after_norm=False):
        super().__init__()
        self.after_norm = after_norm

    def process_weights_after_loading(self, layer):
        from kernels.gemm.pack_weight_dsl import pack_weight
        from kernels.gemm.serving_tiles import weight_panel

        weight = layer.weight.data
        panel = weight_panel(*weight.shape)
        layer.weight.data = pack_weight(weight, panel)

    def apply(self, layer, x, bias=None):
        from .torch_ops import dsl_projection

        if bias is not None:
            raise ValueError("Qwen3-8B projections are bias-free")
        return dsl_projection(x, layer.weight, self.after_norm)


PyAscPanelMethod = PyAscLinearMethod
PyAscPanelHeadMethod = PyAscLinearMethod
