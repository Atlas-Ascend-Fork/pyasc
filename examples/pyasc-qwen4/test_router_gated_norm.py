# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated, Qwen4MoeTextTopKRouter

from gated_norm import gated_norm
from router import router_forward


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("normalize", [True, False])
def test_router_ties(normalize):
    # Rows cover ties inside top-8, at rank 8/9, below rank 8, and a unique ordering.
    scores = torch.full((5, 256), -20.0)
    scores[0].zero_()
    scores[1, [5, 38, 69, 100, 131, 162, 193, 224, 255]] = 2
    scores[2, :10] = torch.tensor([9, 8, 7, 6, 5, 4, 3, 2, 2, 1])
    scores[3, :10] = torch.tensor([9, 8, 8, 6, 5, 4, 3, 2, 1, 0])
    scores[4, :10] = torch.arange(10, 0, -1)
    model = SimpleNamespace(top_k=8, num_experts=256, norm_topk_prob=normalize, hidden_dim=2048)
    weight = torch.zeros((256, 2048), dtype=torch.bfloat16)
    weight[:, :len(scores)] = scores.T
    model.weight = weight.npu()
    hidden = torch.eye(len(scores), 2048, dtype=torch.bfloat16).npu()
    for x in (hidden, hidden[:1], hidden[:0]):
        got = router_forward(model, x)
        expected = Qwen4MoeTextTopKRouter.forward(model, x)
        for observed, reference in zip(got, expected):
            torch.testing.assert_close(observed, reference, atol=0, rtol=0)


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_delta_output_gate_and_norm(activation):
    torch.manual_seed(47)
    norm = Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation=activation).bfloat16().npu()
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
    x = torch.randn(4, 128, 2, dtype=torch.bfloat16).npu()[..., 0]
    x[0].zero_()
    x[1].mul_(0.0001)
    z = torch.randn_like(x)
    z[:, :3] = torch.tensor([-100., 0., 100.], device=x.device, dtype=x.dtype)
    for hidden, gate in ((x, z), (x[:0], z[:0])):
        actual = gated_norm(norm, hidden, gate)
        expected = norm(hidden, gate)
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-6)


def test_rms_reduction_rounding():
    # A zero sigmoid input gives an exact 0.5 gate and isolates RMS rounding.
    torch.manual_seed(417)
    x = (torch.randn(1024, 128) * 0.02).bfloat16().npu()
    z = torch.zeros_like(x)
    norm = Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation="sigmoid").bfloat16().npu()
    with torch.no_grad():
        norm.weight.copy_(torch.randn(128).bfloat16().npu())
    torch.testing.assert_close(gated_norm(norm, x, z), norm(x, z), rtol=0, atol=0)
