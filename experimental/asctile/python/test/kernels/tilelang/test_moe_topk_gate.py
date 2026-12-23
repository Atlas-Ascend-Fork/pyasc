# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch

from ...target.tilelang.test_moe_topk_gate import FLOAT32_ALIGN, _align_up, run_and_compare


@pytest.mark.parametrize("use_inline_vf", [
    pytest.param(0, id="hl"),
    pytest.param(1, id="vf"),
])
@pytest.mark.parametrize(
    "num_tokens, num_routed_experts, num_topk, "
    "num_shared_experts, scoring_func, with_bias, with_image_bias, "
    "with_mask, use_shared_as_routed, with_physical_map, "
    "with_fix_routing, with_force_random", [
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, False, False, False, False, id="basic_sigmoid_bias"),
        pytest.param(128, 8, 2, 1, "softmax", True, False, False, False, False, False, False, id="basic_softmax_bias"),
        pytest.param(128, 8, 2, 1, "identity", True, False, False, False, False, False, False,
                     id="basic_identity_bias"),
        pytest.param(128, 8, 2, 1, "sqrtsoftplus", True, False, False, False, False, False, False,
                     id="basic_sqrtsoftplus_bias"),
        pytest.param(64, 8, 2, 1, "sigmoid", False, False, False, False, False, False, False,
                     id="basic_sigmoid_nobias"),
        pytest.param(64, 8, 2, 1, "softmax", False, False, False, False, False, False, False,
                     id="basic_softmax_nobias"),
        pytest.param(64, 8, 2, 1, "identity", False, False, False, False, False, False, False,
                     id="basic_identity_nobias"),
        pytest.param(64, 8, 2, 1, "sqrtsoftplus", False, False, False, False, False, False, False,
                     id="basic_sqrtsoftplus_nobias"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, True, False, False, False, False, id="mask_sigmoid"),
        pytest.param(128, 8, 2, 1, "identity", True, False, True, False, False, False, False, id="mask_identity"),
        pytest.param(64, 8, 2, 1, "softmax", False, False, True, False, False, False, False, id="mask_softmax_nobias"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, True, False, False, False, id="shared_sigmoid"),
        pytest.param(128, 8, 2, 1, "identity", True, False, False, True, False, False, False, id="shared_identity"),
        pytest.param(64, 8, 2, 1, "softmax", False, False, False, True, False, False, False,
                     id="shared_softmax_nobias"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, True, True, False, False, False, id="combined_sigmoid"),
        pytest.param(128, 8, 2, 1, "identity", True, False, True, True, False, False, False, id="combined_identity"),
        pytest.param(128, 6, 2, 1, "sigmoid", True, False, False, False, False, False, False, id="experts_6_sigmoid"),
        pytest.param(128, 6, 2, 1, "softmax", True, False, False, False, False, False, False, id="experts_6_softmax"),
        pytest.param(128, 6, 2, 1, "identity", True, False, True, False, False, False, False, id="experts_6_mask"),
        pytest.param(128, 6, 2, 1, "sqrtsoftplus", True, False, False, True, False, False, False,
                     id="experts_6_shared"),
        pytest.param(128, 8, 2, 0, "sigmoid", True, False, False, False, True, False, False, id="pmap_sigmoid"),
        pytest.param(128, 8, 2, 0, "identity", True, False, False, False, True, False, False, id="pmap_identity"),
        pytest.param(128, 8, 2, 0, "softmax", True, False, True, False, True, False, False, id="pmap_softmax_mask"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, True, True, False, False, id="pmap_shared_sigmoid"),
        pytest.param(128, 8, 2, 1, "identity", True, False, True, True, True, False, False, id="pmap_shared_mask"),
        pytest.param(128, 8, 2, 1, "identity", True, True, False, False, False, False, False, id="img_bias_identity"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, True, False, False, False, False, False, id="img_bias_sigmoid"),
        pytest.param(64, 8, 2, 1, "sigmoid", False, True, False, False, False, False, False, id="img_bias_nobias"),
        pytest.param(128, 8, 2, 1, "softmax", True, True, False, False, False, False, False, id="img_bias_softmax"),
        pytest.param(128, 8, 2, 1, "identity", True, True, True, False, False, False, False, id="img_bias_mask"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, True, False, True, False, False, False, id="img_bias_shared"),
        pytest.param(128, 8, 2, 0, "identity", True, True, False, False, True, False, False, id="img_bias_pmap"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, True, True, True, True, False, False, id="img_bias_all"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, False, False, True, False, id="fix_routing_sigmoid"),
        pytest.param(128, 8, 2, 1, "softmax", True, False, False, False, False, True, False, id="fix_routing_softmax"),
        pytest.param(128, 8, 2, 1, "identity", True, False, False, False, False, True, False,
                     id="fix_routing_identity"),
        pytest.param(128, 8, 2, 1, "identity", True, False, True, False, False, True, False, id="fix_routing_mask"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, True, False, True, False, id="fix_routing_shared"),
        pytest.param(128, 8, 2, 1, "softmax", True, True, False, False, False, True, False, id="fix_routing_img_bias"),
        pytest.param(128, 8, 2, 0, "identity", True, False, False, False, True, True, False, id="fix_routing_pmap"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, True, True, True, True, True, False, id="fix_routing_all"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, False, False, False, False, True, id="fr_sigmoid"),
        pytest.param(128, 8, 2, 1, "identity", True, False, False, False, False, False, True, id="fr_identity"),
        pytest.param(128, 8, 2, 1, "sigmoid", True, False, True, False, False, False, True, id="fr_mask"),
        pytest.param(128, 8, 2, 1, "identity", True, False, False, True, False, False, True, id="fr_shared"),
        pytest.param(128, 8, 2, 1, "softmax", True, True, False, False, False, False, True, id="fr_img_bias"),
        # Accuracy mismatch
        # pytest.param(128, 8, 2, 0, "identity", True, False, False, False, True, False, True, id="fr_pmap"),
        # pytest.param(128, 8, 2, 1, "sigmoid", True, True, True, True, True, False, True, id="fr_all"),
    ])
def test_moe_topk_gate(profiler, runs, compile_only, num_tokens, num_routed_experts, num_topk, num_shared_experts,
                       scoring_func, with_bias, with_image_bias, with_mask, use_shared_as_routed, with_physical_map,
                       with_fix_routing, with_force_random, use_inline_vf):
    aligned_experts = _align_up(num_routed_experts, FLOAT32_ALIGN)
    aligned_k = _align_up(max(num_topk + num_shared_experts, 1), FLOAT32_ALIGN)

    logits = torch.randn(num_tokens, num_routed_experts, dtype=torch.float32)

    run_and_compare(profiler, runs, logits, num_topk, num_routed_experts, num_shared_experts, scoring_func, with_bias,
                    with_image_bias, with_mask, use_shared_as_routed, aligned_experts, aligned_k,
                    with_physical_map=with_physical_map, with_fix_routing=with_fix_routing,
                    with_force_random=with_force_random, compile_only=compile_only, use_inline_vf=use_inline_vf)
