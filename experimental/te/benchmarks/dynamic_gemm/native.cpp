/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "tensor_api/tensor.h"

using namespace asc::te;

// Native reference for tutorial 13: same layouts, allocation bounds, math and
// resource handoff. All dimensions must be in [1, 32], checked by the harness.
extern "C" __global__ __aicore__ void dynamic_extent_gemm(
    __gm__ half* a, __gm__ half* b, __gm__ half* c, int32_t m, int32_t n, int32_t k)
{
    init_soc_state();
    auto gm_a = make_tensor(make_mem_ptr(a), make_frame_layout<nd_ext_layout_ptn>(m, k));
    auto gm_b = make_tensor(make_mem_ptr(b), make_frame_layout<nd_ext_layout_ptn>(k, n));
    auto gm_c = make_tensor(make_mem_ptr(c), make_frame_layout<nd_ext_layout_ptn>(m, n));
    using HalfTile = layout_trait<half, Std::Int<16>>;
    auto l1_a = make_tensor(make_mem_ptr<location::l1, half>(0), make_frame_layout<nz_layout_ptn, HalfTile>(m, k));
    auto l1_b = make_tensor(make_mem_ptr<location::l1, half>(2048), make_frame_layout<nz_layout_ptn, HalfTile>(k, n));
    auto l0_a = make_tensor(make_mem_ptr<location::l0a, half>(0), make_frame_layout<nz_layout_ptn, HalfTile>(m, k));
    auto l0_b = make_tensor(make_mem_ptr<location::l0b, half>(0), make_frame_layout<zn_layout_ptn, HalfTile>(k, n));
    auto l0_c = make_tensor(
        make_mem_ptr<location::l0c, float>(0),
        make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>(m, n));

    mutex<pipe_t::PIPE_MTE2> load(0);
    mutex<pipe_t::PIPE_MTE1> stage(0);
    mutex<pipe_t::PIPE_M> compute(0);
    mutex<pipe_t::PIPE_FIX> store(0);
    {
        lock_guard guard(load);
        copy(make_copy(copy_gm_to_l1{}), l1_a, gm_a);
        copy(make_copy(copy_gm_to_l1{}), l1_b, gm_b);
    }
    {
        lock_guard guard(stage);
        copy(make_copy(copy_l1_to_l0a{}), l0_a, l1_a);
        copy(make_copy(copy_l1_to_l0b{}), l0_b, l1_b);
    }
    {
        lock_guard guard(compute);
        auto params = asc::te::mmad_params{
            static_cast<uint16_t>(m), static_cast<uint16_t>(n), static_cast<uint16_t>(k), unit_flag_mode::disable,
            true};
        asc::te::mmad(make_mmad(mmad_operation{}).with(params), l0_c, l0_a, l0_b);
    }
    {
        lock_guard guard(store);
        copy(make_copy(copy_l0c_to_gm{}), gm_c, l0_c);
    }
}
