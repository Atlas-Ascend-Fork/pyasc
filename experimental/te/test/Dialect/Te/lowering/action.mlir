// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc | FileCheck %s

// Action-op lowering (Task 11): void call_opaque ops.
//
// The operand tensors are the real cube shapes the route table admits
// (GM/ND -> L1/NZ for the copy, L0A/NZ x L0B/ZN -> L0C for the mmad); a
// placeholder tensor would now be rejected by the te.copy / te.mmad verifiers.

!gm_nd = !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_zn = !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!copy_gm2l1 = !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
!mma = !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>

// CHECK-LABEL: func.func @actions
// CHECK: emitasc.call_opaque "copy"(%arg0, %arg2, %arg1) : ({{.*}}) -> ()
// CHECK: emitasc.call_opaque "mmad"(%arg6, %arg5, %arg3, %arg4) : ({{.*}}) -> ()
// CHECK: emitasc.call_opaque "PyAscTeSetL2CacheHint" template_args [#emitc.opaque<"cache_mode::disable">](%arg1) : ({{.*}}) -> ()
func.func @actions(
    %ca: !copy_gm2l1,
    %gm: !gm_nd,
    %l1: !l1_nz,
    %l0a: !l0a_nz,
    %l0b: !l0b_zn,
    %l0c: !l0c_f32,
    %ma: !mma) {
  te.copy(%ca, %l1, %gm) : (!copy_gm2l1, !l1_nz, !gm_nd) -> ()
  te.mmad(%ma, %l0c, %l0a, %l0b) : (!mma, !l0c_f32, !l0a_nz, !l0b_zn) -> ()
  te.set_l2_cache_hint(%gm) {mode = #te<cache_mode DISABLE>} : (!gm_nd) -> ()
  return
}
