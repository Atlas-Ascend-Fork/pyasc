// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// The target dimension of the route table.
//
// TeRoutes.td marks every dtype table as authoritative on 3510 only, because the
// asc-devkit wraps its Check*DataType bodies in `#if __NPU_ARCH__ == 3510`. So a
// dtype the table rejects must still be rejected on 3510 and on an unknown target
// (the strictest reading), but must be let through on a target whose dtype rules
// this dialect cannot source. Engine and layout rules are target-independent and
// always apply.

// RUN: not te-opt %s -te-to-emitasc 2>&1 | FileCheck %s --check-prefix=STRICT
// RUN: not te-opt %s -te-to-emitasc=target=3510 2>&1 | FileCheck %s --check-prefix=STRICT
// RUN: te-opt %s -te-to-emitasc=target=2201 | FileCheck %s --check-prefix=RELAXED

// STRICT: copy route GM2L1 requires matching element types, got f16 <- f32
// RELAXED: emitasc.call_opaque "copy"

#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd_f32 = !te.tensor<f32, GM, <ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

func.func @dtype_is_target_gated(%ca: !te.copy_atom<GM2L1, #datacopy>, %dst: !l1_nz, %src: !gm_nd_f32) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<GM2L1, #datacopy>, !l1_nz, !gm_nd_f32) -> ()
  return
}
