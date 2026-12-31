// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc=target=3510 | FileCheck %s

#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd = !te.tensor<f16, GM, <ND_EXT, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

// CHECK-LABEL: func.func @copy_join_wait
// CHECK: emitasc.call_opaque "copy"
// CHECK-NEXT: %{{.*}} = emitasc.call_opaque "PyAscTeIssueTokenMTE2"
// CHECK: emitasc.call_opaque "copy"
// CHECK-NEXT: %{{.*}} = emitasc.call_opaque "PyAscTeIssueTokenMTE2"
// Join needs no runtime call for tokens on the same resource-wide pipe.
// CHECK: emitasc.call_opaque "PyAscTeWaitTokenMTE2"
func.func @copy_join_wait(
    %atom: !te.copy_atom<GM2L1, #datacopy>,
    %first: !l1_nz,
    %second: !l1_nz,
    %src: !gm_nd) {
  %t0 = te.copy_async(%atom, %first, %src)
      : (!te.copy_atom<GM2L1, #datacopy>, !l1_nz, !gm_nd) -> !te.async_token<MTE2>
  %t1 = te.copy_async(%atom, %second, %src)
      : (!te.copy_atom<GM2L1, #datacopy>, !l1_nz, !gm_nd) -> !te.async_token<MTE2>
  %joined = te.join(%t0, %t1)
      : (!te.async_token<MTE2>, !te.async_token<MTE2>) -> !te.async_token<MTE2>
  te.wait(%joined) : (!te.async_token<MTE2>) -> ()
  return
}
