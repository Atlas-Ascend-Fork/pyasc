// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


// RUN: te-opt %s -te-to-emitasc=target=3510 | FileCheck %s

#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!ub = !te.tensor<f16, UB, <ND_EXT, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

// Join is a resource-wide dependency marker, so lowering may represent it by
// either producer token without a runtime call. The final wait must remain
// ordered after both asynchronous copies.
// CHECK-LABEL: func.func @ub2ub_join_wait
// CHECK: emitasc.call_opaque "copy"
// CHECK-NEXT: %{{.*}} = emitasc.call_opaque "PyAscTeIssueTokenV"
// CHECK: emitasc.call_opaque "copy"
// CHECK-NEXT: %{{.*}} = emitasc.call_opaque "PyAscTeIssueTokenV"
// CHECK: emitasc.call_opaque "PyAscTeWaitTokenV"
func.func @ub2ub_join_wait(%atom: !te.copy_atom<UB2UB, #datacopy>, %dst: !ub, %src: !ub) {
  %first = te.copy_async(%atom, %dst, %src) : (!te.copy_atom<UB2UB, #datacopy>, !ub, !ub) -> !te.async_token<V>
  %second = te.copy_async(%atom, %dst, %src) : (!te.copy_atom<UB2UB, #datacopy>, !ub, !ub) -> !te.async_token<V>
  %joined = te.join(%first, %second) : (!te.async_token<V>, !te.async_token<V>) -> !te.async_token<V>
  te.wait(%joined) : (!te.async_token<V>) -> ()
  return
}
