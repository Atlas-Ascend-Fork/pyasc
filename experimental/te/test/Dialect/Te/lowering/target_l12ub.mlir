// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


// RUN: te-opt %s -te-to-emitasc=target=3510 | FileCheck %s --check-prefix=OK
// RUN: te-opt %s -te-to-emitasc | FileCheck %s --check-prefix=OK
// RUN: not te-opt %s -te-to-emitasc=target=2201 2>&1 | FileCheck %s --check-prefix=REJECT

// Unknown targets preserve target-agnostic IR lowering; this is not device support.
// OK: emitasc.call_opaque "copy"
// REJECT: L12UB is not available on target '2201'

#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
#fixpipe = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!ub = !te.tensor<f16, UB, <ND_EXT, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!src = !te.tensor<f16, L1, <ND_EXT, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

func.func @copy_l12ub(%atom: !te.copy_atom<L12UB, #datacopy>, %dst: !ub, %src: !src) {
  te.copy(%atom, %dst, %src) : (!te.copy_atom<L12UB, #datacopy>, !ub, !src) -> ()
  return
}
