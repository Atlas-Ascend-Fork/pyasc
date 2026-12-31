// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not te-opt -split-input-file %s 2>&1 | FileCheck %s --check-prefix=ERR

// Negative cases: each must be rejected by a te verifier.

// copy_trait attribute verifier: DataCopy kind must keep every optional field at
// its default; here 'transposed = true' is illegal.
// ERR: te.copy_trait DataCopy kind requires all optional fields default
func.func private @bad_copy_trait(!te.copy_atom<GM2L1, <kind = DataCopy, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>)

// -----

// te.copy op verifier: the route table has no GM2L1 row with a Fixpipe trait.
// ERR: copy arch GM2L1 requires a DataCopy trait, got Fixpipe
func.func @bad_copy(%ca: !te.copy_atom<GM2L1, <kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, %t: !te.tensor<f16, GM, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) {
  te.copy(%ca, %t, %t) : (!te.copy_atom<GM2L1, <kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, GM, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, GM, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  return
}

// -----

// te.layout attribute verifier: f16 has canonical C0 16, so c0 = 8 is rejected.
// ERR: does not match canonical C0 16
func.func private @bad_layout_c0(!te.layout<<ND, <dtype = f16, c0 = 8>, <#te.int<16, 32, true>> : <#te.int<1, 32, true>>>>)

// -----

// te.layout attribute verifier: the dialect-carried !te.hif8 (Huawei HiFloat8)
// is byte-wide with canonical C0 32 — checked, not skipped as an unknown type.
// ERR: does not match canonical C0 32
func.func private @bad_layout_c0_hif8(!te.layout<<ND, <dtype = !te.hif8, c0 = 64>, <#te.int<16, 32, true>> : <#te.int<1, 32, true>>>>)
