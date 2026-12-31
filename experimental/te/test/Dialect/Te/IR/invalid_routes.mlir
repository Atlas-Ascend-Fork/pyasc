// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not te-opt -split-input-file %s 2>&1 | FileCheck %s --check-prefix=ERR

// Address-space rejections from the route table: the rules that hold at every
// point in the pipeline, so the op verifiers enforce them.
//
// Layout patterns and element types are checked by te-to-emitasc instead (see
// lowering/invalid_route_lowering.mlir): a pattern is not final until
// te-materialize-layout re-tags it, and the asc-devkit only states its dtype
// rules for one target.
//
// -split-input-file parses each chunk on its own, so the aliases are repeated
// per chunk rather than declared once at the top.

// te.make_copy: GM2L1 has no LoadData row, so the atom itself is rejected.
#load = #te.copy_trait<kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
// ERR: copy arch GM2L1 requires a DataCopy trait, got LoadData
func.func @bad_atom_trait_kind() -> !te.copy_atom<GM2L1, #load> {
  %0 = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #load} : () -> !te.copy_atom<GM2L1, #load>
  return %0 : !te.copy_atom<GM2L1, #load>
}

// -----

// Engine pair: GM2L1 writes L1, not L0A.
#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd = !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: copy route GM2L1 moves L1 <- GM, but the operands are L0A <- GM
func.func @bad_engine(%ca: !te.copy_atom<GM2L1, #datacopy>, %dst: !l0a_nz, %src: !gm_nd) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<GM2L1, #datacopy>, !l0a_nz, !gm_nd) -> ()
  return
}

// -----

// te.mmad had no verifier at all before the route table: the accumulator must be
// on L0C.
#mmad = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_zn = !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: mmad operand c must be on L0C, got L1
func.func @bad_mmad_engine(%ma: !te.mma_atom<#mmad>, %c: !l1_nz, %a: !l0a_nz, %b: !l0b_zn) {
  te.mmad(%ma, %c, %a, %b) : (!te.mma_atom<#mmad>, !l1_nz, !l0a_nz, !l0b_zn) -> ()
  return
}
