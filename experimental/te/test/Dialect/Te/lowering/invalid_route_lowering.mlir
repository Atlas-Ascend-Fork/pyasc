// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not te-opt -split-input-file %s -te-to-emitasc 2>&1 | FileCheck %s --check-prefix=ERR

// Layout-pattern and element-type rows of the route table. Both are checked by
// te-to-emitasc rather than by the op verifiers: a pattern produced by the layout
// algebra is not final until te-materialize-layout re-tags it, and the asc-devkit
// only states its dtype rules for the targets in each row's dtype_targets (see
// lowering/route_target.mlir). The address-space rejections live in
// IR/invalid_routes.mlir.
//
// -split-input-file parses each chunk on its own, so the aliases are repeated
// per chunk rather than declared once at the top.

// An ordinary DataCopy route cannot convert.
#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd_f32 = !te.tensor<f32, GM, <ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: copy route GM2L1 requires matching element types, got f16 <- f32
func.func @bad_dtype(%ca: !te.copy_atom<GM2L1, #datacopy>, %dst: !l1_nz, %src: !gm_nd_f32) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<GM2L1, #datacopy>, !l1_nz, !gm_nd_f32) -> ()
  return
}

// -----

// L0C2GM casts f32 to f16/bf16 or keeps f32/i32, but f16 <- f16 is not one of its
// rows, and no quant operand is present to widen the table.
#fixpipe = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd = !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f16 = !te.tensor<f16, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: copy route L0C2GM does not admit element types f16 <- f16
func.func @bad_fixpipe_dtype(%ca: !te.copy_atom<L0C2GM, #fixpipe>, %dst: !gm_nd, %src: !l0c_f16) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<L0C2GM, #fixpipe>, !gm_nd, !l0c_f16) -> ()
  return
}

// -----

// mmad: f16 x f16 accumulates into f32, not into an f16 L0C.
#mmad = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_zn = !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f16 = !te.tensor<f16, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: mmad route NORMAL does not admit element types c=f16 a=f16 b=f16
func.func @bad_mmad_dtype(%ma: !te.mma_atom<#mmad>, %c: !l0c_f16, %a: !l0a_nz, %b: !l0b_zn) {
  te.mmad(%ma, %c, %a, %b) : (!te.mma_atom<#mmad>, !l0c_f16, !l0a_nz, !l0b_zn) -> ()
  return
}

// -----

// Layout pair: GM2L1 admits ZZ only from a ScaleA source (or ZZ itself), never
// from ND. The old host table wrongly allowed any ND-family source here.
#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd = !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l1_zz = !te.tensor<f16, L1, <ZZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: copy route GM2L1 does not admit layout ZZ <- ND
func.func @bad_layout(%ca: !te.copy_atom<GM2L1, #datacopy>, %dst: !l1_zz, %src: !gm_nd) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<GM2L1, #datacopy>, !l1_zz, !gm_nd) -> ()
  return
}

// -----

// mmad b must be ZN; an NZ tensor on L0B is the classic transposed-operand slip.
#mmad = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_nz = !te.tensor<f16, L0B, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: mmad operand b must use layout ZN, got NZ
func.func @bad_mmad_layout(%ma: !te.mma_atom<#mmad>, %c: !l0c_f32, %a: !l0a_nz, %b: !l0b_nz) {
  te.mmad(%ma, %c, %a, %b) : (!te.mma_atom<#mmad>, !l0c_f32, !l0a_nz, !l0b_nz) -> ()
  return
}

// -----

// mmad: Huawei HiFloat8 (!te.hif8) accumulates into f32 from hif8 x hif8 only;
// mixing it with an OCP fp8 format is a different (nonexistent) devkit row.
#mmad = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>
!l0a_hif8 = !te.tensor<!te.hif8, L0A, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_fp8 = !te.tensor<f8E4M3FN, L0B, <ZN, <dtype = f8E4M3FN, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: mmad route NORMAL does not admit element types c=f32 a=!te.hif8 b=f8E4M3FN
func.func @bad_mmad_hif8_mixed(%ma: !te.mma_atom<#mmad>, %c: !l0c_f32, %a: !l0a_hif8, %b: !l0b_fp8) {
  te.mmad(%ma, %c, %a, %b) : (!te.mma_atom<#mmad>, !l0c_f32, !l0a_hif8, !l0b_fp8) -> ()
  return
}

// -----

// fixpipe: f32 L0C -> hif8 GM is a quant-only pair (the F322HIF8 mode); without
// a quant operand it is not a plain L0C2GM row.
#fixpipe = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
!gm_nd_hif8 = !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
// ERR: copy route L0C2GM does not admit element types !te.hif8 <- f32
func.func @bad_fixpipe_hif8_no_quant(%ca: !te.copy_atom<L0C2GM, #fixpipe>, %dst: !gm_nd_hif8, %src: !l0c_f32) {
  te.copy(%ca, %dst, %src) : (!te.copy_atom<L0C2GM, #fixpipe>, !gm_nd_hif8, !l0c_f32) -> ()
  return
}
