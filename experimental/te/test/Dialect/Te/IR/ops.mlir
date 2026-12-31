// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s | te-opt | FileCheck %s
// RUN: te-opt %s --mlir-print-op-generic | te-opt | FileCheck %s

// All 19 te ops: parse -> print -> reparse round-trip. InferType ops carry
// their (matching) result type textually because the assembly format uses
// functional-type(operands, results).
//
// te.copy / te.mmad take the real cube operands their route table row requires
// (GM/ND -> L1/NZ, and L0A/NZ x L0B/ZN -> L0C), so this file also round-trips a
// route the verifiers accept. Type aliases keep the operand spellings readable;
// they are an input convenience and print back inline.

!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!l0b_zn = !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

// CHECK-LABEL: func.func @all_ops
func.func @all_ops(%m: i32, %n: i32, %i: i32,
                   %l1: !l1_nz, %l0a: !l0a_nz, %l0b: !l0b_zn, %l0c: !l0c_f32) {
  // -- int_tuple constructors -------------------------------------------------
  // CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>}
  %sh = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>
  // CHECK: te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>}
  %st = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  // CHECK: te.make_coord(%{{.*}}) : (i32) -> !te.int_tuple<
  %co = te.make_coord(%i) : (i32) -> !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>]>>

  // -- get (scalar result and sub-tuple result) -------------------------------
  // CHECK: te.get(%{{.*}}) {indices = array<i32: 0>} : ({{.*}}) -> i32
  %g0 = te.get(%sh) {indices = array<i32: 0>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> i32
  // CHECK: te.get(%{{.*}}) {indices = array<i32: 1>} : ({{.*}}) -> !te.int_tuple<
  %g1 = te.get(%sh) {indices = array<i32: 1>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> !te.int_tuple<<#te.int<16, 32, true>>>

  // -- layouts ----------------------------------------------------------------
  // CHECK: te.make_layout(%{{.*}}, %{{.*}}) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>}
  %lay = te.make_layout(%sh, %st) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  // CHECK: te.make_frame_layout(%{{.*}}, %{{.*}}) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>}
  %fl = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // -- pointers ---------------------------------------------------------------
  // CHECK: te.make_pointer() {elem_type = f16, engine = #te<address_space GM>}
  %ptr = te.make_pointer() {engine = #te<address_space GM>, elem_type = f16} : () -> !te.ptr<GM, f16>
  // CHECK: te.make_local_pointer() {elem_type = f16, engine = #te<address_space L1>}
  %lptr = te.make_local_pointer() {engine = #te<address_space L1>, elem_type = f16} : () -> !te.ptr<L1, f16>

  // -- tensor + views ---------------------------------------------------------
  // CHECK: te.make_tensor(%{{.*}}, %{{.*}}) : ({{.*}}) -> !te.tensor<
  %t = te.make_tensor(%ptr, %lay) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  // CHECK: te.slice(%{{.*}}, %{{.*}}, %{{.*}}) : ({{.*}}) -> !te.tensor<
  %sl = te.slice(%t, %i, %sh) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  // CHECK: te.size(%{{.*}}) : ({{.*}}) -> i32
  %size = te.size(%sh) : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> i32
  // CHECK: te.make_single_batch_sub_tensor(%{{.*}}, %{{.*}}) : ({{.*}}) -> !te.tensor<
  %sb = te.make_single_batch_sub_tensor(%t, %i) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

  // -- atoms ------------------------------------------------------------------
  // CHECK: te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind ={{.*}}DataCopy,
  %ca = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  // CHECK: te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0,
  %ma = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
  // CHECK: te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 16, k = 16, unitFlag = 0, cmatrixInit = false>}
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 16, k = 16, unitFlag = 0, cmatrixInit = false>} : () -> !te.mmad_params
  // CHECK: te.make_fixpipe_params() {params = #te.fixpipe_params<unitFlag = 0, subBlockId = 7>}
  %fp = te.make_fixpipe_params() {params = #te.fixpipe_params<unitFlag = 0, subBlockId = 7>} : () -> !te.fixpipe_params
  // CHECK: te.with_params(%{{.*}}, %{{.*}}) : ({{.*}}) -> !te.mma_atom<
  %wp = te.with_params(%ma, %mp) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>, !te.mmad_params) -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>

  // -- actions ----------------------------------------------------------------
  // CHECK: te.copy(%{{.*}}, %{{.*}}, %{{.*}}) :
  te.copy(%ca, %l1, %t) : (!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !l1_nz, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> ()
  // CHECK: te.mmad(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) :
  te.mmad(%ma, %l0c, %l0a, %l0b) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>, !l0c_f32, !l0a_nz, !l0b_zn) -> ()
  // CHECK: te.set_l2_cache_hint(%{{.*}}) {mode = #te<cache_mode NORMAL>}
  te.set_l2_cache_hint(%t) {mode = #te<cache_mode NORMAL>} : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> ()
  return
}
