// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc | FileCheck %s

// D1 DoD gate: te.* lowers to emitasc.call_opaque with structured template_args,
// callee strings never contain '<' / '>', and no result is !emitc.opaque<"auto">.

!nz_layout = !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!zn_layout = !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_layout = !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l1_nz = !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0a_nz = !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0b_zn = !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!l0c_f32 = !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
!copy_l12l0a = !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
!mma = !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>

// CHECK-NOT: call_opaque "{{[^"]*}}<
// CHECK-NOT: opaque<"auto">

// Structured template_args (attribute list, not a hand-built string):
// CHECK-DAG: emitasc.call_opaque "make_mem_ptr" template_args [#emitc.opaque<"location::l0a">, f16]
// CHECK-DAG: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0A" template_args [true]
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12L0A"
// CHECK-DAG: emitasc.call_opaque "PyAscTeMmadTrait" template_args [0 : i32, false, false, true, #emitc.opaque<"mmad_type::normal">]
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeMmad"
// CHECK-DAG: emitasc.call_opaque "make_tensor"
// CHECK-DAG: emitasc.call_opaque "copy"
// CHECK-DAG: emitasc.call_opaque "mmad"
// CHECK-DAG: emitasc.call_opaque "PyAscTeSetL2CacheHint" template_args [#emitc.opaque<"cache_mode::normal">]

func.func @cube() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %z = arith.constant 0 : i32

  %lnz = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !nz_layout
  %lzn = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !zn_layout
  %lcc = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern L0C>, trait = #te.layout_trait<dtype = none, c0 = 16>} : (i32, i32) -> !l0c_layout

  %p1 = te.make_local_pointer(%z) {engine = #te<address_space L1>, elem_type = f16} : (i32) -> !te.ptr<L1, f16>
  %l1 = te.make_tensor(%p1, %lnz) : (!te.ptr<L1, f16>, !nz_layout) -> !l1_nz
  %pa = te.make_local_pointer() {engine = #te<address_space L0A>, elem_type = f16} : () -> !te.ptr<L0A, f16>
  %l0a = te.make_tensor(%pa, %lnz) : (!te.ptr<L0A, f16>, !nz_layout) -> !l0a_nz
  %pb = te.make_local_pointer(%z) {engine = #te<address_space L0B>, elem_type = f16} : (i32) -> !te.ptr<L0B, f16>
  %l0b = te.make_tensor(%pb, %lzn) : (!te.ptr<L0B, f16>, !zn_layout) -> !l0b_zn
  %pc = te.make_local_pointer(%z) {engine = #te<address_space L0C>, elem_type = f32} : (i32) -> !te.ptr<L0C, f32>
  %l0c = te.make_tensor(%pc, %lcc) : (!te.ptr<L0C, f32>, !l0c_layout) -> !l0c_f32

  %ca = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !copy_l12l0a
  te.copy(%ca, %l0a, %l1) : (!copy_l12l0a, !l0a_nz, !l1_nz) -> ()
  %ma = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>} : () -> !mma
  te.mmad(%ma, %l0c, %l0a, %l0b) : (!mma, !l0c_f32, !l0a_nz, !l0b_zn) -> ()
  te.set_l2_cache_hint(%l0a) {mode = #te<cache_mode NORMAL>} : (!l0a_nz) -> ()
  return
}
