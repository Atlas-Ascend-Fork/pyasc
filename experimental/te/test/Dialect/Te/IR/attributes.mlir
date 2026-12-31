// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s | te-opt | FileCheck %s
// RUN: te-opt %s --mlir-print-op-generic | te-opt | FileCheck %s

// te enum attributes (#te<keyword VALUE>) and structured attributes
// (#te.name<...>), each carried by an op so the round-trip exercises the
// default attribute printer/parser.

// CHECK-LABEL: func.func @enums_and_structs
func.func @enums_and_structs(%m: i32, %n: i32) {
  // int + int_tuple structured attributes.
  // CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>}
  %sh = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>

  // address_space enum (and again with a different case for coverage).
  // CHECK: te.make_pointer() {elem_type = f16, engine = #te<address_space L1>}
  %p1 = te.make_pointer() {engine = #te<address_space L1>, elem_type = f16} : () -> !te.ptr<L1, f16>
  // CHECK: te.make_pointer() {elem_type = f32, engine = #te<address_space L0C>}
  %p2 = te.make_pointer() {engine = #te<address_space L0C>, elem_type = f32} : () -> !te.ptr<L0C, f32>

  // copy_arch enum + copy_trait_kind/round_mode/dual_dst_mode (DataCopy form).
  // CHECK: te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind ={{.*}}DataCopy, transposed = false, roundMode ={{.*}}DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst ={{.*}}DUAL_DST_DISABLE>}
  %c1 = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>

  // copy_trait LoadData form (only the transposed field may be non-default).
  // CHECK: te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind ={{.*}}LoadData, transposed = true,
  %c2 = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>

  // copy_trait Fixpipe form: round_mode HYBRID + dual_dst_mode DUAL_DST_SPLIT_M.
  // CHECK: te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #te.copy_trait<kind ={{.*}}Fixpipe, transposed = false, roundMode ={{.*}}HYBRID, enableRelu = true, enableChannelSplit = true, dualDst ={{.*}}DUAL_DST_SPLIT_M>}
  %c3 = te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_SPLIT_M>} : () -> !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_SPLIT_M>>

  // mmad_trait + mmad_type (NORMAL then MX).
  // CHECK: te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType ={{.*}}NORMAL>}
  %a1 = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
  // CHECK: te.make_mmad() {trait = #te.mmad_trait<fmOffset = 4, kDirectionAlign = true, cmatrixSource = true, disableGemv = false, mmadType ={{.*}}MX>}
  %a2 = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 4, kDirectionAlign = true, cmatrixSource = true, disableGemv = false, mmadType = MX>} : () -> !te.mma_atom<<fmOffset = 4, kDirectionAlign = true, cmatrixSource = true, disableGemv = false, mmadType = MX>>

  // layout_pattern enum + layout_trait structured attribute.
  // CHECK: te.make_frame_layout({{.*}}) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = f16, c0 = 16>}
  %lay = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // mmad_params / fixpipe_params structured attributes.
  // CHECK: te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 8, k = 32, unitFlag = 2, cmatrixInit = true>}
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 8, k = 32, unitFlag = 2, cmatrixInit = true>} : () -> !te.mmad_params
  // CHECK: te.make_fixpipe_params() {params = #te.fixpipe_params<unitFlag = 2, subBlockId = 7>}
  %fp = te.make_fixpipe_params() {params = #te.fixpipe_params<unitFlag = 2, subBlockId = 7>} : () -> !te.fixpipe_params

  // cache_mode enum, carried by set_l2_cache_hint on a tensor.
  %ptr = te.make_pointer() {engine = #te<address_space GM>, elem_type = f16} : () -> !te.ptr<GM, f16>
  %tl = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %t = te.make_tensor(%ptr, %tl) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  // CHECK: te.set_l2_cache_hint({{.*}}) {mode = #te<cache_mode DISABLE>}
  te.set_l2_cache_hint(%t) {mode = #te<cache_mode DISABLE>} : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  return
}
