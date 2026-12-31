// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// F1b: te-materialize-layout lowers the algebra-expressed fractals to te.make_layout
// whose concrete shape/stride equal layout.py _build_nz/zn/l0c_layout(32, 64, c0=16),
// and re-tags the pattern via classifyFractalPattern (NZ/ZN by structure; L0C from
// the trait-less c0=16 NZ signature).

// RUN: te-opt --te-materialize-layout %s | FileCheck %s

// NZ (32x64, c0=16, f16): _build_nz -> ((16,2),(16,4)) : ((16,256),(1,512)).
// CHECK-LABEL: func.func @nz_algebra
// CHECK-NOT:   te.blocked_product
// CHECK:       te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]>}
// CHECK:       te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>}
// CHECK:       te.make_layout(%{{.*}}, %{{.*}}) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>}
func.func @nz_algebra() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>>>
  return
}

// ZN (32x64, c0=16, f16): _build_zn -> ((16,2),(16,4)) : ((1,1024),(16,256)).
// CHECK-LABEL: func.func @zn_algebra
// CHECK-NOT:   te.blocked_product
// CHECK:       te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>]>}
// CHECK:       te.make_layout(%{{.*}}, %{{.*}}) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = f16, c0 = 16>}
func.func @zn_algebra() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>]>>>
  return
}

// L0C (32x64): trait-less c0=16 NZ recipe -> _build_l0c == ((16,2),(16,4)) :
// ((16,256),(1,512)); classifier resolves the trait-less c0=16 NZ signature to L0C.
// CHECK-LABEL: func.func @l0c_algebra
// CHECK-NOT:   te.blocked_product
// CHECK:       te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>}
// CHECK:       te.make_layout(%{{.*}}, %{{.*}}) {pattern = #te<layout_pattern L0C>, trait = #te.layout_trait<dtype = none, c0 = 16>}
func.func @l0c_algebra() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>>>
  return
}
