// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// F1a: the layout-algebra ops parse / verify / print round-trip. Parsing an
// InferType op with an explicit result type enforces inferReturnTypes, so a clean
// round-trip also proves the InferType folding agrees with the printed type.

// RUN: te-opt %s | te-opt | FileCheck %s

// CHECK-LABEL: func.func @coalesce_col_major
func.func @coalesce_col_major() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>
  // CHECK: te.coalesce(%{{.*}}) : {{.*}} -> !te.layout<{{.*}}<#te.int<256, 32, true>> : <#te.int<1, 32, true>>>>
  %3 = te.coalesce(%2) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<256, 32, true>> : <#te.int<1, 32, true>>>>
  return
}

// CHECK-LABEL: func.func @composition_basic
func.func @composition_basic() {
  %0 = te.make_shape() {static_value = #te.int_tuple<#te.int<256, 32, true>>} : () -> !te.int_tuple<<#te.int<256, 32, true>>>
  %1 = te.make_stride() {static_value = #te.int_tuple<#te.int<1, 32, true>>} : () -> !te.int_tuple<<#te.int<1, 32, true>>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<#te.int<256, 32, true>>>, !te.int_tuple<<#te.int<1, 32, true>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<256, 32, true>> : <#te.int<1, 32, true>>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  // CHECK: te.composition(%{{.*}}, %{{.*}}) :
  %6 = te.composition(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<256, 32, true>> : <#te.int<1, 32, true>>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  return
}

// CHECK-LABEL: func.func @complement_block
func.func @complement_block() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  // CHECK: te.complement(%{{.*}}) {codomain = 4096 : i64} : {{.*}} -> !te.layout<{{.*}}<#te.int<16, 32, true>> : <#te.int<256, 32, true>>>>
  %3 = te.complement(%2) {codomain = 4096 : i64} : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<16, 32, true>> : <#te.int<256, 32, true>>>>
  return
}

// CHECK-LABEL: func.func @logical_divide_nd
func.func @logical_divide_nd() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]> : <[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>
  // CHECK: te.logical_divide(%{{.*}}, %{{.*}}) :
  %6 = te.logical_divide(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]> : <[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<64, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>]>>>
  return
}

// CHECK-LABEL: func.func @blocked_product_nz
func.func @blocked_product_nz() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  // CHECK: te.blocked_product(%{{.*}}, %{{.*}}) :
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>>>
  return
}
