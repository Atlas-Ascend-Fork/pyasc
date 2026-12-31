// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// F1a: the algebra ops fold their result to a fully concrete #te.layout in
// inferReturnTypes. Pin the exact inferred shape/stride leaves.

// RUN: te-opt %s | FileCheck %s

// complement of a 16x16 row-major block within codomain 16*16*16 = 4096 injects
// the inter-fractal stride: result == (16 : 256).
// CHECK-LABEL: func.func @complement_block
// CHECK: te.complement
// CHECK-SAME: -> !te.layout<< ND, <dtype = f16, c0 = 16>, <#te.int<16, 32, true>> : <#te.int<256, 32, true>>>>
func.func @complement_block() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.complement(%2) {codomain = 4096 : i64} : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<16, 32, true>> : <#te.int<256, 32, true>>>>
  return
}

// blocked_product NZ recipe (32x64, c0=16): block (16,16):(16,1), grid (2,4):(1,2)
// folds to ((16,2),(16,4)) : ((16,256),(1,512)) == _build_nz_layout.
// CHECK-LABEL: func.func @blocked_nz
// CHECK: te.blocked_product
// CHECK-SAME: -> !te.layout<< NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>>>
func.func @blocked_nz() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<512, 32, true>>]>]>>>
  return
}

// blocked_product ZN recipe (32x64, c0=16): block (16,16):(1,16), grid (2,4):(4,1)
// folds to ((16,2),(16,4)) : ((1,1024),(16,256)) == _build_zn_layout.
// CHECK-LABEL: func.func @blocked_zn
// CHECK: te.blocked_product
// CHECK-SAME: -> !te.layout<< ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>]>>>
func.func @blocked_zn() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %6 = te.blocked_product(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<16, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>]>>>
  return
}
