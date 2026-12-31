// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// F1a: the algebra op verifiers reject malformed operands.

// RUN: te-opt -split-input-file -verify-diagnostics %s

// composition: inner codomain (cosize 8) must not exceed outer domain (size 4).
func.func @composition_bad() {
  %0 = te.make_shape() {static_value = #te.int_tuple<#te.int<4, 32, true>>} : () -> !te.int_tuple<<#te.int<4, 32, true>>>
  %1 = te.make_stride() {static_value = #te.int_tuple<#te.int<1, 32, true>>} : () -> !te.int_tuple<<#te.int<1, 32, true>>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<#te.int<4, 32, true>>>, !te.int_tuple<<#te.int<1, 32, true>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<4, 32, true>> : <#te.int<1, 32, true>>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<#te.int<8, 32, true>>} : () -> !te.int_tuple<<#te.int<8, 32, true>>>
  %4 = te.make_stride() {static_value = #te.int_tuple<#te.int<1, 32, true>>} : () -> !te.int_tuple<<#te.int<1, 32, true>>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<#te.int<8, 32, true>>>, !te.int_tuple<<#te.int<1, 32, true>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<8, 32, true>> : <#te.int<1, 32, true>>>>
  // expected-error @+1 {{inner layout codomain (8) exceeds outer layout domain (4)}}
  %6 = te.composition(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<4, 32, true>> : <#te.int<1, 32, true>>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<8, 32, true>> : <#te.int<1, 32, true>>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <#te.int<8, 32, true>> : <#te.int<1, 32, true>>>>
  return
}

// -----

// logical_divide: tile 2 (mode 0) does not divide the layout extent 5.
func.func @logical_divide_bad() {
  %0 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<5, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<5, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>
  %1 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %2 = te.make_layout(%0, %1) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<5, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<5, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %3 = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %4 = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>
  %5 = te.make_layout(%3, %4) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>
  // expected-error @+1 {{divisor tile 2 does not divide layout mode extent 5 (mode 0)}}
  %6 = te.logical_divide(%2, %5) : (!te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<5, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]> : <[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<3, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<4, 32, true>>, #te.int_tuple<#te.int<8, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>]>>>
  return
}
