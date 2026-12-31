// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-fold-frame-layout | FileCheck %s

// A constant-dims NZ frame layout (64x64, f16 -> C0 16) materializes to
// make_shape/make_stride carrying concrete fractal values and a make_layout:
//   shape  ((16,4),(16,4))   stride ((16,256),(1,1024))
// CHECK-LABEL: func.func @nz
// CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]>}
// CHECK: te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>]>}
// CHECK: te.make_layout
func.func @nz() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}

// Non-constant dims are left dynamic (not folded).
// CHECK-LABEL: func.func @dynamic
// CHECK: te.make_frame_layout
// CHECK-NOT: te.make_layout
func.func @dynamic(%m: i32, %n: i32) {
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}
