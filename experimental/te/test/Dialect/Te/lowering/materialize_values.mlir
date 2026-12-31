// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-fold-frame-layout | FileCheck %s

// D2 hand-computed fallback: concrete shape/stride from layout.py _build_*_layout
// for a handful of patterns at (m, n) = (64, 64). Cross-checked end-to-end against
// layout.py in python/test/unit/te_mlir/test_te_lowering.py.

// NZ(64,64,f16 -> C0 16): shape ((16,4),(16,4)) stride ((16,256),(1,1024))
// CHECK-LABEL: func.func @nz
// CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]>}
// CHECK: te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>]>}
func.func @nz() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}

// L0C(64,64) pins C0 to 16: shape ((16,4),(16,4)) stride ((16,256),(1,1024))
// CHECK-LABEL: func.func @l0c
// CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]>}
// CHECK: te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>]>}
func.func @l0c() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern L0C>} : (i32, i32) -> !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}

// ScaleBND(64,64) es=2: shape ((2,32),(1,64)) stride ((1,128),(0,2))
// CHECK-LABEL: func.func @scale_bnd
// CHECK: te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<2, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>]>}
// CHECK: te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<128, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<0, 32, true>>, #te.int_tuple<#te.int<2, 32, true>>]>]>}
func.func @scale_bnd() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ScaleBND>} : (i32, i32) -> !te.layout<<ScaleBND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}
