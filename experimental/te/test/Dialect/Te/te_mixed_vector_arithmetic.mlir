// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// REQUIRES: te

// RUN: te-opt %s -te-materialize-layout -te-lower-mixed=target=3510 | FileCheck %s

// CHECK-LABEL: func.func @vector_arithmetic()
// CHECK: ascendc.if_aic
// CHECK: PyAscTeMixedPublishL1
// CHECK: ascendc.if_aiv
// CHECK: te.add(
// CHECK: te.mul(
// CHECK: te.sub(
// CHECK: te.div(
// CHECK: te.max(
// CHECK: te.min(
// CHECK: PyAscTeMixedRelease

module {
  func.func @vector_arithmetic() {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %c32 = arith.constant 32 : i32
    %l1_ptr = te.make_local_pointer(%c0) {elem_type = f32, engine = #te<address_space L1>} : (i32) -> !te.ptr<L1, f32>
    %l1_layout = te.make_frame_layout(%c32, %c32) {pattern = #te<layout_pattern ND_EXT>} : (i32, i32) -> !te.layout<<ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    %l1 = te.make_tensor(%l1_ptr, %l1_layout) : (!te.ptr<L1, f32>, !te.layout<<ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f32, L1, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    %ub_ptr = te.make_local_pointer(%c0) {elem_type = f32, engine = #te<address_space UB>} : (i32) -> !te.ptr<UB, f32>
    %ub_layout = te.make_frame_layout(%c16, %c32) {pattern = #te<layout_pattern ND_EXT>} : (i32, i32) -> !te.layout<<ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    %ub = te.make_tensor(%ub_ptr, %ub_layout) : (!te.ptr<UB, f32>, !te.layout<<ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    te.mixed_tile {
      te.publish(%ub, %l1) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, L1, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
    } {
      te.add(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
      te.mul(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
      te.sub(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
      te.div(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
      te.max(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
      te.min(%ub, %ub, %ub) : (!te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, UB, <ND_EXT, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
    } {ack_flag = 7 : i64, protocol = "cube_vector_epilogue_v1", ready_flag = 5 : i64, release_flag = 6 : i64}
    return
  }
}
