// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc | FileCheck %s

// Constructor-op lowering (Task 9). Values are returned so they are not DCE'd.

// Dynamic leaves keep SizeShape/SizeLayout as runtime calls instead of being
// intentionally folded to their static element counts.
!shape2 = !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>
!nd_layout = !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
!gm_tensor = !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>

// CHECK-LABEL: func.func @tuples
// CHECK: emitasc.call_opaque "make_shape"(%{{.*}}, %{{.*}})
// CHECK: emitasc.call_opaque "make_stride"(%{{.*}}, %{{.*}})
// CHECK: emitasc.call_opaque "make_coord"(%arg0)
func.func @tuples(%i: i32) -> (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>]>>) {
  %sh = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>
  %st = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %co = te.make_coord(%i) : (i32) -> !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>]>>
  return %sh, %st, %co : !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>]>>
}

// CHECK-LABEL: func.func @size_inputs
// CHECK: %[[S:.*]] = emitasc.call_opaque "PyAscTeSizeShape"(%arg0)
// CHECK: %[[L:.*]] = emitasc.call_opaque "PyAscTeSizeLayout"(%arg1)
// CHECK: %[[T:.*]] = emitasc.call_opaque "PyAscTeSizeTensor"(%arg2)
// CHECK: return %[[S]], %[[L]], %[[T]]
func.func @size_inputs(%shape: !shape2, %layout: !nd_layout, %tensor: !gm_tensor) -> (i32, i32, i32) {
  %shape_size = te.size(%shape) : (!shape2) -> i32
  %layout_size = te.size(%layout) : (!nd_layout) -> i32
  %tensor_size = te.size(%tensor) : (!gm_tensor) -> i32
  return %shape_size, %layout_size, %tensor_size : i32, i32, i32
}

// CHECK-LABEL: func.func @get_and_layout
// CHECK-DAG: emitasc.call_opaque "get" template_args [0 : i32](%{{.*}}) {{.*}}-> i32
// CHECK-DAG: emitasc.call_opaque "make_layout"(%{{.*}}, %{{.*}})
func.func @get_and_layout() -> (i32, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) {
  %sh = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>
  %st = te.make_stride() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>
  %lay = te.make_layout(%sh, %st) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>, !te.int_tuple<<[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %g = te.get(%sh) {indices = array<i32: 0>} : (!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> i32
  return %g, %lay : i32, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
}

// CHECK-LABEL: func.func @pointers
// CHECK: emitasc.call_opaque "make_mem_ptr"(%arg0)
// CHECK: emitasc.call_opaque "make_mem_ptr" template_args [#emitc.opaque<"location::l1">, f16](%arg0)
func.func @pointers(%i: i32) -> (!te.ptr<GM, f16>, !te.ptr<L1, f16>) {
  %p = te.make_pointer(%i) {engine = #te<address_space GM>, elem_type = f16} : (i32) -> !te.ptr<GM, f16>
  %lp = te.make_local_pointer(%i) {engine = #te<address_space L1>, elem_type = f16} : (i32) -> !te.ptr<L1, f16>
  return %p, %lp : !te.ptr<GM, f16>, !te.ptr<L1, f16>
}

// CHECK-LABEL: func.func @views
// CHECK: emitasc.call_opaque "slice"(%arg0, %{{.*}}, %{{.*}})
// CHECK: emitasc.call_opaque "make_single_batch_sub_tensor"(%arg0, %arg1)
func.func @views(%t: !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, %i: i32) -> (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) {
  %shape = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>
  %sl = te.slice(%t, %i, %shape) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %sb = te.make_single_batch_sub_tensor(%t, %i) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  return %sl, %sb : !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
}

// A slice carries its extent as a first-class shape operand.
// CHECK-LABEL: func.func @slice_with_shape
// CHECK: %[[SH:.*]] = emitasc.call_opaque "make_shape"(%{{.*}}, %{{.*}})
// CHECK: %[[CO:.*]] = emitasc.call_opaque "make_coord"(%arg1, %arg2)
// CHECK: emitasc.call_opaque "slice"(%arg0, %[[CO]], %[[SH]])
func.func @slice_with_shape(%t: !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, %i: i32, %j: i32) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>> {
  %shape = te.make_shape() {static_value = #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>} : () -> !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>
  %sl = te.slice(%t, %i, %j, %shape) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32, i32, !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  return %sl : !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
}

// CHECK-LABEL: func.func @dynamic_shape
// CHECK: %[[SH:.*]] = emitasc.call_opaque "make_shape"(%arg3, %arg4)
// CHECK: emitasc.call_opaque "slice"(%arg0, %{{.*}}, %[[SH]])
// CHECK: %[[SZ:.*]] = emitasc.call_opaque "PyAscTeSizeShape"(%[[SH]])
// CHECK: return %[[SZ]]
func.func @dynamic_shape(
    %t: !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>,
    %i: i32, %j: i32, %m: i32, %n: i32) -> i32 {
  %shape = te.make_shape(%m, %n) : (i32, i32) -> !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>
  %sl = te.slice(%t, %i, %j, %shape) : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>, i32, i32, !te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>
  %size = te.size(%shape) : (!te.int_tuple<<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>) -> i32
  te.set_l2_cache_hint(%sl) {mode = #te<cache_mode NORMAL>} : (!te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]> : <[#te.int_tuple<#te.int<32, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>>>) -> ()
  return %size : i32
}

// Nested dynamic !te.int_tuple: hierarchy lives in static_value; dynamic
// leaves consume the i32 operands in DFS order. Lowering must emit nested
// make_shape(make_shape(%m, 2), 16), not fold the runtime leaf to a constant.
// CHECK-LABEL: func.func @nested_dynamic_shape
// CHECK: %[[INNER:.*]] = emitasc.call_opaque "make_shape"(%arg0, %{{.*}})
// CHECK: emitasc.call_opaque "make_shape"(%[[INNER]], %{{.*}})
func.func @nested_dynamic_shape(%m: i32) -> !te.int_tuple<<[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<#te.int<16, 32, true>>]>> {
  %shape = te.make_shape(%m) {static_value = #te.int_tuple<[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<#te.int<16, 32, true>>]>} : (i32) -> !te.int_tuple<<[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<#te.int<16, 32, true>>]>>
  return %shape : !te.int_tuple<<[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<2, 32, true>>]>, #te.int_tuple<#te.int<16, 32, true>>]>>
}
