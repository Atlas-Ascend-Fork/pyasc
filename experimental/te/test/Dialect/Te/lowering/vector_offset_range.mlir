// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -o /dev/null
// RUN: not te-opt %s -te-to-emitasc=target=3510 2>&1 | FileCheck %s

// The pointer constructor accepts i64 IR operands. These two aligned offsets
// differ by 32 bytes, but each 65xf32 operand touches a rounded 288-byte region.
// Reject the offsets before adding the footprint: signed i64 wrap previously
// let this partial destination/input overlap pass the interval check.
// CHECK: 'te.add' op requires nonnegative static UB offsets aligned to 32 bytes and within signed i32 range

!layout = !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<65, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>]>>>
!tensor = !te.tensor<f32, UB, <ND, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<65, 32, true>>]> : <[#te.int_tuple<#te.int<1, 32, true>>]>>>

func.func @reject_i64_offset_overflow(%layout: !layout) {
  %lhs_offset = arith.constant 9223372036854775744 : i64
  %dst_offset = arith.constant 9223372036854775776 : i64
  %zero = arith.constant 0 : i32
  %lhs_ptr = te.make_local_pointer(%lhs_offset) {engine = #te<address_space UB>, elem_type = f32} : (i64) -> !te.ptr<UB, f32>
  %dst_ptr = te.make_local_pointer(%dst_offset) {engine = #te<address_space UB>, elem_type = f32} : (i64) -> !te.ptr<UB, f32>
  %rhs_ptr = te.make_local_pointer(%zero) {engine = #te<address_space UB>, elem_type = f32} : (i32) -> !te.ptr<UB, f32>
  %lhs = te.make_tensor(%lhs_ptr, %layout) : (!te.ptr<UB, f32>, !layout) -> !tensor
  %dst = te.make_tensor(%dst_ptr, %layout) : (!te.ptr<UB, f32>, !layout) -> !tensor
  %rhs = te.make_tensor(%rhs_ptr, %layout) : (!te.ptr<UB, f32>, !layout) -> !tensor
  te.add(%dst, %lhs, %rhs) : (!tensor, !tensor, !tensor) -> ()
  return
}
