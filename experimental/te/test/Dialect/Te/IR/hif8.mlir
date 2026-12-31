// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s | te-opt | FileCheck %s
// RUN: te-opt %s --mlir-print-op-generic | te-opt | FileCheck %s

// Huawei HiFloat8 (!te.hif8): the dialect-carried element type for a format no
// upstream MLIR builtin represents at any LLVM version. It round-trips through
// pointers, tensors, layout traits, and GM memrefs like any builtin element
// type (the MemRefElementTypeInterface opt-in makes memref<?x!te.hif8, 22>
// legal), and the layout verifier checks its canonical C0 (32) instead of
// skipping it as an unknown type.

// CHECK-LABEL: func.func @hif8_roundtrip
func.func @hif8_roundtrip(%gm: memref<?x!te.hif8, 22>, %z: i32) {
  // GM pointer over the dialect element type.
  // CHECK: te.make_pointer({{.*}}) {elem_type = !te.hif8, engine = #te<address_space GM>}
  %pgm = te.make_pointer(%gm) {engine = #te<address_space GM>, elem_type = !te.hif8} : (memref<?x!te.hif8, 22>) -> !te.ptr<GM, !te.hif8>
  // On-chip pointer.
  // CHECK: te.make_local_pointer({{.*}}) {elem_type = !te.hif8, engine = #te<address_space L1>}
  %pl1 = te.make_local_pointer(%z) {engine = #te<address_space L1>, elem_type = !te.hif8} : (i32) -> !te.ptr<L1, !te.hif8>
  // The layout trait carries the dialect type with its canonical C0 (32).
  // CHECK: te.make_frame_layout({{.*}}, {{.*}}) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>}
  %l = te.make_frame_layout(%z, %z) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  // A tensor whose element type is the dialect type.
  // CHECK: te.make_tensor({{.*}}, {{.*}}) : (!te.ptr<{{ *}}L1, !te.hif8>, !te.layout<<{{ *}}NZ, <dtype = !te.hif8, c0 = 32>
  %t = te.make_tensor(%pl1, %l) : (!te.ptr<L1, !te.hif8>, !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  return
}
