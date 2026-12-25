// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-hoist-transfer-read %s | FileCheck %s

// CHECK-LABEL: func.func @hoist_invariant_read
// CHECK: vector.transfer_read
// CHECK: affine.for
// CHECK: vector.transfer_write
// CHECK: }
func.func @hoist_invariant_read(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @dont_hoist_written_inside_loop
// CHECK: affine.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: }
func.func @dont_hoist_written_inside_loop(%arg0: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %arg0[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @dont_hoist_written_inside_loop_aliased
// CHECK: affine.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: }
func.func @dont_hoist_written_inside_loop_aliased(%arg0: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %alloca = memref.alloca() : memref<64xf32, 26>
  affine.for %i = 0 to 4 {
    %flat = memref.reinterpret_cast %alloca to offset: [0], sizes: [64], strides: [1] : memref<64xf32, 26> to memref<64xf32, 26>
    %read = vector.transfer_read %alloca[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %flat[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @dont_hoist_index_dependent_read
// CHECK: affine.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: }
func.func @dont_hoist_index_dependent_read(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 4 {
    %read = vector.transfer_read %arg0[%i], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @dont_hoist_operand_defined_inside_loop
// CHECK: affine.for
// CHECK: vector.create_mask
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: }
func.func @dont_hoist_operand_defined_inside_loop(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    %mask = vector.create_mask %i : vector<64xi1>
    %read = vector.transfer_read %arg0[%c0], %pad, %mask {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @hoist_from_nested_loops
// CHECK: vector.transfer_read
// CHECK: affine.for
// CHECK: affine.for
// CHECK: vector.transfer_write
// CHECK: }
func.func @hoist_from_nested_loops(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 2 {
    affine.for %j = 0 to 2 {
      %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
      vector.transfer_write %read, %arg1[%j] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
    }
  }
  return
}

// CHECK-LABEL: func.func @no_hoist_without_vector_func_attr
// CHECK: affine.for
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write
// CHECK: }
func.func @no_hoist_without_vector_func_attr(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) {
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  }
  return
}
