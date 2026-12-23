// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-mark-transfer-alignment %s | FileCheck %s

// CHECK-LABEL: func.func @aligned_constant_offset
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_constant_offset(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @unaligned_constant_offset
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_constant_offset(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c1], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c1] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @divisible_constant_offset
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @divisible_constant_offset(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c8 = arith.constant 8 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c8], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c8] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @not_divisible_constant_offset
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @not_divisible_constant_offset(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c4 = arith.constant 4 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c4], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c4] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @aligned_affine_loop_induction
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_affine_loop_induction(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 64 step 8 {
    %read = vector.transfer_read %arg0[%i], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<8xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<8xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @unaligned_loop_induction
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_loop_induction(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 64 step 1 {
    %read = vector.transfer_read %arg0[%i], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<8xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<8xf32>, memref<64xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @aligned_scf_loop_induction
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_scf_loop_induction(%arg0: memref<128xf32, 26>, %arg1: memref<128xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.000000e+00 : f32
  scf.for %i = %c0 to %c16 step %c8 {
    %read = vector.transfer_read %arg0[%i], %pad {in_bounds = [true]} : memref<128xf32, 26>, vector<8xf32>
    vector.transfer_write %read, %arg1[%i] {in_bounds = [true]} : vector<8xf32>, memref<128xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @unaligned_allocation_without_attribute
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_allocation_without_attribute(%arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %alloca = memref.alloca() : memref<64xf32>
  %read = vector.transfer_read %alloca[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
  vector.transfer_write %read, %alloca[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
  return
}

// CHECK-LABEL: func.func @aligned_allocation_attribute
// CHECK: memref.alloc() {alignment = 32
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_allocation_attribute(%arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %alloc = memref.alloc() {alignment = 32 : i64} : memref<64xf32>
  %read = vector.transfer_read %alloc[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  memref.dealloc %alloc : memref<64xf32>
  return
}

// CHECK-LABEL: func.func @unaligned_allocation_attribute
// CHECK: memref.alloc() {alignment = 16
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_allocation_attribute(%arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %alloc = memref.alloc() {alignment = 16 : i64} : memref<64xf32>
  %read = vector.transfer_read %alloc[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
  vector.transfer_write %read, %alloc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
  memref.dealloc %alloc : memref<64xf32>
  return
}

memref.global "private" @aligned_global : memref<64xf32> = uninitialized {alignment = 32}
memref.global "private" @unaligned_global : memref<64xf32> = uninitialized

// CHECK-LABEL: func.func @aligned_global_access
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_global_access(%arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %global = memref.get_global @aligned_global : memref<64xf32>
  %read = vector.transfer_read %global[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @unaligned_global_access
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_global_access(%arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %global = memref.get_global @unaligned_global : memref<64xf32>
  %read = vector.transfer_read %global[%c0], %pad {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
  vector.transfer_write %read, %global[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
  return
}

// CHECK-LABEL: func.func @mark_to_buffer_source
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @mark_to_buffer_source(%arg0: tensor<64xf32, #asctile.local<UB>>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %buffer = ascvf2.to_buffer %arg0 : tensor<64xf32, #asctile.local<UB>> to memref<64xf32, 26>
  %read = vector.transfer_read %buffer[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @aligned_reinterpret_cast_offset
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
func.func @aligned_reinterpret_cast_offset(%arg0: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %view = memref.reinterpret_cast %arg0 to offset: [8], sizes: [64], strides: [1] : memref<64xf32, 26> to memref<64xf32, strided<[1], offset: 8>, 26>
  %read = vector.transfer_read %view[%c0], %pad {in_bounds = [true]} : memref<64xf32, strided<[1], offset: 8>, 26>, vector<64xf32>
  return
}

// CHECK-LABEL: func.func @unaligned_reinterpret_cast_offset
// CHECK: vector.transfer_read {{.*}}unalign
func.func @unaligned_reinterpret_cast_offset(%arg0: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %view = memref.reinterpret_cast %arg0 to offset: [4], sizes: [64], strides: [1] : memref<64xf32, 26> to memref<64xf32, strided<[1], offset: 4>, 26>
  %read = vector.transfer_read %view[%c0], %pad {in_bounds = [true]} : memref<64xf32, strided<[1], offset: 4>, 26>, vector<64xf32>
  return
}

// CHECK-LABEL: func.func @aligned_two_dim_rows
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @aligned_two_dim_rows(%arg0: memref<8x8xf32, 26>, %arg1: memref<8x8xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 8 {
    %read = vector.transfer_read %arg0[%i, %c0], %pad {in_bounds = [true]} : memref<8x8xf32, 26>, vector<8xf32>
    vector.transfer_write %read, %arg1[%i, %c0] {in_bounds = [true]} : vector<8xf32>, memref<8x8xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @unaligned_two_dim_rows
// CHECK: vector.transfer_read {{.*}}unalign
// CHECK: vector.transfer_write {{.*}}unalign
func.func @unaligned_two_dim_rows(%arg0: memref<9x9xf32, 26>, %arg1: memref<9x9xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 9 {
    %read = vector.transfer_read %arg0[%i, %c0], %pad {in_bounds = [true]} : memref<9x9xf32, 26>, vector<9xf32>
    vector.transfer_write %read, %arg1[%i, %c0] {in_bounds = [true]} : vector<9xf32>, memref<9x9xf32, 26>
  }
  return
}

// CHECK-LABEL: func.func @unknown_index_divisibility
// CHECK: vector.transfer_read {{.*}}unalign
func.func @unknown_index_divisibility(%arg0: memref<64xf32, 26>, %index: index) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%index], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  return
}

// CHECK-LABEL: func.func @aligned_composed_index_arithmetic
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
func.func @aligned_composed_index_arithmetic(%arg0: memref<128xf32, 26>) attributes {ascvf2.vector_func} {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %pad = arith.constant 0.000000e+00 : f32
  affine.for %i = 0 to 64 step 2 {
    %scaled = arith.muli %i, %c4 : index
    %offset = arith.addi %scaled, %c8 : index
    %read = vector.transfer_read %arg0[%offset], %pad {in_bounds = [true]} : memref<128xf32, 26>, vector<8xf32>
  }
  return
}

// CHECK-LABEL: func.func @masked_write_inside_vector_mask
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
// CHECK: vector.transfer_write
func.func @masked_write_inside_vector_mask(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  %mask = vector.create_mask %c64 : vector<64xi1>
  vector.mask %mask {
    vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  } : vector<64xi1>
  return
}

// CHECK-LABEL: func.func @no_marking_without_vector_func_attr
// CHECK-NOT: unalign
// CHECK: vector.transfer_read
// CHECK-NOT: unalign
func.func @no_marking_without_vector_func_attr(%arg0: memref<64xf32, 26>, %arg1: memref<64xf32, 26>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}
