// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-lower-to-reg -canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: func.func @skip_unmarked_function() -> vector<64xf32>
// CHECK-NEXT: %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
// CHECK-NEXT: return %cst : vector<64xf32>
// CHECK-NEXT: }
func.func @skip_unmarked_function() -> vector<64xf32> {
  %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
  return %cst : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_marked_function() -> vector<64xf32>
// CHECK-NEXT: %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %0 = ascendc.reg_tensor : <f32>
// CHECK-NEXT: %1 = builtin.unrealized_conversion_cast %0 : !ascendc.reg_tensor<f32> to vector<64xf32>
// CHECK-NEXT: %2 = ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK-NEXT: ascendc.duplicate_reg %0, %cst, %2 : !ascendc.reg_tensor<f32>, f32, !ascendc.mask_reg<f32>
// CHECK-NEXT: return %1 : vector<64xf32>
// CHECK-NEXT: }
func.func @lower_marked_function() -> vector<64xf32> attributes {ascvf2.vector_func} {
  %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
  return %cst : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_scalar_ops(%arg0: vector<64xi32>, %arg1: vector<64xi32>, %arg2: i32) -> vector<64xi32>
// CHECK: ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<i32>
// CHECK: ascendc.shift_lefts_reg
// CHECK-NOT: ascvf2.shls
func.func @lower_scalar_ops(%arg0: vector<64xi32>, %arg1: vector<64xi32>, %arg2: i32) -> vector<64xi32> attributes {ascvf2.vector_func} {
  %result = ascvf2.shls %arg0, %arg2 : vector<64xi32>, i32
  return %result : vector<64xi32>
}

// CHECK-LABEL: func.func @lower_math_and_scalar_duplicate(%arg0: vector<64xf32>, %arg1: f32) -> vector<64xf32>
// CHECK: ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK: ascendc.exp_reg
// CHECK: ascendc.duplicate_reg
// CHECK: ascendc.add_reg
// CHECK-NOT: math.exp
// CHECK-NOT: ascvf2.adds
func.func @lower_math_and_scalar_duplicate(%arg0: vector<64xf32>, %arg1: f32) -> vector<64xf32> attributes {ascvf2.vector_func} {
  %exp = math.exp %arg0 : vector<64xf32>
  %result = ascvf2.adds %exp, %arg1 : vector<64xf32>, f32
  return %result : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_fused_operations(%arg0: vector<64xf32>, %arg1: vector<64xf32>, %arg2: vector<64xf32>) -> vector<64xf32>
// CHECK: ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK: ascendc.fused_exp_sub_reg {{.*}} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK: ascvf2.simple_mask_reg static 5 : !ascendc.mask_reg<f32>
// CHECK: ascendc.fused_abs_sub_reg {{.*}} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NOT: ascvf2.fused_exp_sub
// CHECK-NOT: ascvf2.fused_abs_sub
// CHECK-NOT: vector.mask
func.func @lower_fused_operations(%arg0: vector<64xf32>, %arg1: vector<64xf32>, %arg2: vector<64xf32>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  %exp = ascvf2.fused_exp_sub %arg0, %arg1 : vector<64xf32>
  %mask = vector.constant_mask [5] : vector<64xi1>
  %result = vector.mask %mask { ascvf2.fused_abs_sub %exp, %arg2 : vector<64xf32> } : vector<64xi1> -> vector<64xf32>
  return %result : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_partial_width_masked_arithmetic(%arg0: vector<32xf32>, %arg1: vector<32xf32>, %arg2: vector<32xf32>) -> vector<32xf32>
// CHECK: ascvf2.simple_mask_reg static 32 : !ascendc.mask_reg<f32>
// CHECK: ascvf2.simple_mask_reg static 5 : !ascendc.mask_reg<f32>
// CHECK: ascendc.add_reg
// CHECK-NOT: vector.mask
func.func @lower_partial_width_masked_arithmetic(%arg0: vector<32xf32>, %arg1: vector<32xf32>, %arg2: vector<32xf32>) -> vector<32xf32> attributes {ascvf2.vector_func} {
  %full = arith.addf %arg0, %arg1 : vector<32xf32>
  %mask = vector.constant_mask [5] : vector<32xi1>
  %result = vector.mask %mask { arith.addf %full, %arg2 : vector<32xf32> } : vector<32xi1> -> vector<32xf32>
  return %result : vector<32xf32>
}

// CHECK-LABEL: func.func @lower_masked_arithmetic_with_passthru
// CHECK: ascendc.add_reg
// CHECK: ascendc.select_reg {{.+}} : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NOT: vector.mask
func.func @lower_masked_arithmetic_with_passthru(%arg0: vector<32xf32>, %arg1: vector<32xf32>, %arg2: vector<32xf32>, %arg3: vector<32xf32>) -> vector<32xf32> attributes {ascvf2.vector_func} {
  %full = arith.addf %arg0, %arg1 : vector<32xf32>
  %mask = vector.constant_mask [5] : vector<32xi1>
  %result = vector.mask %mask, %arg3 { arith.addf %full, %arg2 : vector<32xf32> } : vector<32xi1> -> vector<32xf32>
  return %result : vector<32xf32>
}

// CHECK-LABEL: func.func @lower_dynamic_masked_arithmetic(%arg0: vector<4xi32>, %arg1: vector<4xi32>, %arg2: index) -> vector<4xi32> attributes {ascvf2.vector_func} {
// CHECK-NEXT: %0 = builtin.unrealized_conversion_cast %arg1 : vector<4xi32> to !ascendc.reg_tensor<i32>
// CHECK-NEXT: %1 = builtin.unrealized_conversion_cast %arg0 : vector<4xi32> to !ascendc.reg_tensor<i32>
// CHECK-NEXT: %2 = ascvf2.simple_mask_reg dynamic %arg2 : !ascendc.mask_reg<i32>
// CHECK-NEXT: %3 = ascendc.reg_tensor : <i32>
// CHECK-NEXT: %4 = builtin.unrealized_conversion_cast %3 : !ascendc.reg_tensor<i32> to vector<4xi32>
// CHECK-NEXT: ascendc.add_reg %3, %1, %0, %2 : !ascendc.reg_tensor<i32>, !ascendc.reg_tensor<i32>, !ascendc.reg_tensor<i32>, !ascendc.mask_reg<i32>
// CHECK-NEXT: return %4 : vector<4xi32>
// CHECK-NEXT: }
// CHECK-NOT: vector.create_mask
// CHECK-NOT: arith.index_cast
// CHECK-NOT: vector.mask
func.func @lower_dynamic_masked_arithmetic(%arg0: vector<4xi32>, %arg1: vector<4xi32>, %arg2: index) -> vector<4xi32> attributes {ascvf2.vector_func} {
  %mask = vector.create_mask %arg2 : vector<4xi1>
  %result = vector.mask %mask { arith.addi %arg0, %arg1 : vector<4xi32> } : vector<4xi1> -> vector<4xi32>
  return %result : vector<4xi32>
}

// CHECK-LABEL: func.func @lower_buffer_boundaries(%arg0: tensor<4xf32, #asctile.local<UB>>)
// CHECK: %0 = ascendc.local_tensor_auto veccalc() : <4xf32>
// CHECK: %1 = builtin.unrealized_conversion_cast %0 : !ascendc.local_tensor<4xf32> to tensor<4xf32, #asctile.local<UB>>
// CHECK: return %arg0, %1
func.func @lower_buffer_boundaries(%arg0: tensor<4xf32, #asctile.local<UB>>) -> (tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>) attributes {ascvf2.vector_func} {
  %buffer = ascvf2.to_buffer %arg0 : tensor<4xf32, #asctile.local<UB>> to memref<4xf32, 26>
  %tensor = ascvf2.to_tensor %buffer : memref<4xf32, 26> to tensor<4xf32, #asctile.local<UB>>
  %temporary = memref.alloca() : memref<4xf32, 26>
  %result = ascvf2.to_tensor %temporary : memref<4xf32, 26> to tensor<4xf32, #asctile.local<UB>>
  return %tensor, %result : tensor<4xf32, #asctile.local<UB>>, tensor<4xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_barrier() attributes {ascvf2.vector_func}
// CHECK: ascendc.local_mem_bar VEC_STORE, VEC_LOAD
// CHECK-NOT: ascvf2.barrier
func.func @lower_barrier() attributes {ascvf2.vector_func} {
  ascvf2.vf_group {
    ascvf2.barrier
    ascvf2.yield
  }
  return
}

// CHECK-LABEL: func.func @lower_contiguous_transfers(%arg0: memref<4xi32, 26>, %arg1: memref<4xi32, 26>, %arg2: memref<4xi32, 26>, %arg3: index) attributes {ascvf2.vector_func} {
// CHECK-NEXT: %0 = ascvf2.simple_mask_reg dynamic %arg3 : !ascendc.mask_reg<i32>
// CHECK-NEXT: %1 = ascendc.reg_tensor : <i32>
// CHECK-NEXT: %2 = emitasc.ptr_offset %arg0[%arg3] : memref<4xi32, 26>, memref<4xi32, 26>
// CHECK-NEXT: %3 = ascendc.unalign_reg : !ascendc.unalign_reg
// CHECK-NEXT: ascendc.vld_unalign_pre_reg %3, %2 : !ascendc.unalign_reg, memref<4xi32, 26>
// CHECK-NEXT: ascendc.vld_unalign_reg %1, %3, %2 : !ascendc.reg_tensor<i32>, !ascendc.unalign_reg, memref<4xi32, 26>
// CHECK-NEXT: %4 = ascendc.reg_tensor : <i32>
// CHECK-NEXT: %5 = emitasc.ptr_offset %arg1[%arg3] : memref<4xi32, 26>, memref<4xi32, 26>
// CHECK-NEXT: %6 = ascendc.unalign_reg : !ascendc.unalign_reg
// CHECK-NEXT: ascendc.vld_unalign_pre_reg %6, %5 : !ascendc.unalign_reg, memref<4xi32, 26>
// CHECK-NEXT: ascendc.vld_unalign_reg %4, %6, %5 : !ascendc.reg_tensor<i32>, !ascendc.unalign_reg, memref<4xi32, 26>
// CHECK-NEXT: %7 = ascendc.reg_tensor : <i32>
// CHECK-NEXT: ascendc.add_reg %7, %1, %4, %0 : !ascendc.reg_tensor<i32>, !ascendc.reg_tensor<i32>, !ascendc.reg_tensor<i32>, !ascendc.mask_reg
// CHECK-NEXT: %8 = emitasc.ptr_offset %arg2[%arg3] : memref<4xi32, 26>, memref<4xi32, 26>
// CHECK-NEXT: ascendc.data_copy_vst_reg %8, %7, %0 {dist = 16 : i32} : memref<4xi32, 26>, !ascendc.reg_tensor<i32>, !ascendc.mask_reg
// CHECK-NEXT: return
// CHECK-NEXT: }
// CHECK-NOT: vector.transfer_read
// CHECK-NOT: vector.transfer_write
func.func @lower_contiguous_transfers(%arg0: memref<4xi32, 26>, %arg1: memref<4xi32, 26>, %arg2: memref<4xi32, 26>, %arg3: index) attributes {ascvf2.vector_func} {
  %pad = arith.constant 0 : i32
  %mask = vector.create_mask %arg3 : vector<4xi1>
  %lhs = vector.transfer_read %arg0[%arg3], %pad, %mask {ascvf2.unalign, in_bounds = [true]} : memref<4xi32, 26>, vector<4xi32>
  %rhs = vector.transfer_read %arg1[%arg3], %pad, %mask {ascvf2.unalign, in_bounds = [true]} : memref<4xi32, 26>, vector<4xi32>
  %result = vector.mask %mask { arith.addi %lhs, %rhs : vector<4xi32> } : vector<4xi1> -> vector<4xi32>
  vector.transfer_write %result, %arg2[%arg3], %mask {in_bounds = [true]} : vector<4xi32>, memref<4xi32, 26>
  return
}

// CHECK-LABEL: func.func @lower_broadcast_transfer_read(%arg0: memref<1xf32, 26>, %arg1: index) -> vector<32xf32>
// CHECK: emitasc.ptr_offset
// CHECK: ascendc.data_copy_vld_reg {{.*}} {dist = 3 : i32} : !ascendc.reg_tensor<f32>, memref<1xf32, 26>
// CHECK-NOT: vector.transfer_read
func.func @lower_broadcast_transfer_read(%arg0: memref<1xf32, 26>, %arg1: index) -> vector<32xf32> attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.0 : f32
  %result = vector.transfer_read %arg0[%arg1], %pad {in_bounds = [true], permutation_map = affine_map<(d0) -> (0)>} : memref<1xf32, 26>, vector<32xf32>
  return %result : vector<32xf32>
}

// CHECK-LABEL: func.func @lower_vector_broadcast(%arg0: vector<1xf32>, %arg1: memref<32xf32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
// CHECK:      %0 = builtin.unrealized_conversion_cast %arg0 : vector<1xf32> to !ascendc.reg_tensor<f32>
// CHECK-NEXT: %1 = ascendc.reg_tensor : <f32>
// CHECK-NEXT: %2 = ascvf2.simple_mask_reg static 32 : !ascendc.mask_reg<f32>
// CHECK-NEXT: ascendc.duplicate_reg %1, %0, %2 : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NEXT: %3 = emitasc.ptr_offset %arg1[%arg2] : memref<32xf32, 26>, memref<32xf32, 26>
// CHECK-NEXT: %4 = ascendc.unalign_reg : !ascendc.unalign_reg
// CHECK-NEXT: ascendc.vst_unalign_reg %3, %1, %4 : memref<32xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.unalign_reg
// CHECK-NEXT: %5 = arith.addi %arg2, %c32 : index
// CHECK-NEXT: %6 = emitasc.ptr_offset %arg1[%5] : memref<32xf32, 26>, memref<32xf32, 26>
// CHECK-NEXT: ascendc.vst_unalign_post_reg %6, %4, %c0 : memref<32xf32, 26>, !ascendc.unalign_reg, index
// CHECK-NEXT: return
// CHECK-NEXT: }
// CHECK-NOT: vector.broadcast
func.func @lower_vector_broadcast(%arg0: vector<1xf32>, %arg1: memref<32xf32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  %result = vector.broadcast %arg0 : vector<1xf32> to vector<32xf32>
  vector.transfer_write %result, %arg1[%arg2] {ascvf2.unalign, in_bounds = [true]} : vector<32xf32>, memref<32xf32, 26>
  return
}

// CHECK-LABEL: func.func @lower_single_element_transfer_read(%arg0: memref<1xf32, 26>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
// CHECK: %1 = builtin.unrealized_conversion_cast %0 : !ascendc.reg_tensor<f32> to vector<1xf32>
// CHECK: %2 = emitasc.ptr_offset %arg0[%arg1] : memref<1xf32, 26>, memref<1xf32, 26>
// CHECK: ascendc.data_copy_vld_reg %0, %2 {dist = 3 : i32} : !ascendc.reg_tensor<f32>, memref<1xf32, 26>
// CHECK-NOT: vld_unalign
func.func @lower_single_element_transfer_read(%arg0: memref<1xf32, 26>, %arg1: index) -> vector<1xf32> attributes {ascvf2.vector_func} {
  %pad = arith.constant 0.0 : f32
  %result = vector.transfer_read %arg0[%arg1], %pad {in_bounds = [true]} : memref<1xf32, 26>, vector<1xf32>
  return %result : vector<1xf32>
}

// CHECK-LABEL: func.func @lower_first_element_store_b8(%arg0: vector<1xi8>, %arg1: memref<1xi8, 26>, %arg2: index) attributes {ascvf2.vector_func}
// CHECK: ascvf2.simple_mask_reg static 1 : !ascendc.mask_reg<i8>
// CHECK: ascendc.data_copy_vst_reg {{.*}} {dist = 3 : i32} : memref<1xi8, 26>, !ascendc.reg_tensor<i8>, !ascendc.mask_reg
func.func @lower_first_element_store_b8(%arg0: vector<1xi8>, %arg1: memref<1xi8, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  vector.transfer_write %arg0, %arg1[%arg2] {in_bounds = [true]} : vector<1xi8>, memref<1xi8, 26>
  return
}

// CHECK-LABEL: func.func @lower_first_element_store_b16(%arg0: vector<1xf16>, %arg1: memref<1xf16, 26>, %arg2: index) attributes {ascvf2.vector_func}
// CHECK: ascvf2.simple_mask_reg static 1 : !ascendc.mask_reg<f16>
// CHECK: ascendc.data_copy_vst_reg {{.*}} {dist = 4 : i32} : memref<1xf16, 26>, !ascendc.reg_tensor<f16>, !ascendc.mask_reg
func.func @lower_first_element_store_b16(%arg0: vector<1xf16>, %arg1: memref<1xf16, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  vector.transfer_write %arg0, %arg1[%arg2] {in_bounds = [true]} : vector<1xf16>, memref<1xf16, 26>
  return
}

// CHECK-LABEL: func.func @lower_first_element_store_b32(%arg0: vector<1xf32>, %arg1: memref<1xf32, 26>, %arg2: index) attributes {ascvf2.vector_func}
// CHECK: ascvf2.simple_mask_reg static 1 : !ascendc.mask_reg<f32>
// CHECK: ascendc.data_copy_vst_reg {{.*}} {dist = 5 : i32} : memref<1xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
func.func @lower_first_element_store_b32(%arg0: vector<1xf32>, %arg1: memref<1xf32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  vector.transfer_write %arg0, %arg1[%arg2] {in_bounds = [true]} : vector<1xf32>, memref<1xf32, 26>
  return
}

// CHECK-LABEL: func.func @lower_reductions(%arg0: vector<64xf32>, %arg1: vector<64xi32>) -> (vector<1xf32>, vector<1xf32>, vector<1xi32>)
// CHECK: ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK: ascendc.reduce_sum_reg
// CHECK: ascendc.reduce_max_reg
// CHECK: ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<i32>
// CHECK: ascendc.reduce_min_reg
// CHECK-NOT: ascvf2.reduce
func.func @lower_reductions(%arg0: vector<64xf32>, %arg1: vector<64xi32>) -> (vector<1xf32>, vector<1xf32>, vector<1xi32>) attributes {ascvf2.vector_func} {
  %sum = ascvf2.reduce <sum> %arg0 [0 : i32] : vector<64xf32> to vector<1xf32>
  %max = ascvf2.reduce <max> %arg0 [0 : i32] : vector<64xf32> to vector<1xf32>
  %min = ascvf2.reduce <min> %arg1 [0 : i32] : vector<64xi32> to vector<1xi32>
  return %sum, %max, %min : vector<1xf32>, vector<1xf32>, vector<1xi32>
}

// CHECK-LABEL: func.func @convert_for_edge(%arg0: index, %arg1: index, %arg2: index) -> vector<4xf32>
// CHECK: %cst = arith.constant 0.000000e+00 : f32
// CHECK: %0 = ascendc.reg_tensor : <f32>
// CHECK: ascvf2.simple_mask_reg static 4 : !ascendc.mask_reg<f32>
// CHECK: ascendc.duplicate_reg %0, %cst
// CHECK: %2 = builtin.unrealized_conversion_cast %0 : !ascendc.reg_tensor<f32> to vector<4xf32>
// CHECK: return %2
func.func @convert_for_edge(%arg0: index, %arg1: index, %arg2: index) -> vector<4xf32> attributes {ascvf2.vector_func} {
  %cst = arith.constant dense<0.000000e+00> : vector<4xf32>
  %loop = scf.for %arg3 = %arg0 to %arg1 step %arg2 iter_args(%arg4 = %cst) -> (vector<4xf32>) {
    %cast = builtin.unrealized_conversion_cast %arg4 : vector<4xf32> to !ascendc.reg_tensor<f32>
    %result = builtin.unrealized_conversion_cast %cast : !ascendc.reg_tensor<f32> to vector<4xf32>
    scf.yield %result : vector<4xf32>
  }
  return %loop : vector<4xf32>
}

// CHECK-LABEL: func.func @lower_arange
// CHECK-NEXT: %0 = ascendc.reg_tensor : <f32>
// CHECK-NEXT: %1 = builtin.unrealized_conversion_cast %0 : !ascendc.reg_tensor<f32> to vector<64xf32>
// CHECK-NEXT: ascendc.arange_reg %0, %arg0 : !ascendc.reg_tensor<f32>, f32
// CHECK-NEXT: return %1 : vector<64xf32>
// CHECK-NEXT: }
func.func @lower_arange(%arg0: f32) -> vector<64xf32> attributes {ascvf2.vector_func} {
  %result = ascvf2.arange %arg0 : f32 to vector<64xf32>
  return %result : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_masked_arange
// CHECK: %[[MASK:.*]] = ascvf2.simple_mask_reg dynamic %arg1 : !ascendc.mask_reg<f32>
// CHECK: ascendc.arange_reg
// CHECK: ascendc.select_reg {{.*}}, %[[MASK]] : !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NOT: vector.mask
// CHECK: return
func.func @lower_masked_arange(%arg0: f32, %arg1: index, %passthru: vector<4xf32>) -> vector<4xf32> attributes {ascvf2.vector_func} {
  %mask = vector.create_mask %arg1 : vector<4xi1>
  %result = vector.mask %mask, %passthru { ascvf2.arange %arg0 : f32 to vector<4xf32> } : vector<4xi1> -> vector<4xf32>
  return %result : vector<4xf32>
}

// CHECK-LABEL: func.func @lower_aligned_transfer_read(%arg0: memref<64xf32, 26>) -> vector<64xf32> attributes {ascvf2.vector_func} {
// CHECK: %0 = ascendc.reg_tensor : <f32>
// CHECK: %1 = builtin.unrealized_conversion_cast %0 : !ascendc.reg_tensor<f32> to vector<64xf32>
// CHECK: %2 = emitasc.ptr_offset %arg0[%c32] : memref<64xf32, 26>, memref<64xf32, 26>
// CHECK: ascendc.data_copy_vld_reg %0, %2 {dist = 0 : i32} : !ascendc.reg_tensor<f32>, memref<64xf32, 26>
// CHECK-NOT: vld_unalign
func.func @lower_aligned_transfer_read(%arg0: memref<64xf32, 26>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  %c32 = arith.constant 32 : index
  %pad = arith.constant 0.000000e+00 : f32
  %result = vector.transfer_read %arg0[%c32], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  return %result : vector<64xf32>
}

// CHECK-LABEL: func.func @lower_aligned_transfer_write(%arg0: vector<64xf32>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
// CHECK: %0 = builtin.unrealized_conversion_cast %arg0 : vector<64xf32> to !ascendc.reg_tensor<f32>
// CHECK: %1 = ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK: %2 = emitasc.ptr_offset %arg1[%c32] : memref<64xf32, 26>, memref<64xf32, 26>
// CHECK: ascendc.data_copy_vst_reg %2, %0, %1 {dist = 16 : i32} : memref<64xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NOT: vst_unalign
func.func @lower_aligned_transfer_write(%arg0: vector<64xf32>, %arg1: memref<64xf32, 26>) attributes {ascvf2.vector_func} {
  %c32 = arith.constant 32 : index
  vector.transfer_write %arg0, %arg1[%c32] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  return
}

// CHECK-LABEL: func.func @lower_unaligned_transfers(%arg0: memref<128xf32, 26>, %arg1: memref<128xf32, 26>) attributes {ascvf2.vector_func} {
// CHECK:      %0 = ascendc.reg_tensor : <f32>
// CHECK-NEXT: %1 = emitasc.ptr_offset %arg0[%c1] : memref<128xf32, 26>, memref<128xf32, 26>
// CHECK-NEXT: %2 = ascendc.unalign_reg : !ascendc.unalign_reg
// CHECK-NEXT: ascendc.vld_unalign_pre_reg %2, %1 : !ascendc.unalign_reg, memref<128xf32, 26>
// CHECK-NEXT: ascendc.vld_unalign_reg %0, %2, %1 : !ascendc.reg_tensor<f32>, !ascendc.unalign_reg, memref<128xf32, 26>
// CHECK-NEXT: %3 = emitasc.ptr_offset %arg1[%c1] : memref<128xf32, 26>, memref<128xf32, 26>
// CHECK-NEXT: %4 = ascendc.unalign_reg : !ascendc.unalign_reg
// CHECK-NEXT: ascendc.vst_unalign_reg %3, %0, %4 : memref<128xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.unalign_reg
// CHECK-NEXT: %5 = emitasc.ptr_offset %arg1[%c65] : memref<128xf32, 26>, memref<128xf32, 26>
// CHECK-NEXT: ascendc.vst_unalign_post_reg %5, %4, %c0 : memref<128xf32, 26>, !ascendc.unalign_reg, index
// CHECK-NEXT: return
// CHECK-NEXT: }
func.func @lower_unaligned_transfers(%arg0: memref<128xf32, 26>, %arg1: memref<128xf32, 26>) attributes {ascvf2.vector_func} {
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0.000000e+00 : f32
  %read = vector.transfer_read %arg0[%c1], %pad {ascvf2.unalign, in_bounds = [true]} : memref<128xf32, 26>, vector<64xf32>
  vector.transfer_write %read, %arg1[%c1] {ascvf2.unalign, in_bounds = [true]} : vector<64xf32>, memref<128xf32, 26>
  return
}

// CHECK-LABEL: func.func @lower_masked_unaligned_write(%arg0: vector<64xf32>, %arg1: memref<128xf32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
// CHECK:      %0 = builtin.unrealized_conversion_cast %arg0 : vector<64xf32> to !ascendc.reg_tensor<f32>
// CHECK-NEXT: %1 = ascvf2.simple_mask_reg dynamic %arg2 : !ascendc.mask_reg<f32>
// CHECK-NEXT: %2 = emitasc.ptr_offset %arg1[%c1] : memref<128xf32, 26>, memref<128xf32, 26>
// CHECK-NEXT: ascendc.data_copy_vst_reg %2, %0, %1 {dist = 16 : i32} : memref<128xf32, 26>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NEXT: return
// CHECK-NEXT: }
// CHECK-NOT: vst_unalign
func.func @lower_masked_unaligned_write(%arg0: vector<64xf32>, %arg1: memref<128xf32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  %c1 = arith.constant 1 : index
  %mask = vector.create_mask %arg2 : vector<64xi1>
  vector.transfer_write %arg0, %arg1[%c1], %mask {ascvf2.unalign, in_bounds = [true]} : vector<64xf32>, memref<128xf32, 26>
  return
}

// CHECK-LABEL: func.func @lower_cast_reg_constant_mask_default
// CHECK: %[[src:.*]] = ascendc.reg_tensor : <f32>
// CHECK-NEXT: ascendc.data_copy_vld_reg %[[src]], {{.*}} : !ascendc.reg_tensor<f32>, memref<64xf32, 26>
// CHECK-NEXT: %[[mask:.*]] = ascvf2.simple_mask_reg static 48 : !ascendc.mask_reg<f32>
// CHECK-NEXT: %[[reg:.*]] = ascendc.reg_tensor : <f16>
// CHECK-NEXT: ascendc.cast_reg %[[reg]], %[[src]], %[[mask]] {roundMode = 1 : i32} : !ascendc.reg_tensor<f16>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg
// CHECK-NEXT: %[[storeMask:.*]] = ascvf2.simple_mask_reg static 64 : !ascendc.mask_reg<f32>
// CHECK-NEXT: ascendc.data_copy_vst_reg {{.*}}, %[[reg]], %[[storeMask]] {dist = 7 : i32} : memref<64xf16, 26>, !ascendc.reg_tensor<f16>, !ascendc.mask_reg
// CHECK-NOT: vector.constant_mask
// CHECK-NOT: vector.mask
// CHECK-NOT: ascvf2.cast
func.func @lower_cast_reg_constant_mask_default(%arg0: memref<64xf32, 26>, %arg1: memref<64xf16, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %src = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  %mask = vector.constant_mask [48] : vector<64xi1>
  %cast = vector.mask %mask { ascvf2.cast <default> %src : vector<64xf32> to vector<64xf16> } : vector<64xi1> -> vector<64xf16>
  vector.transfer_write %cast, %arg1[%c0] {in_bounds = [true], ascvf2.store_pack} : vector<64xf16>, memref<64xf16, 26>
  return
}

// CHECK-LABEL: func.func @lower_cast_chain_shared_mask(%arg0: memref<64xf32, 26>, %arg1: memref<64xi32, 26>, %arg2: index) attributes {ascvf2.vector_func}
// CHECK: %[[mask:.*]] = ascvf2.simple_mask_reg dynamic %arg2 : !ascendc.mask_reg<{{(f32|i32)}}>
// CHECK: ascendc.cast_reg {{.*}} {roundMode = 1 : i32} : !ascendc.reg_tensor<f16>, !ascendc.reg_tensor<f32>, !ascendc.mask_reg<{{(f32|i32)}}>
// CHECK: ascendc.cast_reg {{.*}} {roundMode = 5 : i32} : !ascendc.reg_tensor<i32>, !ascendc.reg_tensor<f16>, !ascendc.mask_reg<{{(f32|i32)}}>
// CHECK-NOT: vector.create_mask
// CHECK-NOT: vector.mask
// CHECK-NOT: ascvf2.cast
func.func @lower_cast_chain_shared_mask(%arg0: memref<64xf32, 26>, %arg1: memref<64xi32, 26>, %arg2: index) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %src = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  %mask = vector.create_mask %arg2 : vector<64xi1>
  %narrow = vector.mask %mask { ascvf2.cast <default> %src : vector<64xf32> to vector<64xf16> } : vector<64xi1> -> vector<64xf16>
  %wide = vector.mask %mask { ascvf2.cast <default> %narrow : vector<64xf16> to vector<64xi32> } : vector<64xi1> -> vector<64xi32>
  vector.transfer_write %wide, %arg1[%c0] {in_bounds = [true]} : vector<64xi32>, memref<64xi32, 26>
  return
}
