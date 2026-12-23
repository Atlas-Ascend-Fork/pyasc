// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -ascvf2-vectorize -canonicalize -cse %s | FileCheck %s

module attributes {asc.vf_vec_len = 256 : i32} {

// CHECK-LABEL: func.func @elementwise_nested_chain(%arg0: tensor<2x128xf32, #asctile.local<UB>>, %arg1: tensor<2x128xf32, #asctile.local<UB>>) -> (tensor<2x128xf32, #asctile.local<UB>>, tensor<2x128xf32, #asctile.local<UB>>) attributes {ascvf2.vector_func} {
// CHECK: %[[FIRST:.*]] = memref.alloca() : memref<2x128xf32, 26>
// CHECK: affine.for %arg2 = 0 to 2 {
// CHECK: affine.for %arg3 = 0 to 128 step 64 {
// CHECK: vector.transfer_read
// CHECK: arith.subf
// CHECK: vector.transfer_write
// CHECK: }
// CHECK: }
// CHECK: ascvf2.to_tensor
// CHECK: %[[SECOND:.*]] = memref.alloca() : memref<2x128xf32, 26>
// CHECK: affine.for %arg2 = 0 to 2 {
// CHECK: affine.for %arg3 = 0 to 128 step 64 {
// CHECK: vector.transfer_read
// CHECK: arith.mulf
// CHECK: vector.transfer_write
// CHECK: }
// CHECK: }
// CHECK: ascvf2.to_tensor
// CHECK: return
func.func @elementwise_nested_chain(%arg0: tensor<2x128xf32, #asctile.local<UB>>, %arg1: tensor<2x128xf32, #asctile.local<UB>>) -> (tensor<2x128xf32, #asctile.local<UB>>, tensor<2x128xf32, #asctile.local<UB>>) attributes {ascvf2.vector_func} {
  %0 = arith.subf %arg0, %arg1 : tensor<2x128xf32, #asctile.local<UB>>
  %1 = arith.mulf %0, %arg0 : tensor<2x128xf32, #asctile.local<UB>>
  return %0, %1 : tensor<2x128xf32, #asctile.local<UB>>, tensor<2x128xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @integer_tail_and_mask(%arg0: tensor<129xi32, #asctile.local<UB>>, %arg1: tensor<129xi32, #asctile.local<UB>>) -> tensor<129xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 129 step 64 {
// CHECK: affine.apply #map
// CHECK: vector.create_mask
// CHECK: vector.transfer_read
// CHECK: vector.mask
// CHECK: arith.subi
// CHECK: vector.transfer_write
// CHECK: }
// CHECK: ascvf2.to_tensor
func.func @integer_tail_and_mask(%arg0: tensor<129xi32, #asctile.local<UB>>, %arg1: tensor<129xi32, #asctile.local<UB>>) -> tensor<129xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.subi %arg0, %arg1 : tensor<129xi32, #asctile.local<UB>>
  return %0 : tensor<129xi32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @scalar_broadcast_nested(%arg0: tensor<1xf32, #asctile.local<UB>>, %arg1: tensor<32x32xf32, #asctile.local<UB>>) -> tensor<32x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK-NOT: vector.broadcast
// CHECK: affine.for %arg2 = 0 to 32 {
// CHECK: affine.for %arg3 = 0 to 32 step 32 {
// CHECK: vector.transfer_read %{{.+}}[%c0], %{{.+}} {in_bounds = [true], permutation_map = #map{{[0-9]+}}} : memref<1xf32, 26>, vector<32xf32>
// CHECK: vector.transfer_write
// CHECK: }
// CHECK: }
// CHECK: affine.for %arg2 = 0 to 32 {
// CHECK: affine.for %arg3 = 0 to 32 step 32 {
// CHECK: vector.transfer_read
// CHECK: arith.addf
// CHECK: vector.transfer_write
// CHECK: }
// CHECK: }
func.func @scalar_broadcast_nested(%arg0: tensor<1xf32, #asctile.local<UB>>, %arg1: tensor<32x32xf32, #asctile.local<UB>>) -> tensor<32x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.broadcast %arg0 : tensor<1xf32, #asctile.local<UB>> to tensor<32x32xf32, #asctile.local<UB>>
  %1 = arith.addf %0, %arg1 : tensor<32x32xf32, #asctile.local<UB>>
  return %1 : tensor<32x32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @row_broadcast_keeps_shape(%arg0: tensor<32x1xf32, #asctile.local<UB>>, %arg1: tensor<32x32xf32, #asctile.local<UB>>) -> tensor<32x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 32 {
// CHECK: affine.for %arg3 = 0 to 32 step 32 {
// CHECK: vector.broadcast %{{.+}} : vector<1xf32> to vector<32xf32>
// CHECK: arith.addf
// CHECK: }
// CHECK: }
func.func @row_broadcast_keeps_shape(%arg0: tensor<32x1xf32, #asctile.local<UB>>, %arg1: tensor<32x32xf32, #asctile.local<UB>>) -> tensor<32x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.broadcast %arg0 : tensor<32x1xf32, #asctile.local<UB>> to tensor<32x32xf32, #asctile.local<UB>>
  %1 = arith.addf %0, %arg1 : tensor<32x32xf32, #asctile.local<UB>>
  return %1 : tensor<32x32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @row_broadcast_copies_rows(%arg0: tensor<1x32xf32, #asctile.local<UB>>, %arg1: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[DST_BUF:.*]] = memref.alloca() : memref<16x32xf32, 26>
// CHECK: %[[SRC_BUF:.*]] = ascvf2.to_buffer %arg0 : tensor<1x32xf32, #asctile.local<UB>> to memref<1x32xf32, 26>
// CHECK: affine.for %arg2 = 0 to 16 {
// CHECK: affine.for %arg3 = 0 to 32 step 32 {
// CHECK: vector.transfer_read %[[SRC_BUF]]{{\[}}%c0, %arg3{{\]}}, {{.*}}{in_bounds = [true]} : memref<1x32xf32, 26>, vector<32xf32>
// CHECK: vector.transfer_write {{.*}}, %[[DST_BUF]][%arg2, %arg3], {{.*}}{in_bounds = [true]} : vector<32xf32>, memref<16x32xf32, 26>
// CHECK: }
// CHECK: }
// CHECK: ascvf2.to_tensor
// CHECK-NOT: vector.broadcast
func.func @row_broadcast_copies_rows(%arg0: tensor<1x32xf32, #asctile.local<UB>>, %arg1: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.broadcast %arg0 : tensor<1x32xf32, #asctile.local<UB>> to tensor<16x32xf32, #asctile.local<UB>>
  return %0 : tensor<16x32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @final_axis_reduction(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<2x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 2 {
// CHECK: affine.for %arg3 = 0 to 129 step 64 iter_args(%arg4 = %{{.+}}) -> (vector<64xf32>) {
// CHECK: affine.apply #map
// CHECK: vector.create_mask
// CHECK: arith.addf
// CHECK: }
// CHECK: }
// CHECK: ascvf2.reduce <sum>
// CHECK: vector.transfer_write
func.func @final_axis_reduction(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<2x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.addf %arg0, %arg1 : tensor<2x129xf32, #asctile.local<UB>>
  %1 = asctile.reduce <sum> %0 {dims = [1 : i32]} : tensor<2x129xf32, #asctile.local<UB>>, tensor<2x1xf32, #asctile.local<UB>>
  return %1 : tensor<2x1xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @final_axis_reduction_without_keep_dims(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<2xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[DST_BUF:.*]] = memref.alloca() : memref<2xf32, 26>
// CHECK: affine.for %arg2 = 0 to 2 {
// CHECK: affine.for %arg3 = 0 to 129 step 64 iter_args(%arg4 = %{{.+}}) -> (vector<64xf32>) {
// CHECK: ascvf2.reduce <sum>
// CHECK: vector.transfer_write %{{.+}}, %[[DST_BUF]][%arg2] {in_bounds = [true]} : vector<1xf32>, memref<2xf32, 26>
// CHECK: ascvf2.to_tensor %[[DST_BUF]] : memref<2xf32, 26> to tensor<2xf32, #asctile.local<UB>>
// CHECK: return
func.func @final_axis_reduction_without_keep_dims(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<2xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.addf %arg0, %arg1 : tensor<2x129xf32, #asctile.local<UB>>
  %1 = asctile.reduce <sum> %0 {dims = [1 : i32]} : tensor<2x129xf32, #asctile.local<UB>>, tensor<2xf32, #asctile.local<UB>>
  return %1 : tensor<2xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @reduce_as_1d_nested(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: arith.mulf
// CHECK: affine.for %arg2 = 0 to 2 iter_args(%{{.+}} = %{{.+}}) -> (vector<64xf32>) {
// CHECK: affine.for %{{.+}} = 0 to 129 step 64 iter_args(%{{.+}} = %{{.+}}) -> (vector<64xf32>) {
// CHECK: affine.apply #map
// CHECK: vector.create_mask
// CHECK: vector.transfer_read %{{.+}}[%{{.+}}, %{{.+}}]{{.+}} : memref<2x129xf32, 26>, vector<64xf32>
// CHECK: arith.minimumf
// CHECK: ascvf2.reduce <min>
// CHECK: vector.transfer_write
func.func @reduce_as_1d_nested(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.mulf %arg0, %arg1 : tensor<2x129xf32, #asctile.local<UB>>
  %1 = asctile.reduce_as_1d <min> %0 : tensor<2x129xf32, #asctile.local<UB>>, tensor<1xf32, #asctile.local<UB>>
  return %1 : tensor<1xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @reduce_as_1d_keep_dims(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<1x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: arith.addf
// CHECK: affine.for %arg2 = 0 to 2 iter_args(%{{.+}} = %{{.+}}) -> (vector<64xf32>) {
// CHECK: affine.for %{{.+}} = 0 to 129 step 64 iter_args(%{{.+}} = %{{.+}}) -> (vector<64xf32>) {
// CHECK: affine.apply #map
// CHECK: vector.create_mask
// CHECK: vector.transfer_read %{{.+}}[%{{.+}}, %{{.+}}]{{.+}} : memref<2x129xf32, 26>, vector<64xf32>
// CHECK: arith.maximumf
// CHECK: ascvf2.reduce <max>
// CHECK: vector.transfer_write %{{.+}}, %{{.+}}[%c0, %c0]
func.func @reduce_as_1d_keep_dims(%arg0: tensor<2x129xf32, #asctile.local<UB>>, %arg1: tensor<2x129xf32, #asctile.local<UB>>) -> tensor<1x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.addf %arg0, %arg1 : tensor<2x129xf32, #asctile.local<UB>>
  %1 = asctile.reduce_as_1d <max> %0 : tensor<2x129xf32, #asctile.local<UB>>, tensor<1x1xf32, #asctile.local<UB>>
  return %1 : tensor<1x1xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @asctile_scalar_and_unary_operations(%arg0: tensor<70xf32, #asctile.local<UB>>, %arg1: f32) -> tensor<70xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 70 step 64 {
// CHECK: vector.mask %{{.+}} { ascvf2.muls %{{.+}}, %arg1 : vector<64xf32>, f32 }
// CHECK: vector.mask %{{.+}} { ascvf2.relu %{{.+}} : vector<64xf32> }
// CHECK: }
func.func @asctile_scalar_and_unary_operations(%arg0: tensor<70xf32, #asctile.local<UB>>, %scalar: f32) -> tensor<70xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.muls %arg0, %scalar : tensor<70xf32, #asctile.local<UB>>
  %1 = asctile.relu %0 : tensor<70xf32, #asctile.local<UB>>
  return %1 : tensor<70xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @asctile_integer_operations(%arg0: tensor<70xi32, #asctile.local<UB>>, %arg1: i32) -> tensor<70xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 70 step 64 {
// CHECK: vector.mask %{{.+}} { ascvf2.shls %{{.+}}, %arg1 : vector<64xi32>, i32 }
// CHECK: vector.mask %{{.+}} { ascvf2.not %{{.+}} : vector<64xi32> }
// CHECK: }
func.func @asctile_integer_operations(%arg0: tensor<70xi32, #asctile.local<UB>>, %shift: i32) -> tensor<70xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.shls %arg0, %shift : tensor<70xi32, #asctile.local<UB>>
  %1 = asctile.bitwise_not %0 : tensor<70xi32, #asctile.local<UB>>
  return %1 : tensor<70xi32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @asctile_fused_operations(%arg0: tensor<70xf32, #asctile.local<UB>>, %arg1: tensor<70xf32, #asctile.local<UB>>) -> tensor<70xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: vector.mask %{{.+}} { ascvf2.fused_abs_sub %{{.+}}, %{{.+}} : vector<64xf32> }
// CHECK: vector.mask %{{.+}} { ascvf2.fused_exp_sub %{{.+}}, %{{.+}} : vector<64xf32> }
// CHECK-NOT: asctile.fused_abs_sub
// CHECK-NOT: asctile.fused_exp_sub
func.func @asctile_fused_operations(%arg0: tensor<70xf32, #asctile.local<UB>>, %arg1: tensor<70xf32, #asctile.local<UB>>) -> tensor<70xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.fused_abs_sub %arg0, %arg1 : tensor<70xf32, #asctile.local<UB>>
  %1 = asctile.fused_exp_sub %0, %arg1 : tensor<70xf32, #asctile.local<UB>>
  return %1 : tensor<70xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @select_with_scalar_compare(%arg0: tensor<64xi8, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>, %arg2: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[MASK_BUF:.*]] = memref.alloca() : memref<64xi1, 26>
// CHECK: affine.for %arg3 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xi8, 26>, vector<64xi8>
// CHECK: arith.cmpi ne
// CHECK: vector.transfer_write {{.*}} : vector<64xi1>, memref<64xi1, 26>
// CHECK: }
// CHECK: %[[DST_BUF:.*]] = memref.alloca() : memref<64xf32, 26>
// CHECK: affine.for %arg3 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}}%[[MASK_BUF]]{{.*}} : memref<64xi1, 26>, vector<64xi1>
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<64xf32>, memref<64xf32, 26>
// CHECK: }
// CHECK: ascvf2.to_tensor
// CHECK-NOT: asctile.cmps
func.func @select_with_scalar_compare(%arg0: tensor<64xi8, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>, %arg2: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %c0_i8 = arith.constant 0 : i8
  %0 = asctile.cmps NE %arg0, %c0_i8 : tensor<64xi8, #asctile.local<UB>>
  %1 = arith.select %0, %arg1, %arg2 : tensor<64xi1, #asctile.local<UB>>, tensor<64xf32, #asctile.local<UB>>
  return %1 : tensor<64xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @select_with_tail_mask(%arg0: tensor<72xi8, #asctile.local<UB>>, %arg1: tensor<72xf32, #asctile.local<UB>>, %arg2: tensor<72xf32, #asctile.local<UB>>) -> tensor<72xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg3 = 0 to 72 step 72 {
// CHECK: affine.apply #{{.*}}
// CHECK: vector.create_mask
// CHECK: vector.transfer_read %{{.+}} : memref<72xi8, 26>, vector<72xi8>
// CHECK: arith.cmpi ne
// CHECK: vector.transfer_write {{.*}} : vector<72xi1>, memref<72xi1, 26>
// CHECK: }
// CHECK: affine.for %arg3 = 0 to 72 step 64 {
// CHECK: affine.apply #{{.*}}
// CHECK: vector.create_mask
// CHECK: vector.transfer_read {{.*}} : memref<72xi1, 26>, vector<64xi1>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<64xf32>, memref<72xf32, 26>
// CHECK: ascvf2.to_tensor
func.func @select_with_tail_mask(%arg0: tensor<72xi8, #asctile.local<UB>>, %arg1: tensor<72xf32, #asctile.local<UB>>, %arg2: tensor<72xf32, #asctile.local<UB>>) -> tensor<72xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %c0_i8 = arith.constant 0 : i8
  %0 = asctile.cmps NE %arg0, %c0_i8 : tensor<72xi8, #asctile.local<UB>>
  %1 = arith.select %0, %arg1, %arg2 : tensor<72xi1, #asctile.local<UB>>, tensor<72xf32, #asctile.local<UB>>
  return %1 : tensor<72xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @select_with_tensor_compare(%arg0: tensor<64xi32, #asctile.local<UB>>, %arg1: tensor<64xi32, #asctile.local<UB>>) -> tensor<64xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg2 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xi32, 26>, vector<64xi32>
// CHECK: vector.transfer_read {{.*}} : memref<64xi32, 26>, vector<64xi32>
// CHECK: arith.cmpi sgt
// CHECK: vector.transfer_write {{.*}} : vector<64xi1>, memref<64xi1, 26>
// CHECK: }
// CHECK: affine.for %arg2 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xi1, 26>, vector<64xi1>
// CHECK: vector.transfer_read {{.*}} : memref<64xi32, 26>, vector<64xi32>
// CHECK: vector.transfer_read {{.*}} : memref<64xi32, 26>, vector<64xi32>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<64xi32>, memref<64xi32, 26>
func.func @select_with_tensor_compare(%arg0: tensor<64xi32, #asctile.local<UB>>, %arg1: tensor<64xi32, #asctile.local<UB>>) -> tensor<64xi32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.cmpi sgt, %arg0, %arg1 : tensor<64xi32, #asctile.local<UB>>
  %1 = arith.select %0, %arg0, %arg1 : tensor<64xi1, #asctile.local<UB>>, tensor<64xi32, #asctile.local<UB>>
  return %1 : tensor<64xi32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @select_with_runtime_scalar_compare(%arg0: tensor<64xf16, #asctile.local<UB>>{{.*}}) -> tensor<64xf16, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg3 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xf16, 26>, vector<64xf16>
// CHECK: vector.broadcast {{.*}} : f16 to vector<64xf16>
// CHECK: arith.cmpf olt
// CHECK: vector.transfer_write {{.*}} : vector<64xi1>, memref<64xi1, 26>
// CHECK: }
// CHECK: affine.for %arg3 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xi1, 26>, vector<64xi1>
// CHECK: vector.transfer_read {{.*}} : memref<64xf16, 26>, vector<64xf16>
// CHECK: vector.transfer_read {{.*}} : memref<64xf16, 26>, vector<64xf16>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<64xf16>, memref<64xf16, 26>
func.func @select_with_runtime_scalar_compare(%arg0: tensor<64xf16, #asctile.local<UB>>, %arg1: tensor<64xf16, #asctile.local<UB>>, %scalar: f16) -> tensor<64xf16, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.cmps LT %arg0, %scalar : tensor<64xf16, #asctile.local<UB>>
  %1 = arith.select %0, %arg0, %arg1 : tensor<64xi1, #asctile.local<UB>>, tensor<64xf16, #asctile.local<UB>>
  return %1 : tensor<64xf16, #asctile.local<UB>>
}

// A compare is vectorized on its own and returns the packed i1 mask tensor.
// CHECK-LABEL: func.func @standalone_compare(%arg0: tensor<64xf32, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xi1, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[MASK_BUF:.*]] = memref.alloca() : memref<64xi1, 26>
// CHECK: affine.for %arg2 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: arith.cmpf ogt
// CHECK: vector.transfer_write {{.*}} : vector<64xi1>, memref<64xi1, 26>
// CHECK: }
// CHECK: ascvf2.to_tensor
func.func @standalone_compare(%arg0: tensor<64xf32, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xi1, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.cmpf ogt, %arg0, %arg1 : tensor<64xf32, #asctile.local<UB>>
  return %0 : tensor<64xi1, #asctile.local<UB>>
}

// A select consumes the i1 condition tensor without any requirements on the compare that produced it.
// CHECK-LABEL: func.func @select_with_mask_argument(%arg0: tensor<64xi1, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>, %arg2: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[DST_BUF:.*]] = memref.alloca() : memref<64xf32, 26>
// CHECK: affine.for %arg3 = 0 to 64 step 64 {
// CHECK: vector.transfer_read {{.*}} : memref<64xi1, 26>, vector<64xi1>
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: vector.transfer_read {{.*}} : memref<64xf32, 26>, vector<64xf32>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<64xf32>, memref<64xf32, 26>
// CHECK: }
// CHECK: ascvf2.to_tensor
func.func @select_with_mask_argument(%arg0: tensor<64xi1, #asctile.local<UB>>, %arg1: tensor<64xf32, #asctile.local<UB>>, %arg2: tensor<64xf32, #asctile.local<UB>>) -> tensor<64xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = arith.select %arg0, %arg1, %arg2 : tensor<64xi1, #asctile.local<UB>>, tensor<64xf32, #asctile.local<UB>>
  return %0 : tensor<64xf32, #asctile.local<UB>>
}

// Sub-register mask chunks follow the AscVF layout: the compare writes register-sized mask units through UB memory.
// CHECK-LABEL: func.func @select_with_small_mask(%arg0: tensor<5x1xf32, #asctile.local<UB>>, %arg1: tensor<5x1xf32, #asctile.local<UB>>) -> tensor<5x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: %[[MASK_BUF:.*]] = memref.alloca() : memref<5x1xi1, 26>
// CHECK: affine.for %arg2 = 0 to 5 {
// CHECK: affine.for %arg3 = 0 to 1 {
// CHECK: vector.transfer_read {{.*}} : memref<5x1xf32, 26>, vector<1xf32>
// CHECK: arith.cmpf ogt
// CHECK: vector.transfer_write {{.*}} : vector<1xi1>, memref<5x1xi1, 26>
// CHECK: }
// CHECK: }
// CHECK: %[[DST_BUF:.*]] = memref.alloca() : memref<5x1xf32, 26>
// CHECK: affine.for %arg2 = 0 to 5 {
// CHECK: affine.for %arg3 = 0 to 1 {
// CHECK: vector.transfer_read {{.*}}%[[MASK_BUF]]{{.*}} : memref<5x1xi1, 26>, vector<1xi1>
// CHECK: arith.select
// CHECK: vector.transfer_write {{.*}} : vector<1xf32>, memref<5x1xf32, 26>
// CHECK: }
// CHECK: }
// CHECK: ascvf2.to_tensor
func.func @select_with_small_mask(%arg0: tensor<5x1xf32, #asctile.local<UB>>, %arg1: tensor<5x1xf32, #asctile.local<UB>>) -> tensor<5x1xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %cst = arith.constant 0.0 : f32
  %0 = asctile.cmps GT %arg0, %cst : tensor<5x1xf32, #asctile.local<UB>>
  %1 = arith.select %0, %arg0, %arg1 : tensor<5x1xi1, #asctile.local<UB>>, tensor<5x1xf32, #asctile.local<UB>>
  return %1 : tensor<5x1xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @cast_widen_f16_to_f32_tail(%arg0: tensor<96xf16, #asctile.local<UB>>) -> tensor<96xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
// CHECK: affine.for %arg1 = 0 to 96 step 64 {
// CHECK: %[[mask:.*]] = vector.create_mask
// CHECK: vector.transfer_read %{{.+}}, %{{.+}}, %[[mask]]
// CHECK: vector.mask %[[mask]] { ascvf2.cast <noround> %{{.+}} : vector<64xf16> to vector<64xf32> }
// CHECK: vector.transfer_write %{{.+}}, %{{.+}}, %[[mask]]
// CHECK: }
func.func @cast_widen_f16_to_f32_tail(%arg0: tensor<96xf16, #asctile.local<UB>>) -> tensor<96xf32, #asctile.local<UB>> attributes {ascvf2.vector_func} {
  %0 = asctile.cast <noround> %arg0 : tensor<96xf16, #asctile.local<UB>> to tensor<96xf32, #asctile.local<UB>>
  return %0 : tensor<96xf32, #asctile.local<UB>>
}

}
