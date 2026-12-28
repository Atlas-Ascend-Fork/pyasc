// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -split-input-file -asclower-asctile-data-transfer -canonicalize %s > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=RESULT < %t

// Check result casts separately from ordered writes. MLIR may materialize
// a result next to its allocation or after the last write to the buffer.

// CHECK-LABEL: func.func @lower_load_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<32x32xf32, #asctile.global> to !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:  %2 = arith.muli %arg1, %c32_i32 : i32
// CHECK-NEXT:  %3 = arith.addi %arg2, %2 : i32
// CHECK-NEXT:  %4 = ascendc.global_tensor.subindex %1[%3] : !ascendc.global_tensor<32x32xf32>, i32, !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:  %5 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:  %6 = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  %7 = arith.subi %c32_i32, %arg2 : i32
// CHECK-NEXT:  %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:  %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:  %10 = arith.minsi %9, %c16_i32 : i32
// CHECK-NEXT:  %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:  %12 = arith.subi %c32_i32, %10 : i32
// CHECK-NEXT:  %13 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:  %14 = arith.cmpi eq, %13, %c0_i32 : i32
// CHECK-NEXT:  %15 = arith.subi %c32_i32, %13 : i32
// CHECK-NEXT:  %16 = arith.select %14, %c0_i32, %15 : i32
// CHECK-NEXT:  %17 = arith.addi %11, %16 : i32
// CHECK-NEXT:  %18 = arith.addi %arg1, %c16_i32 : i32
// CHECK-NEXT:  %19 = arith.minsi %18, %c32_i32 : i32
// CHECK-NEXT:  %20 = arith.subi %19, %arg1 : i32
// CHECK-NEXT:  %21 = arith.maxsi %20, %c0_i32 : i32
// CHECK-NEXT:  %22 = arith.muli %12, %c4_i32 : i32
// CHECK-NEXT:  %23 = arith.divsi %16, %c4_i32 : i32
// CHECK-NEXT:  %24 = arith.subi %c64_i32, %17 : i32
// CHECK-NEXT:  %25 = arith.divsi %24, %c32_i32 : i32
// CHECK-NEXT:  %26 = ascendc.construct !ascendc.data_copy_ext_params(%21, %11, %22, %25, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  %27 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %23, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:  ascendc.data_copy_pad_l0_ext %5, %4, %26, %27 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<32x32xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:  return %6 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_load_static(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<16x16xf32, #asctile.local<UB>>
func.func @lower_load_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg1, %arg2], %cst : tensor<32x32xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_load_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<3x4x5x16xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<3x4x5x16xf32, #asctile.global> to !ascendc.global_tensor<3x4x5x16xf32>
// CHECK-NEXT:  %2 = arith.muli %arg3, %c16_i32 : i32
// CHECK-NEXT:  %3 = arith.addi %arg4, %2 : i32
// CHECK-NEXT:  %4 = arith.muli %arg2, %c80_i32 : i32
// CHECK-NEXT:  %5 = arith.addi %3, %4 : i32
// CHECK-NEXT:  %6 = arith.muli %arg1, %c320_i32 : i32
// CHECK-NEXT:  %7 = arith.addi %5, %6 : i32
// CHECK-NEXT:  %8 = ascendc.global_tensor.subindex %1[%7] : !ascendc.global_tensor<3x4x5x16xf32>, i32, !ascendc.global_tensor<3x4x5x16xf32>
// CHECK-NEXT:  %9 = ascendc.local_tensor_auto veccalc() : <2x2x3x8xf32>
// CHECK-NEXT:  %10 = builtin.unrealized_conversion_cast %9 : !ascendc.local_tensor<2x2x3x8xf32> to tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:  %11 = arith.subi %c16_i32, %arg4 : i32
// CHECK-NEXT:  %12 = arith.cmpi slt, %11, %c0_i32 : i32
// CHECK-NEXT:  %13 = arith.select %12, %c0_i32, %11 : i32
// CHECK-NEXT:  %14 = arith.minsi %13, %c8_i32 : i32
// CHECK-NEXT:  %15 = arith.muli %14, %c4_i32 : i32
// CHECK-NEXT:  %16 = arith.subi %c16_i32, %14 : i32
// CHECK-NEXT:  %17 = arith.remsi %15, %c32_i32 : i32
// CHECK-NEXT:  %18 = arith.cmpi eq, %17, %c0_i32 : i32
// CHECK-NEXT:  %19 = arith.subi %c32_i32, %17 : i32
// CHECK-NEXT:  %20 = arith.select %18, %c0_i32, %19 : i32
// CHECK-NEXT:  %21 = arith.addi %15, %20 : i32
// CHECK-NEXT:  %22 = arith.addi %arg1, %c2_i32 : i32
// CHECK-NEXT:  %23 = arith.minsi %22, %c3_i32 : i32
// CHECK-NEXT:  %24 = arith.subi %23, %arg1 : i32
// CHECK-NEXT:  %25 = arith.maxsi %24, %c0_i32 : i32
// CHECK-NEXT:  %26 = arith.muli %16, %c4_i32 : i32
// CHECK-NEXT:  %27 = arith.divsi %20, %c4_i32 : i32
// CHECK-NEXT:  %28 = arith.subi %c32_i32, %21 : i32
// CHECK-NEXT:  %29 = arith.divsi %28, %c32_i32 : i32
// CHECK-NEXT:  %30 = ascendc.construct !ascendc.data_copy_ext_params(%25, %15, %26, %29, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  %31 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %27, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:  ascendc.data_copy_pad_l0_ext %9, %8, %30, %31 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<2x2x3x8xf32>, !ascendc.global_tensor<3x4x5x16xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:  return %10 : tensor<2x2x3x8xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_load_4d_static(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %9 : !ascendc.local_tensor<2x2x3x8xf32> to tensor<2x2x3x8xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<2x2x3x8xf32, #asctile.local<UB>>
func.func @lower_load_4d_static(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<2x2x3x8xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<3x4x5x16xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg1, %arg2, %arg3, %arg4], %cst : tensor<3x4x5x16xf32, #asctile.global>, tensor<2x2x3x8xf32, #asctile.local<UB>>
  return %1: tensor<2x2x3x8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_load_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:       %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %2 = arith.muli %arg3, %arg2 : i32
// CHECK-NEXT:  %3 = arith.addi %arg4, %2 : i32
// CHECK-NEXT:  %4 = ascendc.global_tensor.subindex %1[%3] : !ascendc.global_tensor<?x?xf32>, i32, !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %5 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:  %6 = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  %7 = arith.subi %arg2, %arg4 : i32
// CHECK-NEXT:  %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:  %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:  %10 = arith.minsi %9, %c16_i32 : i32
// CHECK-NEXT:  %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:  %12 = arith.subi %arg2, %10 : i32
// CHECK-NEXT:  %13 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:  %14 = arith.cmpi eq, %13, %c0_i32 : i32
// CHECK-NEXT:  %15 = arith.subi %c32_i32, %13 : i32
// CHECK-NEXT:  %16 = arith.select %14, %c0_i32, %15 : i32
// CHECK-NEXT:  %17 = arith.addi %11, %16 : i32
// CHECK-NEXT:  %18 = arith.addi %arg3, %c16_i32 : i32
// CHECK-NEXT:  %19 = arith.minsi %arg1, %18 : i32
// CHECK-NEXT:  %20 = arith.subi %19, %arg3 : i32
// CHECK-NEXT:  %21 = arith.maxsi %20, %c0_i32 : i32
// CHECK-NEXT:  %22 = arith.muli %12, %c4_i32 : i32
// CHECK-NEXT:  %23 = arith.divsi %16, %c4_i32 : i32
// CHECK-NEXT:  %24 = arith.subi %c64_i32, %17 : i32
// CHECK-NEXT:  %25 = arith.divsi %24, %c32_i32 : i32
// CHECK-NEXT:  %26 = ascendc.construct !ascendc.data_copy_ext_params(%21, %11, %22, %25, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  %27 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %23, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:  ascendc.data_copy_pad_l0_ext %5, %4, %26, %27 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<?x?xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:  return %6 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_load_dynamic(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<16x16xf32, #asctile.local<UB>>
func.func @lower_load_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg3, %arg4], %cst : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_load_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
// CHECK:       %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %2 = arith.muli %arg3, %arg2 : i32
// CHECK-NEXT:  %3 = arith.addi %arg4, %2 : i32
// CHECK-NEXT:  %4 = ascendc.global_tensor.subindex %1[%3] : !ascendc.global_tensor<?x?xf32>, i32, !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %5 = ascendc.local_tensor_auto veccalc() : <16x16xf32>
// CHECK-NEXT:  %6 = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:  %7 = arith.subi %arg2, %arg4 : i32
// CHECK-NEXT:  %8 = arith.cmpi slt, %7, %c0_i32 : i32
// CHECK-NEXT:  %9 = arith.select %8, %c0_i32, %7 : i32
// CHECK-NEXT:  %10 = arith.minsi %arg6, %9 : i32
// CHECK-NEXT:  %11 = arith.muli %10, %c4_i32 : i32
// CHECK-NEXT:  %12 = arith.subi %arg2, %10 : i32
// CHECK-NEXT:  %13 = arith.remsi %11, %c32_i32 : i32
// CHECK-NEXT:  %14 = arith.cmpi eq, %13, %c0_i32 : i32
// CHECK-NEXT:  %15 = arith.subi %c32_i32, %13 : i32
// CHECK-NEXT:  %16 = arith.select %14, %c0_i32, %15 : i32
// CHECK-NEXT:  %17 = arith.addi %11, %16 : i32
// CHECK-NEXT:  %18 = arith.cmpi slt, %17, %c64_i32 : i32
// CHECK-NEXT:    scf.if %18 {
// CHECK-NEXT:  ascendc.duplicate_l2 %5, %cst, %c0_i32 : !ascendc.local_tensor<16x16xf32>, f32, i32
// CHECK-NEXT:  }
// CHECK-NEXT:  %19 = arith.addi %arg3, %c16_i32 : i32
// CHECK-NEXT:  %20 = arith.minsi %arg1, %19 : i32
// CHECK-NEXT:  %21 = arith.subi %20, %arg3 : i32
// CHECK-NEXT:  %22 = arith.maxsi %21, %c0_i32 : i32
// CHECK-NEXT:  %23 = arith.minsi %22, %arg5 : i32
// CHECK-NEXT:  %24 = arith.subi %c16_i32, %23 : i32
// CHECK-NEXT:  %25 = arith.cmpi sgt, %24, %c0_i32 : i32
// CHECK-NEXT:    scf.if %25 {
// CHECK-NEXT:    %32 = arith.muli %23, %c16_i32 : i32
// CHECK-NEXT:    %33 = ascendc.local_tensor.subindex %5[%32] : !ascendc.local_tensor<16x16xf32>, i32, !ascendc.local_tensor<16x16xf32>
// CHECK-NEXT:    %34 = arith.muli %24, %c16_i32 : i32
// CHECK-NEXT:  ascendc.duplicate_l2 %33, %cst, %34 {asc.cal_count_set} : !ascendc.local_tensor<16x16xf32>, f32, i32
// CHECK-NEXT:  }
// CHECK-NEXT:  %26 = arith.muli %12, %c4_i32 : i32
// CHECK-NEXT:  %27 = arith.divsi %16, %c4_i32 : i32
// CHECK-NEXT:  %28 = arith.subi %c64_i32, %17 : i32
// CHECK-NEXT:  %29 = arith.divsi %28, %c32_i32 : i32
// CHECK-NEXT:  %30 = ascendc.construct !ascendc.data_copy_ext_params(%23, %11, %26, %29, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  %31 = ascendc.construct !ascendc.data_copy_pad_ext_params<f32>(%c1_i32, %c0_i32, %27, %cst) [i32, i32, ui8, f32] : i32, i32, i32, f32
// CHECK-NEXT:  ascendc.data_copy_pad_l0_ext %5, %4, %30, %31 {direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<16x16xf32>, !ascendc.global_tensor<?x?xf32>, !ascendc.data_copy_ext_params, !ascendc.data_copy_pad_ext_params<f32>
// CHECK-NEXT:  return %6 : tensor<16x16xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_load_real_shape(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %5 : !ascendc.local_tensor<16x16xf32> to tensor<16x16xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<16x16xf32, #asctile.local<UB>>
func.func @lower_load_real_shape(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x16xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %cst = arith.constant 0.000000e+00 : f32
  %1 = asctile.load %0 [%arg3, %arg4], %cst, (%arg5, %arg6) : tensor<?x?xf32, #asctile.global>, tensor<16x16xf32, #asctile.local<UB>>
  return %1: tensor<16x16xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_store_static(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<16x16xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x16xf32>
// CHECK-NEXT:  %1 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : tensor<32x32xf32, #asctile.global> to !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:  %3 = arith.muli %arg2, %c32_i32 : i32
// CHECK-NEXT:  %4 = arith.addi %arg3, %3 : i32
// CHECK-NEXT:  %5 = ascendc.global_tensor.subindex %2[%4] : !ascendc.global_tensor<32x32xf32>, i32, !ascendc.global_tensor<32x32xf32>
// CHECK-NEXT:  %6 = arith.subi %c32_i32, %arg3 : i32
// CHECK-NEXT:  %7 = arith.cmpi slt, %6, %c0_i32 : i32
// CHECK-NEXT:  %8 = arith.select %7, %c0_i32, %6 : i32
// CHECK-NEXT:  %9 = arith.minsi %8, %c16_i32 : i32
// CHECK-NEXT:  %10 = arith.muli %9, %c4_i32 : i32
// CHECK-NEXT:  %11 = arith.subi %c16_i32, %9 : i32
// CHECK-NEXT:  %12 = arith.subi %c32_i32, %9 : i32
// CHECK-NEXT:  %13 = arith.cmpi sge, %arg2, %c0_i32 : i32
// CHECK-NEXT:  %14 = arith.select %13, %arg2, %c32_i32 : i32
// CHECK-NEXT:  %15 = arith.subi %c32_i32, %14 : i32
// CHECK-NEXT:  %16 = arith.minsi %15, %c16_i32 : i32
// CHECK-NEXT:  %17 = arith.maxsi %16, %c0_i32 : i32
// CHECK-NEXT:  %18 = arith.muli %11, %c4_i32 : i32
// CHECK-NEXT:  %19 = arith.divsi %18, %c32_i32 : i32
// CHECK-NEXT:  %20 = arith.muli %12, %c4_i32 : i32
// CHECK-NEXT:  %21 = ascendc.construct !ascendc.data_copy_ext_params(%17, %10, %19, %20, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_pad_l2_ext %5, %0, %21 {direction = #ascendc.copy_direction<veccalc, gm>} : !ascendc.global_tensor<32x32xf32>, !ascendc.local_tensor<16x16xf32>, !ascendc.data_copy_ext_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_store_static(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  asctile.store %arg1, %0 [%arg2, %arg3] : tensor<16x16xf32, #asctile.local<UB>>, tensor<32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_dynamic(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<16x16xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x16xf32>
// CHECK-NEXT:  %1 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %3 = arith.muli %arg2, %arg5 : i32
// CHECK-NEXT:  %4 = arith.addi %arg3, %3 : i32
// CHECK-NEXT:  %5 = ascendc.global_tensor.subindex %2[%4] : !ascendc.global_tensor<?x?xf32>, i32, !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %6 = arith.subi %arg5, %arg3 : i32
// CHECK-NEXT:  %7 = arith.cmpi slt, %6, %c0_i32 : i32
// CHECK-NEXT:  %8 = arith.select %7, %c0_i32, %6 : i32
// CHECK-NEXT:  %9 = arith.minsi %8, %c16_i32 : i32
// CHECK-NEXT:  %10 = arith.muli %9, %c4_i32 : i32
// CHECK-NEXT:  %11 = arith.subi %c16_i32, %9 : i32
// CHECK-NEXT:  %12 = arith.subi %arg5, %9 : i32
// CHECK-NEXT:  %13 = arith.cmpi sge, %arg2, %c0_i32 : i32
// CHECK-NEXT:  %14 = arith.select %13, %arg2, %arg4 : i32
// CHECK-NEXT:  %15 = arith.subi %arg4, %14 : i32
// CHECK-NEXT:  %16 = arith.minsi %15, %c16_i32 : i32
// CHECK-NEXT:  %17 = arith.maxsi %16, %c0_i32 : i32
// CHECK-NEXT:  %18 = arith.muli %11, %c4_i32 : i32
// CHECK-NEXT:  %19 = arith.divsi %18, %c32_i32 : i32
// CHECK-NEXT:  %20 = arith.muli %12, %c4_i32 : i32
// CHECK-NEXT:  %21 = ascendc.construct !ascendc.data_copy_ext_params(%17, %10, %19, %20, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_pad_l2_ext %5, %0, %21 {direction = #ascendc.copy_direction<veccalc, gm>} : !ascendc.global_tensor<?x?xf32>, !ascendc.local_tensor<16x16xf32>, !ascendc.data_copy_ext_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_store_dynamic(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  asctile.store %arg1, %0 [%arg2, %arg3] : tensor<16x16xf32, #asctile.local<UB>>, tensor<?x?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_fixpipe_static(
// CHECK: %[[NONNEG_N:.*]] = arith.cmpi sge, %arg3, %c0_i32
// CHECK: %[[SAFE_N:.*]] = arith.select %[[NONNEG_N]], %arg3, %c32_i32
// CHECK: %[[LEFT_N:.*]] = arith.subi %c32_i32, %[[SAFE_N]]
// CHECK: %[[TILE_N:.*]] = arith.minsi %[[LEFT_N]], %c16_i32
// CHECK: %[[N:.*]] = arith.maxsi %[[TILE_N]], %c0_i32
// CHECK: %[[NONNEG_M:.*]] = arith.cmpi sge, %arg2, %c0_i32
// CHECK: %[[SAFE_M:.*]] = arith.select %[[NONNEG_M]], %arg2, %c32_i32
// CHECK: %[[LEFT_M:.*]] = arith.subi %c32_i32, %[[SAFE_M]]
// CHECK: %[[TILE_M:.*]] = arith.minsi %[[LEFT_M]], %c16_i32
// CHECK: %[[M:.*]] = arith.maxsi %[[TILE_M]], %c0_i32
// CHECK: %[[HAS_M:.*]] = arith.cmpi sgt, %[[M]], %c0_i32
// CHECK: %[[HAS_N:.*]] = arith.cmpi sgt, %[[N]], %c0_i32
// CHECK: %[[ACTIVE:.*]] = arith.andi %[[HAS_M]], %[[HAS_N]]
// CHECK-NOT: ascendc.global_tensor.subindex
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[ROW:.*]] = arith.muli %arg2, %c32_i32
// CHECK: %[[OFFSET:.*]] = arith.addi %arg3, %[[ROW]]
// CHECK: %[[GM:.*]] = ascendc.global_tensor.subindex {{.*}}[%[[OFFSET]]]
// CHECK: %[[PARAMS:.*]] = emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = %[[N]] : i32, "mSize" = %[[M]] : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c32_i32 : i32)
// CHECK: %[[LAYOUT:.*]] = ascendc.construct !ascendc.co2_layout(%c1_i32)
// CHECK: %[[CONFIG:.*]] = ascendc.construct !ascendc.fixpipe_config(%[[LAYOUT]]) constexpr static
// CHECK: ascendc.fixpipe %[[GM]], {{.*}}, %[[PARAMS]], %[[CONFIG]] {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
// CHECK-NEXT: return
func.func @lower_store_fixpipe_static(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3] : tensor<16x16xf32, #asctile.local<L0C>>, tensor<32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_fixpipe_static_relu(
// CHECK: scf.if
// CHECK: ascendc.global_tensor.subindex
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = {{.*}} : i32, "mSize" = {{.*}} : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c32_i32 : i32, "reluEn" = %c1_i32 : i32)
// CHECK: ascendc.fixpipe {{.*}} {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
func.func @lower_store_fixpipe_static_relu(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3] {relu} : tensor<16x16xf32, #asctile.local<L0C>>, tensor<32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_fixpipe_static_quantize(
// CHECK: scf.if
// CHECK: ascendc.global_tensor.subindex
// CHECK: %[[QUANT:.*]] = ascendc.construct !ascendc.quant_mode_t(%c1_i32)
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = {{.*}} : i32, "mSize" = {{.*}} : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c32_i32 : i32, "reluEn" = %c1_i32 : i32, "quantPre" = %[[QUANT]] : !ascendc.quant_mode_t)
// CHECK: ascendc.fixpipe {{.*}} {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
func.func @lower_store_fixpipe_static_quantize(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf16, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3] {quantize, relu} : tensor<16x16xf32, #asctile.local<L0C>>, tensor<32x32xf16, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_fixpipe_dynamic_relu_quantize(
// CHECK: scf.if
// CHECK: ascendc.global_tensor.subindex
// CHECK: %[[QUANT:.*]] = ascendc.construct !ascendc.quant_mode_t(%c1_i32)
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = {{.*}} : i32, "mSize" = {{.*}} : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %arg5 : i32, "reluEn" = %c1_i32 : i32, "quantPre" = %[[QUANT]] : !ascendc.quant_mode_t)
// CHECK: ascendc.fixpipe {{.*}} {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
func.func @lower_store_fixpipe_dynamic_relu_quantize(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf16, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3] {quantize, relu} : tensor<16x16xf32, #asctile.local<L0C>>, tensor<?x?xf16, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_fixpipe_real_shape(
// CHECK: %[[NONNEG_N:.*]] = arith.cmpi sge, %arg3, %c0_i32
// CHECK: %[[SAFE_N:.*]] = arith.select %[[NONNEG_N]], %arg3, %arg5
// CHECK: %[[LEFT_N:.*]] = arith.subi %arg5, %[[SAFE_N]]
// CHECK: %[[TILE_N:.*]] = arith.minsi %[[LEFT_N]], %c16_i32
// CHECK: %[[REAL_N:.*]] = arith.minsi %[[TILE_N]], %arg7
// CHECK: %[[N:.*]] = arith.maxsi %[[REAL_N]], %c0_i32
// CHECK: %[[NONNEG_M:.*]] = arith.cmpi sge, %arg2, %c0_i32
// CHECK: %[[SAFE_M:.*]] = arith.select %[[NONNEG_M]], %arg2, %arg4
// CHECK: %[[LEFT_M:.*]] = arith.subi %arg4, %[[SAFE_M]]
// CHECK: %[[TILE_M:.*]] = arith.minsi %[[LEFT_M]], %c16_i32
// CHECK: %[[REAL_M:.*]] = arith.minsi %[[TILE_M]], %arg6
// CHECK: %[[M:.*]] = arith.maxsi %[[REAL_M]], %c0_i32
// CHECK: %[[HAS_M:.*]] = arith.cmpi sgt, %[[M]], %c0_i32
// CHECK: %[[HAS_N:.*]] = arith.cmpi sgt, %[[N]], %c0_i32
// CHECK: %[[ACTIVE:.*]] = arith.andi %[[HAS_M]], %[[HAS_N]]
// CHECK-NOT: ascendc.global_tensor.subindex
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[ROW:.*]] = arith.muli %arg2, %arg5
// CHECK: %[[OFFSET:.*]] = arith.addi %arg3, %[[ROW]]
// CHECK: %[[GM:.*]] = ascendc.global_tensor.subindex {{.*}}[%[[OFFSET]]]
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = %[[N]] : i32, "mSize" = %[[M]] : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %arg5 : i32)
// CHECK: ascendc.fixpipe %[[GM]], {{.*}} {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
func.func @lower_store_fixpipe_real_shape(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3], (%arg6, %arg7) : tensor<16x16xf32, #asctile.local<L0C>>, tensor<?x?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_real_shape(%arg0: memref<*xf32, 22>, %arg1: tensor<2x8xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<2x8xf32, #asctile.local<UB>> to !ascendc.local_tensor<2x8xf32>
// CHECK-NEXT:  %1 = asctile.tensor %arg0(%arg2, %arg3) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %3 = arith.cmpi slt, %arg3, %c0_i32 : i32
// CHECK-NEXT:  %4 = arith.select %3, %c0_i32, %arg3 : i32
// CHECK-NEXT:  %5 = arith.minsi %arg5, %4 : i32
// CHECK-NEXT:  %6 = arith.muli %5, %c4_i32 : i32
// CHECK-NEXT:  %7 = arith.subi %c8_i32, %5 : i32
// CHECK-NEXT:  %8 = arith.subi %arg3, %5 : i32
// CHECK-NEXT:  %9 = arith.minsi %arg2, %c2_i32 : i32
// CHECK-NEXT:  %10 = arith.minsi %9, %arg4 : i32
// CHECK-NEXT:  %11 = arith.maxsi %10, %c0_i32 : i32
// CHECK-NEXT:  %12 = arith.muli %7, %c4_i32 : i32
// CHECK-NEXT:  %13 = arith.divsi %12, %c32_i32 : i32
// CHECK-NEXT:  %14 = arith.muli %8, %c4_i32 : i32
// CHECK-NEXT:  %15 = ascendc.construct !ascendc.data_copy_ext_params(%11, %6, %13, %14, %c0_i32) [ui16, ui32, ui32, ui32, ui32] : i32, i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_pad_l2_ext %2, %0, %15 {direction = #ascendc.copy_direction<veccalc, gm>} : !ascendc.global_tensor<?x?xf32>, !ascendc.local_tensor<2x8xf32>, !ascendc.data_copy_ext_params
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_store_real_shape(%arg0: memref<*xf32, 22>, %arg1: tensor<2x8xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.tensor %arg0(%arg2, %arg3) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  asctile.store %arg1, %0 [%c0_i32, %c0_i32], (%arg4, %arg5) : tensor<2x8xf32, #asctile.local<UB>>, tensor<?x?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp16(%arg0: memref<*xf16, 22>) -> tensor<16x64xf16, #asctile.local<L1>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<16x128xf16, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<16x128xf16, #asctile.global> to !ascendc.global_tensor<16x128xf16>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto a1() : <16x64xf16>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<16x64xf16> to tensor<16x64xf16, #asctile.local<L1>>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %c16_i32, %c64_i32, %c0_i32, %c128_i32, %c16_i32, %c1_i32, %c0_i32) [ui16, ui16, ui32, ui64, ui32, ui16, ui16, ui64] : i32, i32, i32, i32, i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_l2 %2, %1, %4 {direction = #ascendc.copy_direction<gm, a1>} : !ascendc.local_tensor<16x64xf16>, !ascendc.global_tensor<16x128xf16>, !ascendc.nd2nz_params
// CHECK-NEXT:  return %3 : tensor<16x64xf16, #asctile.local<L1>>
// CHECK-NEXT:}
func.func @lower_load_gm_l1_fp16(%arg0: memref<*xf16, 22>) -> tensor<16x64xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %0 = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<16x128xf16, #asctile.global>
  %1 = asctile.load %0[%c0_i32, %c0_i32], %cst : tensor<16x128xf16, #asctile.global>, tensor<16x64xf16, #asctile.local<L1>>
  return %1 : tensor<16x64xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp32(%arg0: memref<*xf32, 22>) -> tensor<16x64xf32, #asctile.local<L1>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<16x128xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<16x128xf32, #asctile.global> to !ascendc.global_tensor<16x128xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto a1() : <16x64xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<16x64xf32> to tensor<16x64xf32, #asctile.local<L1>>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %c16_i32, %c64_i32, %c0_i32, %c128_i32, %c16_i32, %c1_i32, %c0_i32) [ui16, ui16, ui32, ui64, ui32, ui16, ui16, ui64] : i32, i32, i32, i32, i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_l2 %2, %1, %4 {direction = #ascendc.copy_direction<gm, a1>} : !ascendc.local_tensor<16x64xf32>, !ascendc.global_tensor<16x128xf32>, !ascendc.nd2nz_params
// CHECK-NEXT:  return %3 : tensor<16x64xf32, #asctile.local<L1>>
// CHECK-NEXT:}
func.func @lower_load_gm_l1_fp32(%arg0: memref<*xf32, 22>) -> tensor<16x64xf32, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<16x128xf32, #asctile.global>
  %1 = asctile.load %0[%c0_i32, %c0_i32], %cst : tensor<16x128xf32, #asctile.global>, tensor<16x64xf32, #asctile.local<L1>>
  return %1 : tensor<16x64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp16_dynamic(
// CHECK: %[[NONNEG_M:.*]] = arith.cmpi sge, %arg3, %c0_i32
// CHECK: %[[SAFE_M:.*]] = arith.select %[[NONNEG_M]], %arg3, %arg1
// CHECK: %[[LEFT_M:.*]] = arith.subi %arg1, %[[SAFE_M]]
// CHECK: %[[TILE_M:.*]] = arith.minsi %[[LEFT_M]], %c16_i32
// CHECK: %[[M:.*]] = arith.maxsi %[[TILE_M]], %c0_i32
// CHECK: %[[NONNEG_N:.*]] = arith.cmpi sge, %arg4, %c0_i32
// CHECK: %[[SAFE_N:.*]] = arith.select %[[NONNEG_N]], %arg4, %arg2
// CHECK: %[[LEFT_N:.*]] = arith.subi %arg2, %[[SAFE_N]]
// CHECK: %[[TILE_N:.*]] = arith.minsi %[[LEFT_N]], %c64_i32
// CHECK: %[[N:.*]] = arith.maxsi %[[TILE_N]], %c0_i32
// CHECK: %[[L1:.*]] = ascendc.local_tensor_auto a1() : <16x64xf16>
// CHECK: %[[HAS_M:.*]] = arith.cmpi sgt, %[[M]], %c0_i32
// CHECK: %[[HAS_N:.*]] = arith.cmpi sgt, %[[N]], %c0_i32
// CHECK: %[[ACTIVE:.*]] = arith.andi %[[HAS_M]], %[[HAS_N]]
// CHECK-NOT: ascendc.global_tensor.subindex
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[ROW:.*]] = arith.muli %arg3, %arg2
// CHECK: %[[OFFSET:.*]] = arith.addi %arg4, %[[ROW]]
// CHECK: %[[GM:.*]] = ascendc.global_tensor.subindex {{.*}}[%[[OFFSET]]]
// CHECK: %[[WIDE:.*]] = arith.cmpi sgt, %arg2, %c65535_i32
// CHECK: scf.if %[[WIDE]] {
// CHECK: scf.for %[[I:.*]] = %c0_i32 to %[[M]] step %c1_i32
// CHECK: %[[SRC_OFFSET:.*]] = arith.muli %[[I]], %arg2
// CHECK: %[[SRC_ROW:.*]] = ascendc.global_tensor.subindex %[[GM]][%[[SRC_OFFSET]]]
// CHECK: %[[DST_OFFSET:.*]] = arith.muli %[[I]], %c16_i32
// CHECK: %[[DST_ROW:.*]] = ascendc.local_tensor.subindex %[[L1]][%[[DST_OFFSET]]]
// CHECK: %[[SINGLE:.*]] = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %c1_i32, %[[N]], %c0_i32, %[[N]], %c16_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[DST_ROW]], %[[SRC_ROW]], %[[SINGLE]]
// CHECK: } else {
// CHECK: %[[BULK:.*]] = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c16_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[L1]], %[[GM]], %[[BULK]] {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: arith.ceildivsi {{.*}}, %c16_i32
// CHECK: ascendc.fill
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_fp16_dynamic(%arg0: memref<*xf16, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x64xf16, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f16
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf16, 22>, tensor<?x?xf16, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst : tensor<?x?xf16, #asctile.global>, tensor<16x64xf16, #asctile.local<L1>>
  return %1 : tensor<16x64xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp32_dynamic(
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: %[[L1:.*]] = ascendc.local_tensor_auto a1() : <56x64xf32>
// CHECK: scf.if
// CHECK: %[[GM:.*]] = ascendc.global_tensor.subindex
// CHECK: %[[WIDE:.*]] = arith.cmpi sgt, %arg2, %c65535_i32
// CHECK: scf.if %[[WIDE]] {
// CHECK: scf.for %[[I:.*]] = %c0_i32 to %[[M]] step %c1_i32
// CHECK: %[[SRC_OFFSET:.*]] = arith.muli %[[I]], %arg2
// CHECK: %[[SRC_ROW:.*]] = ascendc.global_tensor.subindex %[[GM]][%[[SRC_OFFSET]]]
// CHECK: %[[DST_OFFSET:.*]] = arith.muli %[[I]], %c8_i32
// CHECK: %[[DST_ROW:.*]] = ascendc.local_tensor.subindex %[[L1]][%[[DST_OFFSET]]]
// CHECK: %[[SINGLE:.*]] = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %c1_i32, %[[N]], %c0_i32, %[[N]], %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[DST_ROW]], %[[SRC_ROW]], %[[SINGLE]]
// CHECK: } else {
// CHECK: %[[BULK:.*]] = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[L1]], %[[GM]], %[[BULK]] {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: arith.ceildivsi {{.*}}, %c8_i32
// CHECK: ascendc.fill
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_fp32_dynamic(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<56x64xf32, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst : tensor<?x?xf32, #asctile.global>, tensor<56x64xf32, #asctile.local<L1>>
  return %1 : tensor<56x64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp16_transpose(
// CHECK: arith.minsi {{.*}}, %c16_i32
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: arith.minsi {{.*}}, %c64_i32
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c16_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: arith.select {{.*}}, %[[N]], %c0_i32
// CHECK: arith.subi %c16_i32, %[[M]]
// CHECK: ascendc.fill
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_fp16_transpose(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<16x64xf32, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst {asctile.transpose_b_l0} : tensor<?x?xf32, #asctile.global>, tensor<16x64xf32, #asctile.local<L1>>
  return %1 : tensor<16x64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_fp32_transpose(
// CHECK: arith.minsi {{.*}}, %c50_i32
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: arith.minsi {{.*}}, %c64_i32
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: arith.select {{.*}}, %[[N]], %c0_i32
// CHECK: arith.subi %c64_i32, %[[M]]
// CHECK: ascendc.fill
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_fp32_transpose(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<50x64xf32, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst {asctile.transpose_b_l0} : tensor<?x?xf32, #asctile.global>, tensor<50x64xf32, #asctile.local<L1>>
  return %1 : tensor<50x64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_multiple_rows(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<32x16xf16, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf16, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <32x16xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<32x16xf16> to tensor<32x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c512_i32] : !ascendc.local_tensor<32x32xf16>, i32, !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c2_i32 : i32, "kStep" = %c1_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c2_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<32x16xf16>, !ascendc.local_tensor<32x32xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<32x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_multiple_rows(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<32x16xf16, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c16_i32] : tensor<32x32xf16, #asctile.local<L1>>, tensor<32x16xf16, #asctile.local<L0A>>
  return %0: tensor<32x16xf16, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_multiple_cols(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<16x32xf16, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf16, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <16x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c256_i32] : !ascendc.local_tensor<32x32xf16>, i32, !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c2_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c1_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<16x32xf16>, !ascendc.local_tensor<32x32xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x32xf16, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_multiple_cols(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<16x32xf16, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c16_i32, %c0_i32] : tensor<32x32xf16, #asctile.local<L1>>, tensor<16x32xf16, #asctile.local<L0A>>
  return %0: tensor<16x32xf16, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_multiple_rows_f32(%arg0: tensor<50x64xf32, #asctile.local<L1>>) -> tensor<50x32xf32, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<50x64xf32, #asctile.local<L1>> to !ascendc.local_tensor<50x64xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <50x32xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<50x32xf32> to tensor<50x32xf32, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c1024_i32] : !ascendc.local_tensor<50x64xf32>, i32, !ascendc.local_tensor<50x64xf32>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c4_i32 : i32, "kStep" = %c4_i32 : i32, "srcStride" = %c4_i32 : i32, "dstStride" = %c4_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<50x32xf32>, !ascendc.local_tensor<50x64xf32>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<50x32xf32, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_multiple_rows_f32(%arg0: tensor<50x64xf32, #asctile.local<L1>>) -> tensor<50x32xf32, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c16_i32] : tensor<50x64xf32, #asctile.local<L1>>, tensor<50x32xf32, #asctile.local<L0A>>
  return %0: tensor<50x32xf32, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_multiple_cols_f32(%arg0: tensor<32x32xf32, #asctile.local<L1>>) -> tensor<16x32xf32, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf32, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <16x32xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c128_i32] : !ascendc.local_tensor<32x32xf32>, i32, !ascendc.local_tensor<32x32xf32>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c4_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c1_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<32x32xf32>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x32xf32, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_multiple_cols_f32(%arg0: tensor<32x32xf32, #asctile.local<L1>>) -> tensor<16x32xf32, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c16_i32, %c0_i32] : tensor<32x32xf32, #asctile.local<L1>>, tensor<16x32xf32, #asctile.local<L0A>>
  return %0: tensor<16x32xf32, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0b_multiple_rows(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<32x16xf16, #asctile.local<L0B>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf16, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto b2() : <32x16xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<32x16xf16> to tensor<32x16xf16, #asctile.local<L0B>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c512_i32] : !ascendc.local_tensor<32x32xf16>, i32, !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c2_i32 : i32, "kStep" = %c1_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c1_i32 : i32, "ifTranspose" = %true : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, b2>} : !ascendc.local_tensor<32x16xf16>, !ascendc.local_tensor<32x32xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<32x16xf16, #asctile.local<L0B>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0b_multiple_rows(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<32x16xf16, #asctile.local<L0B>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c16_i32] : tensor<32x32xf16, #asctile.local<L1>>, tensor<32x16xf16, #asctile.local<L0B>>
  return %0: tensor<32x16xf16, #asctile.local<L0B>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0b_multiple_cols(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<16x32xf16, #asctile.local<L0B>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf16, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto b2() : <16x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L0B>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c256_i32] : !ascendc.local_tensor<32x32xf16>, i32, !ascendc.local_tensor<32x32xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c2_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c2_i32 : i32, "ifTranspose" = %true : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, b2>} : !ascendc.local_tensor<16x32xf16>, !ascendc.local_tensor<32x32xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x32xf16, #asctile.local<L0B>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0b_multiple_cols(%arg0: tensor<32x32xf16, #asctile.local<L1>>) -> tensor<16x32xf16, #asctile.local<L0B>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c16_i32, %c0_i32] : tensor<32x32xf16, #asctile.local<L1>>, tensor<16x32xf16, #asctile.local<L0B>>
  return %0: tensor<16x32xf16, #asctile.local<L0B>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0b_b_trans_f32(%arg0: tensor<32x32xf32, #asctile.local<L1>>) -> tensor<16x32xf32, #asctile.local<L0B>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<32x32xf32, #asctile.local<L1>> to !ascendc.local_tensor<32x32xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto b2() : <16x32xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L0B>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c512_i32] : !ascendc.local_tensor<32x32xf32>, i32, !ascendc.local_tensor<32x32xf32>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c2_i32 : i32, "kStep" = %c2_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c2_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, b2>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<32x32xf32>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x32xf32, #asctile.local<L0B>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0b_b_trans_f32(%arg0: tensor<32x32xf32, #asctile.local<L1>>) -> tensor<16x32xf32, #asctile.local<L0B>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c16_i32] {asctile.transpose_b_l0} : tensor<32x32xf32, #asctile.local<L1>>, tensor<16x32xf32, #asctile.local<L0B>>
  return %0: tensor<16x32xf32, #asctile.local<L0B>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0b_diff_src_dst_f32(%arg0: tensor<96x128xf32, #asctile.local<L1>>) -> tensor<16x64xf32, #asctile.local<L0B>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<96x128xf32, #asctile.local<L1>> to !ascendc.local_tensor<96x128xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto b2() : <16x64xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x64xf32> to tensor<16x64xf32, #asctile.local<L0B>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c6272_i32] : !ascendc.local_tensor<96x128xf32>, i32, !ascendc.local_tensor<96x128xf32>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c8_i32 : i32, "srcStride" = %c6_i32 : i32, "dstStride" = %c4_i32 : i32, "ifTranspose" = %true : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, b2>} : !ascendc.local_tensor<16x64xf32>, !ascendc.local_tensor<96x128xf32>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x64xf32, #asctile.local<L0B>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0b_diff_src_dst_f32(%arg0: tensor<96x128xf32, #asctile.local<L1>>) -> tensor<16x64xf32, #asctile.local<L0B>> {
  %c16_i32 = arith.constant 16 : i32
  %c64_i32 = arith.constant 64 : i32
  %0 = asctile.copy %arg0[%c16_i32, %c64_i32] : tensor<96x128xf32, #asctile.local<L1>>, tensor<16x64xf32, #asctile.local<L0B>>
  return %0: tensor<16x64xf32, #asctile.local<L0B>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_diff_src_dst(%arg0: tensor<160x96xf16, #asctile.local<L1>>) -> tensor<16x16xf16, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<160x96xf16, #asctile.local<L1>> to !ascendc.local_tensor<160x96xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <16x16xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf16> to tensor<16x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c2560_i32] : !ascendc.local_tensor<160x96xf16>, i32, !ascendc.local_tensor<160x96xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c1_i32 : i32, "srcStride" = %c10_i32 : i32, "dstStride" = %c1_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<16x16xf16>, !ascendc.local_tensor<160x96xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_diff_src_dst(%arg0: tensor<160x96xf16, #asctile.local<L1>>) -> tensor<16x16xf16, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c16_i32] : tensor<160x96xf16, #asctile.local<L1>>, tensor<16x16xf16, #asctile.local<L0A>>
  return %0: tensor<16x16xf16, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_copy_l1_l0a_trans_diff_src_dst(%arg0: tensor<96x160xf16, #asctile.local<L1>>) -> tensor<16x16xf16, #asctile.local<L0A>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<96x160xf16, #asctile.local<L1>> to !ascendc.local_tensor<96x160xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a2() : <16x16xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x16xf16> to tensor<16x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c3328_i32] : !ascendc.local_tensor<96x160xf16>, i32, !ascendc.local_tensor<96x160xf16>
// CHECK-NEXT:  %4 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c1_i32 : i32, "kStep" = %c1_i32 : i32, "srcStride" = %c6_i32 : i32, "dstStride" = %c1_i32 : i32, "ifTranspose" = %true : i1)
// CHECK-NEXT:  ascendc.load_data_l0_v2 %1, %3, %4 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<16x16xf16>, !ascendc.local_tensor<96x160xf16>, !ascendc.load_data_2d_params_v2
// CHECK-NEXT:  return %2 : tensor<16x16xf16, #asctile.local<L0A>>
// CHECK-NEXT:}
func.func @lower_copy_l1_l0a_trans_diff_src_dst(%arg0: tensor<96x160xf16, #asctile.local<L1>>) -> tensor<16x16xf16, #asctile.local<L0A>> {
  %c16_i32 = arith.constant 16 : i32
  %c32_i32 = arith.constant 32 : i32
  %0 = asctile.copy %arg0[%c16_i32, %c32_i32] {asctile.transpose_a_l0} : tensor<96x160xf16, #asctile.local<L1>>, tensor<16x16xf16, #asctile.local<L0A>>
  return %0: tensor<16x16xf16, #asctile.local<L0A>>
}

// CHECK-LABEL: func.func @lower_load_bias_gm_l1_fp32(%arg0: memref<*xf32, 22>) -> tensor<64xf32, #asctile.local<L1>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<64xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<64xf32, #asctile.global> to !ascendc.global_tensor<64xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto a1() : <64xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<64xf32> to tensor<64xf32, #asctile.local<L1>>
// CHECK-NEXT:  ascendc.data_copy_l2 %2, %1, %c64_i32 {direction = #ascendc.copy_direction<gm, a1>} : !ascendc.local_tensor<64xf32>, !ascendc.global_tensor<64xf32>, i32
// CHECK-NEXT:  return %3 : tensor<64xf32, #asctile.local<L1>>
// CHECK-NEXT:}
func.func @lower_load_bias_gm_l1_fp32(%arg0: memref<*xf32, 22>) -> tensor<64xf32, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<64xf32, #asctile.global>
  %1 = asctile.load %0[%c0_i32], %cst {asctile.is_bias} : tensor<64xf32, #asctile.global>, tensor<64xf32, #asctile.local<L1>>
  return %1 : tensor<64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_bias_l1_bt_fp32(%arg0: tensor<64xf32, #asctile.local<L1>>) -> tensor<64xf32, #asctile.local<BT>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<64xf32, #asctile.local<L1>> to !ascendc.local_tensor<64xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto c2() : <64xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<64xf32> to tensor<64xf32, #asctile.local<BT>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c1_i32, %c8_i32, %c0_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_l0 %1, %0, %3 {direction = #ascendc.copy_direction<gm, c2>} : !ascendc.local_tensor<64xf32>, !ascendc.local_tensor<64xf32>, !ascendc.data_copy_params
// CHECK-NEXT:  return %2 : tensor<64xf32, #asctile.local<BT>>
// CHECK-NEXT:}
func.func @lower_copy_bias_l1_bt_fp32(%arg0: tensor<64xf32, #asctile.local<L1>>) -> tensor<64xf32, #asctile.local<BT>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32] : tensor<64xf32, #asctile.local<L1>>, tensor<64xf32, #asctile.local<BT>>
  return %0 : tensor<64xf32, #asctile.local<BT>>
}

// CHECK-LABEL: func.func @lower_load_bias_gm_l1_fp16(%arg0: memref<*xf16, 22>) -> tensor<64xf16, #asctile.local<L1>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<64xf16, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<64xf16, #asctile.global> to !ascendc.global_tensor<64xf16>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto a1() : <64xf16>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<64xf16> to tensor<64xf16, #asctile.local<L1>>
// CHECK-NEXT:  ascendc.data_copy_l2 %2, %1, %c64_i32 {direction = #ascendc.copy_direction<gm, a1>} : !ascendc.local_tensor<64xf16>, !ascendc.global_tensor<64xf16>, i32
// CHECK-NEXT:  return %3 : tensor<64xf16, #asctile.local<L1>>
// CHECK-NEXT:}
func.func @lower_load_bias_gm_l1_fp16(%arg0: memref<*xf16, 22>) -> tensor<64xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %0 = asctile.tensor %arg0() : memref<*xf16, 22>, tensor<64xf16, #asctile.global>
  %1 = asctile.load %0[%c0_i32], %cst {asctile.is_bias} : tensor<64xf16, #asctile.global>, tensor<64xf16, #asctile.local<L1>>
  return %1 : tensor<64xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_bias_l1_bt_fp16(%arg0: tensor<64xf16, #asctile.local<L1>>) -> tensor<64xf16, #asctile.local<BT>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<64xf16, #asctile.local<L1>> to !ascendc.local_tensor<64xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto c2() : <64xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<64xf32> to tensor<64xf16, #asctile.local<BT>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c1_i32, %c4_i32, %c0_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_l0 %1, %0, %3 {direction = #ascendc.copy_direction<gm, c2>} : !ascendc.local_tensor<64xf32>, !ascendc.local_tensor<64xf16>, !ascendc.data_copy_params
// CHECK-NEXT:  return %2 : tensor<64xf16, #asctile.local<BT>>
// CHECK-NEXT:}
func.func @lower_copy_bias_l1_bt_fp16(%arg0: tensor<64xf16, #asctile.local<L1>>) -> tensor<64xf16, #asctile.local<BT>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32] : tensor<64xf16, #asctile.local<L1>>, tensor<64xf16, #asctile.local<BT>>
  return %0 : tensor<64xf16, #asctile.local<BT>>
}

// CHECK-LABEL: func.func @lower_store_3d_tensor
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 4096 : i32
// CHECK-DAG: %[[COUNT1:.*]] = arith.constant 32 : i32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: %[[PARAMS:.*]] = ascendc.construct !ascendc.loop_mode_params(%[[COUNT1]], %[[ONE]], %[[STRIDE1]], %[[STRIDE1]]
// CHECK: ascendc.set_loop_mode_para %[[PARAMS]] {mvType = 0 : i32}
// CHECK: ascendc.data_copy_pad
// CHECK-SAME: direction = #ascendc.copy_direction<veccalc, gm>
// CHECK: ascendc.reset_loop_mode_para {mvType = 0 : i32}
func.func @lower_store_3d_tensor(%arg0: memref<*xf32, 22>, %arg1: tensor<32x32x32xf32, #asctile.local<UB>>) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32x32xf32, #asctile.global>
  %c0_i32 = arith.constant 0 : i32
  asctile.store %arg1, %0[%c0_i32, %c0_i32, %c0_i32] : tensor<32x32x32xf32, #asctile.local<UB>>, tensor<32x32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_4d_tensor
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 4096 : i32
// CHECK-DAG: %[[STRIDE2:.*]] = arith.constant 131072 : i32
// CHECK-DAG: %[[COUNT1:.*]] = arith.constant 32 : i32
// CHECK: %[[PARAMS:.*]] = ascendc.construct !ascendc.loop_mode_params(%[[COUNT1]], %[[COUNT1:.*]], %[[STRIDE1]], %[[STRIDE1]], %[[STRIDE2]], %[[STRIDE2]]
// CHECK: ascendc.set_loop_mode_para %[[PARAMS]] {mvType = 0 : i32}
// CHECK: ascendc.data_copy_pad
// CHECK-SAME: direction = #ascendc.copy_direction<veccalc, gm>
// CHECK: ascendc.reset_loop_mode_para {mvType = 0 : i32}
func.func @lower_store_4d_tensor(%arg0: memref<*xf32, 22>, %arg1: tensor<32x32x32x32xf32, #asctile.local<UB>>) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32x32x32xf32, #asctile.global>
  %c0_i32 = arith.constant 0 : i32
  asctile.store %arg1, %0[%c0_i32, %c0_i32, %c0_i32, %c0_i32] : tensor<32x32x32x32xf32, #asctile.local<UB>>, tensor<32x32x32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_4d_with_transpose
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 4096 : i32
// CHECK-DAG: %[[STRIDE1a:.*]] = arith.constant 128 : i32
// CHECK-DAG: %[[STRIDE2:.*]] = arith.constant 131072 : i32
// CHECK-DAG: %[[COUNT1:.*]] = arith.constant 32 : i32
// CHECK: %[[PARAMS:.*]] = ascendc.construct !ascendc.loop_mode_params(%[[COUNT1]], %[[COUNT1:.*]], %[[STRIDE1]], %[[STRIDE1a]], %[[STRIDE2]], %[[STRIDE2]]
// CHECK: ascendc.set_loop_mode_para %[[PARAMS]] {mvType = 0 : i32}
// CHECK: ascendc.data_copy_pad
// CHECK: ascendc.reset_loop_mode_para {mvType = 0 : i32}
func.func @lower_store_4d_with_transpose(%arg0: memref<*xf32, 22>, %arg1: tensor<32x32x32x32xf32, #asctile.local<UB>>) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32x32x32xf32, #asctile.global>
  %c0_i32 = arith.constant 0 : i32
  asctile.store %arg1, %0[%c0_i32, %c0_i32, %c0_i32, %c0_i32] {asctile.transpose_dims = array<i32: 0, 2, 1, 3>}: tensor<32x32x32x32xf32, #asctile.local<UB>>, tensor<32x32x32x32xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_store_3d_with_transpose
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 4096 : i32
// CHECK-DAG: %[[STRIDE2:.*]] = arith.constant 128 : i32
// CHECK-DAG: %[[COUNT1:.*]] = arith.constant 32 : i32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: %[[PARAMS:.*]] = ascendc.construct !ascendc.loop_mode_params(%[[COUNT1]], %[[ONE:.*]], %[[STRIDE1]], %[[STRIDE2]], %[[ANY1:.*]], %[[ANY2:.*]]
// CHECK: ascendc.set_loop_mode_para %[[PARAMS]] {mvType = 0 : i32}
// CHECK: ascendc.data_copy_pad
// CHECK: ascendc.reset_loop_mode_para {mvType = 0 : i32}
func.func @lower_store_3d_with_transpose(%arg0: memref<*xf32, 22>, %arg1: tensor<32x32x32xf32, #asctile.local<UB>>) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32x32xf32, #asctile.global>
  %c0_i32 = arith.constant 0 : i32
  asctile.store %arg1, %0[%c0_i32, %c0_i32, %c0_i32] {asctile.transpose_dims = array<i32: 1, 0, 2>}: tensor<32x32x32xf32, #asctile.local<UB>>, tensor<32x32x32xf32, #asctile.global>
  return
}


// CHECK-LABEL: func.func @lower_copy_fixpipe_relu_quantize(%arg0: tensor<16x32xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<16x32xbf16, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf32, #asctile.local<L0C>> to !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xbf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xbf16> to tensor<16x32xbf16, #asctile.local<L1>>
// CHECK-NEXT:  %3 = arith.muli %arg1, %c32_i32 : i32
// CHECK-NEXT:  %4 = arith.addi %arg2, %3 : i32
// CHECK-NEXT:  %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  %6 = ascendc.construct !ascendc.quant_mode_t(%c16_i32) [!ascendc.quant_mode_t] constexpr static : i32
// CHECK-NEXT:  %7 = emitasc.init_struct !ascendc.fixpipe_params_c310<0 : i32>("nSize" = %c32_i32 : i32, "mSize" = %c16_i32 : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c256_i32 : i32, "reluEn" = %c1_i32 : i32, "quantPre" = %6 : !ascendc.quant_mode_t)
// CHECK-NEXT:  %8 = ascendc.construct !ascendc.co2_layout(%c0_i32) constexpr static : i32
// CHECK-NEXT:  %9 = ascendc.construct !ascendc.fixpipe_config(%8, %false) constexpr static : !ascendc.co2_layout, i1
// CHECK-NEXT:  ascendc.fixpipe %1, %5, %7, %9 {direction = #ascendc.copy_direction<co1, a1>} : !ascendc.local_tensor<16x32xbf16>, !ascendc.local_tensor<16x32xf32>, !ascendc.fixpipe_params_c310<0 : i32>, !ascendc.fixpipe_config
// CHECK-NEXT:  return %2 : tensor<16x32xbf16, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_fixpipe_relu_quantize(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xbf16> to tensor<16x32xbf16, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<16x32xbf16, #asctile.local<L1>>
func.func @lower_copy_fixpipe_relu_quantize(%arg0: tensor<16x32xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<16x32xbf16, #asctile.local<L1>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {quantize, relu} : tensor<16x32xf32, #asctile.local<L0C>>, tensor<16x32xbf16, #asctile.local<L1>>
  return %0 : tensor<16x32xbf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_fixpipe_split_by_m
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_c310<1 : i32>("nSize" = %c64_i32 : i32, "mSize" = %c32_i32 : i32, "srcStride" = %c32_i32 : i32, "dstStride" = %c64_i32 : i32, "dualDstCtl" = %c1_i8 : i8)
func.func @lower_copy_fixpipe_split_by_m(%arg0: tensor<32x64xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<16x64xf32, #asctile.local<UB>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {distrib = #asctile.distrib_mode<split_by_m>} : tensor<32x64xf32, #asctile.local<L0C>>, tensor<16x64xf32, #asctile.local<UB>>
  return %0 : tensor<16x64xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_fixpipe_split_by_n
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_c310<1 : i32>("nSize" = %c64_i32 : i32, "mSize" = %c32_i32 : i32, "srcStride" = %c32_i32 : i32, "dstStride" = %c32_i32 : i32, "dualDstCtl" = %c2_i8 : i8)
func.func @lower_copy_fixpipe_split_by_n(%arg0: tensor<32x64xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<32x32xf32, #asctile.local<UB>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {distrib = #asctile.distrib_mode<split_by_n>} : tensor<32x64xf32, #asctile.local<L0C>>, tensor<32x32xf32, #asctile.local<UB>>
  return %0 : tensor<32x32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_fixpipe_full_vec0
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_c310<1 : i32>("nSize" = %c64_i32 : i32, "mSize" = %c32_i32 : i32, "srcStride" = %c32_i32 : i32, "dstStride" = %c64_i32 : i32, "dualDstCtl" = %c0_i8 : i8, "subBlockId" = %false : i1)
func.func @lower_copy_fixpipe_full_vec0(%arg0: tensor<32x64xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<32x64xf32, #asctile.local<UB>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {distrib = #asctile.distrib_mode<full_vec0>} : tensor<32x64xf32, #asctile.local<L0C>>, tensor<32x64xf32, #asctile.local<UB>>
  return %0 : tensor<32x64xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_fixpipe_full_vec1
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_c310<1 : i32>("nSize" = %c64_i32 : i32, "mSize" = %c32_i32 : i32, "srcStride" = %c32_i32 : i32, "dstStride" = %c64_i32 : i32, "dualDstCtl" = %c0_i8 : i8, "subBlockId" = %true : i1)
func.func @lower_copy_fixpipe_full_vec1(%arg0: tensor<32x64xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<32x64xf32, #asctile.local<UB>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {distrib = #asctile.distrib_mode<full_vec1>} : tensor<32x64xf32, #asctile.local<L0C>>, tensor<32x64xf32, #asctile.local<UB>>
  return %0 : tensor<32x64xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @load_ub_transpose_3d(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: f32, %arg4: i32) -> tensor<32x16x128xf32, #asctile.local<UB>> {
// CHECK:       %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<128x16x32xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<128x16x32xf32, #asctile.global> to !ascendc.global_tensor<128x16x32xf32>
// CHECK-NEXT:  %2 = arith.muli %arg2, %c32_i32 : i32
// CHECK-NEXT:  %3 = arith.addi %arg4, %2 : i32
// CHECK-NEXT:  %4 = arith.muli %arg1, %c512_i32 : i32
// CHECK-NEXT:  %5 = arith.addi %3, %4 : i32
// CHECK-NEXT:  %6 = ascendc.global_tensor.subindex %1[%5] : !ascendc.global_tensor<128x16x32xf32>, i32, !ascendc.global_tensor<128x16x32xf32>
// CHECK-NEXT:  %7 = ascendc.local_tensor_auto veccalc() : <32x16x128xf32>
// CHECK-NEXT:  %8 = builtin.unrealized_conversion_cast %7 : !ascendc.local_tensor<32x16x128xf32> to tensor<32x16x128xf32, #asctile.local<UB>>
// CHECK-NEXT:  %[[C0_GE:.*]] = arith.cmpi sge, %arg1, %c0_i32 : i32
// CHECK-NEXT:  %[[C0_OFF:.*]] = arith.select %[[C0_GE]], %arg1, %c128_i32 : i32
// CHECK-NEXT:  %[[C0_REM:.*]] = arith.subi %c128_i32, %[[C0_OFF]] : i32
// CHECK-NEXT:  %[[C0_TILE:.*]] = arith.minsi %[[C0_REM]], %c128_i32 : i32
// CHECK-NEXT:  %[[C0_REAL:.*]] = arith.minsi %[[C0_TILE]], %arg4 : i32
// CHECK-NEXT:  %[[C0:.*]] = arith.maxsi %[[C0_REAL]], %c0_i32 : i32
// CHECK-NEXT:  %[[C1_GE:.*]] = arith.cmpi sge, %arg2, %c0_i32 : i32
// CHECK-NEXT:  %[[C1_OFF:.*]] = arith.select %[[C1_GE]], %arg2, %c16_i32 : i32
// CHECK-NEXT:  %[[C1_REM:.*]] = arith.subi %c16_i32, %[[C1_OFF]] : i32
// CHECK-NEXT:  %[[C1_TILE:.*]] = arith.minsi %[[C1_REM]], %c16_i32 : i32
// CHECK-NEXT:  %[[C1_REAL:.*]] = arith.minsi %[[C1_TILE]], %arg4 : i32
// CHECK-NEXT:  %[[C1:.*]] = arith.maxsi %[[C1_REAL]], %c0_i32 : i32
// CHECK-NEXT:  %[[C2_GE:.*]] = arith.cmpi sge, %arg4, %c0_i32 : i32
// CHECK-NEXT:  %[[C2_OFF:.*]] = arith.select %[[C2_GE]], %arg4, %c32_i32 : i32
// CHECK-NEXT:  %[[C2_REM:.*]] = arith.subi %c32_i32, %[[C2_OFF]] : i32
// CHECK-NEXT:  %[[C2_TILE:.*]] = arith.minsi %[[C2_REM]], %c32_i32 : i32
// CHECK-NEXT:  %[[C2_REAL:.*]] = arith.minsi %[[C2_TILE]], %arg4 : i32
// CHECK-NEXT:  %[[C2:.*]] = arith.maxsi %[[C2_REAL]], %c0_i32 : i32
// CHECK-NEXT:  %[[PAD0:.*]] = arith.subi %c128_i32, %[[C0]] : i32
// CHECK-NEXT:  %[[NEED0:.*]] = arith.cmpi sgt, %[[PAD0]], %c0_i32 : i32
// CHECK-NEXT:  %[[PAD1:.*]] = arith.subi %c16_i32, %[[C1]] : i32
// CHECK-NEXT:  %[[NEED1:.*]] = arith.cmpi sgt, %[[PAD1]], %c0_i32 : i32
// CHECK-NEXT:  %[[FULL:.*]] = arith.ori %[[NEED0]], %[[NEED1]] : i1
// CHECK-NEXT:  %[[PAD2:.*]] = arith.subi %c32_i32, %[[C2]] : i32
// CHECK-NEXT:  %[[LAST:.*]] = arith.cmpi sgt, %[[PAD2]], %c0_i32 : i32
// CHECK-NEXT:    scf.if %[[FULL]] {
// CHECK-NEXT:  ascendc.duplicate_l2 %7, %arg3, %c0_i32 : !ascendc.local_tensor<32x16x128xf32>, f32, i32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if %[[LAST]] {
// CHECK-NEXT:      %[[OFF2:.*]] = arith.muli %[[C2]], %c2048_i32 : i32
// CHECK-NEXT:      %[[SUB2:.*]] = ascendc.local_tensor.subindex %7[%[[OFF2]]] : !ascendc.local_tensor<32x16x128xf32>, i32, !ascendc.local_tensor<32x16x128xf32>
// CHECK-NEXT:      %[[CNT2:.*]] = arith.muli %[[PAD2]], %c2048_i32 : i32
// CHECK-NEXT:    ascendc.duplicate_l2 %[[SUB2]], %arg3, %[[CNT2]] {asc.cal_count_set} : !ascendc.local_tensor<32x16x128xf32>, f32, i32
// CHECK-NEXT:  }
// CHECK-NEXT:  }
// CHECK-NEXT:  %[[DMA:.*]] = ascendc.nd_dma_params 3, %arg3 : f32, %[[C0]], %[[C1]], %[[C2]], %c512_i32, %c32_i32, %c1_i32, [1 : i32, 128 : i32, 2048 : i32], [0 : i32, 0 : i32, 0 : i32], [0 : i32, 0 : i32, 0 : i32], : <f32, 3>
// CHECK-NEXT:  ascendc.data_copy_nd_dma %7, %6, %[[DMA]] {dims = 3 : i32, direction = #ascendc.copy_direction<gm, veccalc>} : !ascendc.local_tensor<32x16x128xf32>, !ascendc.global_tensor<128x16x32xf32>, !ascendc.nd_dma_params<f32, 3>
// CHECK-NEXT:  return %8 : tensor<32x16x128xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @load_ub_transpose_3d(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %7 : !ascendc.local_tensor<32x16x128xf32> to tensor<32x16x128xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<32x16x128xf32, #asctile.local<UB>>
func.func @load_ub_transpose_3d(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: f32, %arg4: i32) -> tensor<32x16x128xf32, #asctile.local<UB>> {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<128x16x32xf32, #asctile.global>
  %1 = asctile.load %0[%arg1, %arg2, %arg4], %arg3, (%arg4, %arg4, %arg4) {asctile.transpose_dims = array<i32: 2, 1, 0>} : tensor<128x16x32xf32, #asctile.global>, tensor<32x16x128xf32, #asctile.local<UB>>
  return %1 : tensor<32x16x128xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_get_value(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> f32 {
// CHECK-NEXT:  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %2 = arith.muli %arg3, %arg2 : i32
// CHECK-NEXT:  %3 = arith.addi %arg4, %2 : i32
// CHECK-NEXT:  %4 = ascendc.global_tensor.get_value %1, %3 : !ascendc.global_tensor<?x?xf32>, i32, f32
// CHECK-NEXT:  return %4 : f32
// CHECK-NEXT:}
func.func @lower_get_value(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> f32 {
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %1 = asctile.get_value %0[%arg3, %arg4] : tensor<?x?xf32, #asctile.global>
  return %1 : f32
}

// CHECK-LABEL: func.func @lower_set_value_tensor(%arg0: memref<*xf32, 22>, %arg1: tensor<1xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
// CHECK-NEXT:  %c0_i64 = arith.constant 0 : i64
// CHECK-NEXT:  %0 = builtin.unrealized_conversion_cast %arg1 : tensor<1xf32, #asctile.local<UB>> to !ascendc.local_tensor<1xf32>
// CHECK-NEXT:  %1 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %3 = ascendc.local_tensor.get_value %0, %c0_i64 : !ascendc.local_tensor<1xf32>, i64, f32
// CHECK-NEXT:  %4 = arith.muli %arg2, %arg5 : i32
// CHECK-NEXT:  %5 = arith.addi %arg3, %4 : i32
// CHECK-NEXT:  %6 = emitc.cast %5 : i32 to ui64
// CHECK-NEXT:  ascendc.global_tensor.set_value %2, %6, %3 : !ascendc.global_tensor<?x?xf32>, ui64, f32
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_set_value_tensor(%arg0: memref<*xf32, 22>, %arg1: tensor<1xf32, #asctile.local<UB>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  asctile.set_value %arg1, %0[%arg2, %arg3] : tensor<1xf32, #asctile.local<UB>>, tensor<?x?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_set_value_scalar(%arg0: memref<*xf32, 22>, %arg1: f32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
// CHECK-NEXT:  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %0 : tensor<?x?xf32, #asctile.global> to !ascendc.global_tensor<?x?xf32>
// CHECK-NEXT:  %2 = arith.muli %arg2, %arg5 : i32
// CHECK-NEXT:  %3 = arith.addi %arg3, %2 : i32
// CHECK-NEXT:  %4 = emitc.cast %3 : i32 to ui64
// CHECK-NEXT:  ascendc.global_tensor.set_value %1, %4, %arg1 : !ascendc.global_tensor<?x?xf32>, ui64, f32
// CHECK-NEXT:  return
// CHECK-NEXT:}
func.func @lower_set_value_scalar(%arg0: memref<*xf32, 22>, %arg1: f32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %0 = asctile.tensor %arg0(%arg4, %arg5) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  asctile.set_value %arg1, %0[%arg2, %arg3] : f32, tensor<?x?xf32, #asctile.global>
  return
}

// CHECK-LABEL: func.func @lower_load_gm_l1_transpose_a_l1(
// CHECK: arith.minsi {{.*}}, %c16_i32
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: arith.minsi {{.*}}, %c64_i32
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.dn2nz_params(%c1_i32, %[[N]], %[[M]], %c0_i32, %arg2, %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: arith.select {{.*}}, %[[M]], %c0_i32
// CHECK: arith.subi %c64_i32, %[[N]]
// CHECK: ascendc.fill
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_transpose_a_l1(%arg0: memref<*xf16, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32) -> tensor<64x16xf16, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f16
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf16, 22>, tensor<?x?xf16, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<?x?xf16, #asctile.global>, tensor<64x16xf16, #asctile.local<L1>>
  return %1 : tensor<64x16xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_fixpipe_to_ub_relu(%arg0: tensor<16x32xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<16x32xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf32, #asctile.local<L0C>> to !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto veccalc() : <16x32xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<UB>>
// CHECK-NEXT:  %3 = arith.muli %arg1, %c32_i32 : i32
// CHECK-NEXT:  %4 = arith.addi %arg2, %3 : i32
// CHECK-NEXT:  %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  %6 = emitasc.init_struct !ascendc.fixpipe_params_c310<1 : i32>("nSize" = %c32_i32 : i32, "mSize" = %c16_i32 : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c32_i32 : i32, "reluEn" = %c1_i32 : i32)
// CHECK-NEXT:  %7 = ascendc.construct !ascendc.co2_layout(%c1_i32) constexpr static : i32
// CHECK-NEXT:  %8 = ascendc.construct !ascendc.fixpipe_config(%7, %true) constexpr static : !ascendc.co2_layout, i1
// CHECK-NEXT:  ascendc.fixpipe %1, %5, %6, %8 {direction = #ascendc.copy_direction<co1, veccalc>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<16x32xf32>, !ascendc.fixpipe_params_c310<1 : i32>, !ascendc.fixpipe_config
// CHECK-NEXT:  return %2 : tensor<16x32xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_fixpipe_to_ub_relu(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<16x32xf32, #asctile.local<UB>>
func.func @lower_copy_fixpipe_to_ub_relu(%arg0: tensor<16x32xf32, #asctile.local<L0C>>, %arg1: i32, %arg2: i32) -> tensor<16x32xf32, #asctile.local<UB>> {
  %0 = asctile.copy_fixpipe %arg0 [%arg1, %arg2] {relu} : tensor<16x32xf32, #asctile.local<L0C>>, tensor<16x32xf32, #asctile.local<UB>>
  return %0 : tensor<16x32xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_ub_l1_fp16(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf16, #asctile.local<UB>> to !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c1_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
// CHECK-NEXT:    %4 = arith.muli %arg1, %c16_i32 : i32
// CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:    %6 = arith.muli %arg1, %c256_i32 : i32
// CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %1[%6] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:  ascendc.data_copy_l2 %7, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x32xf16>, !ascendc.local_tensor<16x32xf16>, !ascendc.data_copy_params
// CHECK-NEXT:  }
// CHECK-NEXT:  return %2 : tensor<16x32xf16, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_ub_l1_fp16(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<16x32xf16, #asctile.local<L1>>
func.func @lower_copy_ub_l1_fp16(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c0_i32] : tensor<16x32xf16, #asctile.local<UB>>, tensor<16x32xf16, #asctile.local<L1>>
  return %0 : tensor<16x32xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_ub_l1_fp32(%arg0: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L1>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c3_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c4_i32 step %c1_i32  : i32 {
// CHECK-NEXT:    %4 = arith.muli %arg1, %c8_i32 : i32
// CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:    %6 = arith.muli %arg1, %c128_i32 : i32
// CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %1[%6] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
// CHECK-NEXT:  ascendc.data_copy_l2 %7, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<16x32xf32>, !ascendc.data_copy_params
// CHECK-NEXT:  }
// CHECK-NEXT:  return %2 : tensor<16x32xf32, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_ub_l1_fp32(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<16x32xf32, #asctile.local<L1>>
func.func @lower_copy_ub_l1_fp32(%arg0: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c0_i32] : tensor<16x32xf32, #asctile.local<UB>>, tensor<16x32xf32, #asctile.local<L1>>
  return %0 : tensor<16x32xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_ub_l1_with_offsets(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf16, #asctile.local<UB>> to !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c160_i32] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c1_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
// CHECK-NEXT:    %5 = arith.muli %arg1, %c16_i32 : i32
// CHECK-NEXT:    %6 = ascendc.local_tensor.subindex %3[%5] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:    %7 = arith.muli %arg1, %c256_i32 : i32
// CHECK-NEXT:    %8 = ascendc.local_tensor.subindex %1[%7] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
// CHECK-NEXT:  ascendc.data_copy_l2 %8, %6, %4 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x32xf16>, !ascendc.local_tensor<16x32xf16>, !ascendc.data_copy_params
// CHECK-NEXT:  }
// CHECK-NEXT:  return %2 : tensor<16x32xf16, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_ub_l1_with_offsets(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<16x32xf16, #asctile.local<L1>>
func.func @lower_copy_ub_l1_with_offsets(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %c5_i32 = arith.constant 5 : i32
  %0 = asctile.copy %arg0[%c5_i32, %c0_i32] : tensor<16x32xf16, #asctile.local<UB>>, tensor<16x32xf16, #asctile.local<L1>>
  return %0 : tensor<16x32xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_ub_l1_single_row_fp16(%arg0: tensor<1x32xf16, #asctile.local<UB>>) -> tensor<1x32xf16, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<1x32xf16, #asctile.local<UB>> to !ascendc.local_tensor<1x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <1x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<1x32xf16> to tensor<1x32xf16, #asctile.local<L1>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c1_i32, %c1_i32, %c1_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
// CHECK-NEXT:    %4 = arith.muli %arg1, %c16_i32 : i32
// CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<1x32xf16>, i32, !ascendc.local_tensor<1x32xf16>
// CHECK-NEXT:    %6 = arith.muli %arg1, %c16_i32 : i32
// CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %1[%6] : !ascendc.local_tensor<1x32xf16>, i32, !ascendc.local_tensor<1x32xf16>
// CHECK-NEXT:  ascendc.data_copy_l2 %7, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<1x32xf16>, !ascendc.local_tensor<1x32xf16>, !ascendc.data_copy_params
// CHECK-NEXT:  }
// CHECK-NEXT:  return %2 : tensor<1x32xf16, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_ub_l1_single_row_fp16(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<1x32xf16> to tensor<1x32xf16, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<1x32xf16, #asctile.local<L1>>
func.func @lower_copy_ub_l1_single_row_fp16(%arg0: tensor<1x32xf16, #asctile.local<UB>>) -> tensor<1x32xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c0_i32] : tensor<1x32xf16, #asctile.local<UB>>, tensor<1x32xf16, #asctile.local<L1>>
  return %0 : tensor<1x32xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_copy_ub_l1_unaligned_height_fp16(%arg0: tensor<4x32xf16, #asctile.local<UB>>) -> tensor<4x32xf16, #asctile.local<L1>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<4x32xf16, #asctile.local<UB>> to !ascendc.local_tensor<4x32xf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <4x32xf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<4x32xf16> to tensor<4x32xf16, #asctile.local<L1>>
// CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c4_i32, %c1_i32, %c1_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
// CHECK-NEXT:    %4 = arith.muli %arg1, %c16_i32 : i32
// CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<4x32xf16>, i32, !ascendc.local_tensor<4x32xf16>
// CHECK-NEXT:    %6 = arith.muli %arg1, %c256_i32 : i32
// CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %1[%6] : !ascendc.local_tensor<4x32xf16>, i32, !ascendc.local_tensor<4x32xf16>
// CHECK-NEXT:  ascendc.data_copy_l2 %7, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<4x32xf16>, !ascendc.local_tensor<4x32xf16>, !ascendc.data_copy_params
// CHECK-NEXT:  }
// CHECK-NEXT:  return %2 : tensor<4x32xf16, #asctile.local<L1>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_copy_ub_l1_unaligned_height_fp16(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<4x32xf16> to tensor<4x32xf16, #asctile.local<L1>>
// RESULT:      return %[[RES]] : tensor<4x32xf16, #asctile.local<L1>>
func.func @lower_copy_ub_l1_unaligned_height_fp16(%arg0: tensor<4x32xf16, #asctile.local<UB>>) -> tensor<4x32xf16, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c0_i32] : tensor<4x32xf16, #asctile.local<UB>>, tensor<4x32xf16, #asctile.local<L1>>
  return %0 : tensor<4x32xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_b_unaligned_k_f32(
// CHECK: arith.minsi {{.*}}, %c56_i32
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: %[[COPIED:.*]] = arith.select {{.*}}, %[[N]], %c0_i32
// CHECK: %[[BLOCKS:.*]] = arith.ceildivsi %[[COPIED]], %c8_i32
// CHECK: %[[TAIL:.*]] = arith.subi %c64_i32, %[[M]]
// CHECK: ascendc.construct !ascendc.init_const_value_params(%[[BLOCKS]], %[[TAIL]], %[[M]], %c0_i32)
// CHECK: ascendc.fill
// CHECK: arith.subi %c8_i32, %[[BLOCKS]]
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_b_unaligned_k_f32(%arg0: memref<*xf32, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<56x64xf32, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst : tensor<?x?xf32, #asctile.global>, tensor<56x64xf32, #asctile.local<L1>>
  return %1 : tensor<56x64xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_reindex_i32(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi32, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<8xi32, #asctile.local<UB>> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<8xf32, #asctile.local<UB>> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.muls_l2 %4, %0, %c4_i32, %c8_i64 : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i32, i64
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %4 : !ascendc.local_tensor<8xi32> to !ascendc.local_tensor<8xui32>
// CHECK-NEXT:  ascendc.gather_l2 %2, %1, %5, %c0_i32, %c8_i64 : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xui32>, i32, i64
// CHECK-NEXT:  return %3 : tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_reindex_i32(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<8xf32, #asctile.local<UB>>
func.func @lower_reindex_i32(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi32, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
  %0 = asctile.reindex %arg0, %arg1 : tensor<8xf32, #asctile.local<UB>>, tensor<8xi32, #asctile.local<UB>>, tensor<8xf32, #asctile.local<UB>>
  return %0 : tensor<8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_reindex_i16(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi16, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<8xi16, #asctile.local<UB>> to !ascendc.local_tensor<8xi16>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<8xf32, #asctile.local<UB>> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.cast_l2 %4, %0, %c8_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi16>, i64
// CHECK-NEXT:  %5 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.muls_l2 %5, %4, %c4_i32, %c8_i64 : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i32, i64
// CHECK-NEXT:  %6 = ascendc.reinterpret_cast %5 : !ascendc.local_tensor<8xi32> to !ascendc.local_tensor<8xui32>
// CHECK-NEXT:  ascendc.gather_l2 %2, %1, %6, %c0_i32, %c8_i64 : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xui32>, i32, i64
// CHECK-NEXT:  return %3 : tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_reindex_i16(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<8xf32, #asctile.local<UB>>
func.func @lower_reindex_i16(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi16, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
  %0 = asctile.reindex %arg0, %arg1 : tensor<8xf32, #asctile.local<UB>>, tensor<8xi16, #asctile.local<UB>>, tensor<8xf32, #asctile.local<UB>>
  return %0 : tensor<8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_reindex_i64(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi64, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<8xi64, #asctile.local<UB>> to !ascendc.local_tensor<8xi64>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<8xf32, #asctile.local<UB>> to !ascendc.local_tensor<8xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.cast_l2 %4, %0, %c8_i64 {roundMode = 0 : i32} : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi64>, i64
// CHECK-NEXT:  %5 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.muls_l2 %5, %4, %c4_i32, %c8_i64 : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i32, i64
// CHECK-NEXT:  %6 = ascendc.reinterpret_cast %5 : !ascendc.local_tensor<8xi32> to !ascendc.local_tensor<8xui32>
// CHECK-NEXT:  ascendc.gather_l2 %2, %1, %6, %c0_i32, %c8_i64 : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<8xui32>, i32, i64
// CHECK-NEXT:  return %3 : tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_reindex_i64(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<8xf32, #asctile.local<UB>>
func.func @lower_reindex_i64(%arg0: tensor<8xf32, #asctile.local<UB>>, %arg1: tensor<8xi64, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
  %0 = asctile.reindex %arg0, %arg1 : tensor<8xf32, #asctile.local<UB>>, tensor<8xi64, #asctile.local<UB>>, tensor<8xf32, #asctile.local<UB>>
  return %0 : tensor<8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_reindex_2d_src(%arg0: tensor<4x8xf32, #asctile.local<UB>>, %arg1: tensor<8xi32, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg1 : tensor<8xi32, #asctile.local<UB>> to !ascendc.local_tensor<8xi32>
// CHECK-NEXT:  %1 = builtin.unrealized_conversion_cast %arg0 : tensor<4x8xf32, #asctile.local<UB>> to !ascendc.local_tensor<4x8xf32>
// CHECK-NEXT:  %2 = ascendc.local_tensor_auto veccalc() : <8xf32>
// CHECK-NEXT:  %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:  %4 = ascendc.local_tensor_auto veccalc() : <8xi32>
// CHECK-NEXT:  ascendc.muls_l2 %4, %0, %c4_i32, %c8_i64 : !ascendc.local_tensor<8xi32>, !ascendc.local_tensor<8xi32>, i32, i64
// CHECK-NEXT:  %5 = ascendc.reinterpret_cast %4 : !ascendc.local_tensor<8xi32> to !ascendc.local_tensor<8xui32>
// CHECK-NEXT:  ascendc.gather_l2 %2, %1, %5, %c0_i32, %c8_i64 : !ascendc.local_tensor<8xf32>, !ascendc.local_tensor<4x8xf32>, !ascendc.local_tensor<8xui32>, i32, i64
// CHECK-NEXT:  return %3 : tensor<8xf32, #asctile.local<UB>>
// CHECK-NEXT:}
// RESULT-LABEL: func.func @lower_reindex_2d_src(
// RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<8xf32> to tensor<8xf32, #asctile.local<UB>>
// RESULT:      return %[[RES]] : tensor<8xf32, #asctile.local<UB>>
func.func @lower_reindex_2d_src(%arg0: tensor<4x8xf32, #asctile.local<UB>>, %arg1: tensor<8xi32, #asctile.local<UB>>) -> tensor<8xf32, #asctile.local<UB>> {
  %0 = asctile.reindex %arg0, %arg1 : tensor<4x8xf32, #asctile.local<UB>>, tensor<8xi32, #asctile.local<UB>>, tensor<8xf32, #asctile.local<UB>>
  return %0 : tensor<8xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_ub_to_ub_continuous(%arg0: tensor<128xf32, #asctile.local<UB>>) -> tensor<128xf32, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<128xf32, #asctile.local<UB>> to !ascendc.local_tensor<128xf32>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto veccalc() : <128xf32>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<128xf32> to tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:  ascendc.data_copy_l2 %1, %0, %c128_i32 {direction = #ascendc.copy_direction<veccalc, veccalc>} : !ascendc.local_tensor<128xf32>, !ascendc.local_tensor<128xf32>, i32
// CHECK-NEXT:  return %2 : tensor<128xf32, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @lower_copy_ub_to_ub_continuous(%arg0: tensor<128xf32, #asctile.local<UB>>) -> tensor<128xf32, #asctile.local<UB>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy %arg0[%c0_i32] : tensor<128xf32, #asctile.local<UB>>, tensor<128xf32, #asctile.local<UB>>
  return %0 : tensor<128xf32, #asctile.local<UB>>
}

// CHECK-LABEL: func.func @lower_copy_ub_to_ub_strided(%arg0: tensor<4x128xbf16, #asctile.local<UB>>) -> tensor<4x64xbf16, #asctile.local<UB>> {
// CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<4x128xbf16, #asctile.local<UB>> to !ascendc.local_tensor<4x128xbf16>
// CHECK-NEXT:  %1 = ascendc.local_tensor_auto veccalc() : <4x64xbf16>
// CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<4x64xbf16> to tensor<4x64xbf16, #asctile.local<UB>>
// CHECK-NEXT:  %3 = ascendc.local_tensor.subindex %0[%c64_i32] : !ascendc.local_tensor<4x128xbf16>, i32, !ascendc.local_tensor<4x128xbf16>
// CHECK-NEXT:  %4 = ascendc.construct !ascendc.data_copy_params(%c4_i32, %c4_i32, %c4_i32, %c0_i32) : i32, i32, i32, i32
// CHECK-NEXT:  ascendc.data_copy_l2 %1, %3, %4 {direction = #ascendc.copy_direction<veccalc, veccalc>} : !ascendc.local_tensor<4x64xbf16>, !ascendc.local_tensor<4x128xbf16>, !ascendc.data_copy_params
// CHECK-NEXT:  return %2 : tensor<4x64xbf16, #asctile.local<UB>>
// CHECK-NEXT:}
func.func @lower_copy_ub_to_ub_strided(%arg0: tensor<4x128xbf16, #asctile.local<UB>>) -> tensor<4x64xbf16, #asctile.local<UB>> {
  %c0_i32 = arith.constant 0 : i32
  %c64_i32 = arith.constant 64 : i32
  %0 = asctile.copy %arg0[%c0_i32, %c64_i32] : tensor<4x128xbf16, #asctile.local<UB>>, tensor<4x64xbf16, #asctile.local<UB>>
  return %0 : tensor<4x64xbf16, #asctile.local<UB>>
}

// CHECK-LABEL:  func.func @lower_copy_scale_a
// CHECK:         %0 = builtin.unrealized_conversion_cast %arg1 : tensor<2x1x16x2xi8, #asctile.local<L1>> to !ascendc.local_tensor<2x1x16x2xi8>
// CHECK-NEXT:    %1 = builtin.unrealized_conversion_cast %arg0 : tensor<32x64xf8E5M2, #asctile.local<L1>> to !ascendc.local_tensor<32x64xf8E5M2>
// CHECK-NEXT:    %2 = ascendc.local_tensor_auto a2() : <32x64xf8E5M2>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<32x64xf8E5M2> to tensor<32x64xf8E5M2, #asctile.local<L0A>>
// CHECK-NEXT:    %4 = ascendc.reinterpret_cast %2 : !ascendc.local_tensor<32x64xf8E5M2> to !ascendc.local_tensor<32x64x!ascendc.mx_f8E5M2>
// CHECK-NEXT:    %5 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c2_i32 : i32, "kStep" = %c2_i32 : i32, "srcStride" = %c2_i32 : i32, "dstStride" = %c2_i32 : i32, "ifTranspose" = %false : i1)
// CHECK-NEXT:    %6 = emitasc.init_struct !ascendc.load_data_2d_mx_params("xStartPosition" = %c0_i32 : i32, "yStartPosition" = %c0_i32 : i32, "xStep" = %c2_i32 : i32, "yStep" = %c1_i32 : i32, "srcStride" = %c1_i32 : i32, "dstStride" = %c1_i32 : i32)
// CHECK-NEXT:    %7 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<2x1x16x2xi8> to !ascendc.local_tensor<2x1x16x2xf8E8M0FNU>
// CHECK-NEXT:    ascendc.load_data_l0_mx %4, %1, %7, %5, %6 {direction = #ascendc.copy_direction<gm, a2>} : !ascendc.local_tensor<32x64x!ascendc.mx_f8E5M2>, !ascendc.local_tensor<32x64xf8E5M2>, !ascendc.local_tensor<2x1x16x2xf8E8M0FNU>, !ascendc.load_data_2d_params_v2, !ascendc.load_data_2d_mx_params
// CHECK-NEXT:    return %3 : tensor<32x64xf8E5M2, #asctile.local<L0A>>
func.func @lower_copy_scale_a(%arg0: tensor<32x64xf8E5M2, #asctile.local<L1>>, %arg1: tensor<2x1x16x2xi8, #asctile.local<L1>>) -> tensor<32x64xf8E5M2, #asctile.local<L0A>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy_scale %arg0[%c0_i32, %c0_i32], %arg1[%c0_i32, %c0_i32, %c0_i32, %c0_i32] {asctile.is_matrix_a} : tensor<32x64xf8E5M2, #asctile.local<L1>>, tensor<2x1x16x2xi8, #asctile.local<L1>>, tensor<32x64xf8E5M2, #asctile.local<L0A>>
  return %0 : tensor<32x64xf8E5M2, #asctile.local<L0A>>
}

// CHECK-LABEL:  func.func @lower_copy_scale_b
// CHECK:         %0 = builtin.unrealized_conversion_cast %arg1 : tensor<2x1x16x2xi8, #asctile.local<L1>> to !ascendc.local_tensor<2x1x16x2xi8>
// CHECK-NEXT:    %1 = builtin.unrealized_conversion_cast %arg0 : tensor<64x32xf8E5M2, #asctile.local<L1>> to !ascendc.local_tensor<64x32xf8E5M2>
// CHECK-NEXT:    %2 = ascendc.local_tensor_auto b2() : <64x32xf8E5M2>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<64x32xf8E5M2> to tensor<64x32xf8E5M2, #asctile.local<L0B>>
// CHECK-NEXT:    %4 = ascendc.reinterpret_cast %2 : !ascendc.local_tensor<64x32xf8E5M2> to !ascendc.local_tensor<64x32x!ascendc.mx_f8E5M2>
// CHECK-NEXT:    %5 = emitasc.init_struct !ascendc.load_data_2d_params_v2("mStep" = %c4_i32 : i32, "kStep" = %c1_i32 : i32, "srcStride" = %c4_i32 : i32, "dstStride" = %c2_i32 : i32, "ifTranspose" = %true : i1)
// CHECK-NEXT:    %6 = emitasc.init_struct !ascendc.load_data_2d_mx_params("xStartPosition" = %c0_i32 : i32, "yStartPosition" = %c0_i32 : i32, "xStep" = %c2_i32 : i32, "yStep" = %c1_i32 : i32, "srcStride" = %c1_i32 : i32, "dstStride" = %c1_i32 : i32)
// CHECK-NEXT:    %7 = ascendc.reinterpret_cast %0 : !ascendc.local_tensor<2x1x16x2xi8> to !ascendc.local_tensor<2x1x16x2xf8E8M0FNU>
// CHECK-NEXT:    ascendc.load_data_l0_mx %4, %1, %7, %5, %6 {direction = #ascendc.copy_direction<gm, b2>} : !ascendc.local_tensor<64x32x!ascendc.mx_f8E5M2>, !ascendc.local_tensor<64x32xf8E5M2>, !ascendc.local_tensor<2x1x16x2xf8E8M0FNU>, !ascendc.load_data_2d_params_v2, !ascendc.load_data_2d_mx_params
func.func @lower_copy_scale_b(%arg0: tensor<64x32xf8E5M2, #asctile.local<L1>>, %arg1: tensor<2x1x16x2xi8, #asctile.local<L1>>) -> tensor<64x32xf8E5M2, #asctile.local<L0B>> {
  %c0_i32 = arith.constant 0 : i32
  %0 = asctile.copy_scale %arg0[%c0_i32, %c0_i32], %arg1[%c0_i32, %c0_i32, %c0_i32, %c0_i32] : tensor<64x32xf8E5M2, #asctile.local<L1>>, tensor<2x1x16x2xi8, #asctile.local<L1>>, tensor<64x32xf8E5M2, #asctile.local<L0B>>
  return %0 : tensor<64x32xf8E5M2, #asctile.local<L0B>>
}

// CHECK-LABEL:   func.func @lower_copy_scale_l1
// CHECK:         %0 = asctile.tensor %arg0() : memref<*xi8, 22>, tensor<5x7x16x2xi8, #asctile.global>
// CHECK-NEXT:    %1 = builtin.unrealized_conversion_cast %0 : tensor<5x7x16x2xi8, #asctile.global> to !ascendc.global_tensor<5x7x16x2xi8>
// CHECK-NEXT:    %2 = ascendc.local_tensor_auto a1() alignment 32 : <5x7x16x2xi8>
// CHECK-NEXT:    %3 = builtin.unrealized_conversion_cast %2 : !ascendc.local_tensor<5x7x16x2xi8> to tensor<5x7x16x2xi8, #asctile.local<L1>>
// CHECK-NEXT:    %4 = ascendc.construct !ascendc.data_copy_params(%c5_i32, %c7_i32, %c0_i32, %c0_i32) [ui16, ui16, ui16, ui16] : i32, i32, i32, i32
// CHECK-NEXT:    ascendc.data_copy_l2 %2, %1, %4 {direction = #ascendc.copy_direction<gm, a1>} : !ascendc.local_tensor<5x7x16x2xi8>, !ascendc.global_tensor<5x7x16x2xi8>, !ascendc.data_copy_params
// CHECK-NEXT:    return %3 : tensor<5x7x16x2xi8, #asctile.local<L1>>
func.func @lower_copy_scale_l1(%arg0: memref<*xi8, 22>, %arg1: i32, %arg2: i32) -> tensor<5x7x16x2xi8, #asctile.local<L1>> {
  %c0_i32 = arith.constant 0 : i32
  %c0_i8 = arith.constant 0 : i8
  %c16_i32 = arith.constant 16 : i32
  %c2_i32 = arith.constant 2 : i32
  %0 = asctile.tensor %arg0() : memref<*xi8, 22>, tensor<5x7x16x2xi8, #asctile.global>
  %1 = asctile.load %0[%c0_i32, %c0_i32, %c0_i32, %c0_i32], %c0_i8 {asctile.load_scale} : tensor<5x7x16x2xi8, #asctile.global>, tensor<5x7x16x2xi8, #asctile.local<L1>>
  return %1: tensor<5x7x16x2xi8, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_real_shape_dynamic(
// CHECK: %[[NONNEG_M:.*]] = arith.cmpi sge, %arg3, %c0_i32
// CHECK: %[[SAFE_M:.*]] = arith.select %[[NONNEG_M]], %arg3, %arg1
// CHECK: %[[LEFT_M:.*]] = arith.subi %arg1, %[[SAFE_M]]
// CHECK: %[[TILE_M:.*]] = arith.minsi %[[LEFT_M]], %c32_i32
// CHECK: %[[REAL_M:.*]] = arith.minsi %[[TILE_M]], %arg5
// CHECK: %[[M:.*]] = arith.maxsi %[[REAL_M]], %c0_i32
// CHECK: %[[NONNEG_N:.*]] = arith.cmpi sge, %arg4, %c0_i32
// CHECK: %[[SAFE_N:.*]] = arith.select %[[NONNEG_N]], %arg4, %arg2
// CHECK: %[[LEFT_N:.*]] = arith.subi %arg2, %[[SAFE_N]]
// CHECK: %[[TILE_N:.*]] = arith.minsi %[[LEFT_N]], %c64_i32
// CHECK: %[[REAL_N:.*]] = arith.minsi %[[TILE_N]], %arg6
// CHECK: %[[N:.*]] = arith.maxsi %[[REAL_N]], %c0_i32
// CHECK: %[[L1:.*]] = ascendc.local_tensor_auto a1() : <32x64xbf16>
// CHECK: %[[HAS_M:.*]] = arith.cmpi sgt, %[[M]], %c0_i32
// CHECK: %[[HAS_N:.*]] = arith.cmpi sgt, %[[N]], %c0_i32
// CHECK: %[[ACTIVE:.*]] = arith.andi %[[HAS_M]], %[[HAS_N]]
// CHECK-NOT: ascendc.global_tensor.subindex
// CHECK: scf.if %[[ACTIVE]] {
// CHECK: %[[ROW:.*]] = arith.muli %arg3, %arg2
// CHECK: %[[OFFSET:.*]] = arith.addi %arg4, %[[ROW]]
// CHECK: %[[GM:.*]] = ascendc.global_tensor.subindex {{.*}}[%[[OFFSET]]]
// CHECK: %[[BULK:.*]] = ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c32_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[L1]], %[[GM]], %[[BULK]]
// CHECK: %[[COPIED:.*]] = arith.select %[[ACTIVE]], %[[N]], %c0_i32
// CHECK: %[[BLOCKS:.*]] = arith.ceildivsi %[[COPIED]], %c16_i32
// CHECK: %[[ROWS:.*]] = arith.subi %c32_i32, %[[M]]
// CHECK: %[[TAIL:.*]] = arith.cmpi sgt, %[[ROWS]], %c0_i32
// CHECK: %[[PAD_ROWS:.*]] = arith.andi %[[ACTIVE]], %[[TAIL]]
// CHECK: scf.if %[[PAD_ROWS]] {
// CHECK: %[[ROW_OFFSET:.*]] = arith.muli %[[M]], %c16_i32
// CHECK: %[[R:.*]] = ascendc.local_tensor.subindex %[[L1]][%[[ROW_OFFSET]]]
// CHECK: %[[RP:.*]] = ascendc.construct !ascendc.init_const_value_params(%[[BLOCKS]], %[[ROWS]], %[[M]], %c0_i32) [ui16, ui16, ui16, bf16]
// CHECK: ascendc.fill %[[R]], %[[RP]]
// CHECK: %[[COLS:.*]] = arith.subi %c4_i32, %[[BLOCKS]]
// CHECK: %[[PAD_COLS:.*]] = arith.cmpi sgt, %[[COLS]], %c0_i32
// CHECK: scf.if %[[PAD_COLS]] {
// CHECK: %[[COL_OFFSET:.*]] = arith.muli %[[BLOCKS]], %c512_i32
// CHECK: %[[COUNT:.*]] = arith.muli %[[COLS]], %c32_i32
// CHECK: %[[C:.*]] = ascendc.local_tensor.subindex %[[L1]][%[[COL_OFFSET]]]
// CHECK: %[[CP:.*]] = ascendc.construct !ascendc.init_const_value_params(%c1_i32, %[[COUNT]], %c0_i32, %c0_i32) [ui16, ui16, ui16, bf16]
// CHECK: ascendc.fill %[[C]], %[[CP]]
// CHECK-NOT: ascendc.fill
// CHECK: return
func.func @lower_load_gm_l1_real_shape_dynamic(%arg0: memref<*xbf16, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<32x64xbf16, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : bf16
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xbf16, 22>, tensor<?x?xbf16, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst, (%arg5, %arg6) : tensor<?x?xbf16, #asctile.global>, tensor<32x64xbf16, #asctile.local<L1>>
  return %1 : tensor<32x64xbf16, #asctile.local<L1>>
}

// The row count is dynamic. The column offset clips 48 requested columns to 32.
// CHECK-LABEL: func.func @lower_load_gm_l1_real_shape_nonzero_pad(
// CHECK: %[[PAD:.*]] = arith.constant 1.000000e+00 : f16
// CHECK: %[[LIMIT:.*]] = arith.minsi %arg1, %c32_i32
// CHECK: %[[OUTER:.*]] = arith.maxsi %[[LIMIT]], %c0_i32
// CHECK: scf.if
// CHECK: ascendc.global_tensor.subindex {{.*}}[%c16_i32]
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[OUTER]], %c32_i32, %c0_i32, %c48_i32, %c32_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: ascendc.construct !ascendc.init_const_value_params({{.*}}, %[[OUTER]], %[[PAD]]) [ui16, ui16, ui16, f16]
// CHECK: ascendc.fill
// CHECK: ascendc.construct !ascendc.init_const_value_params(%c1_i32, {{.*}}, %c0_i32, %[[PAD]]) [ui16, ui16, ui16, f16]
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_real_shape_nonzero_pad(%ptr: memref<*xf16, 22>, %rows: i32) -> tensor<32x64xf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %offset = arith.constant 16 : i32
  %cols = arith.constant 48 : i32
  %pad = arith.constant 1.0 : f16
  %gm = asctile.tensor %ptr() : memref<*xf16, 22>, tensor<48x48xf16, #asctile.global>
  %tile = asctile.load %gm[%zero, %offset], %pad, (%rows, %cols) : tensor<48x48xf16, #asctile.global>, tensor<32x64xf16, #asctile.local<L1>>
  return %tile : tensor<32x64xf16, #asctile.local<L1>>
}

// 8-bit L1 fills widen to ui16 and replicate the byte into both lanes of each 16-bit word.
// CHECK-LABEL: func.func @lower_load_gm_l1_real_shape_i8_nonzero_pad(
// CHECK: %[[PACKED:.*]] = arith.constant 771 : i32
// CHECK: %[[ROW_SUB:.*]] = ascendc.local_tensor.subindex %{{.*}}[%{{.*}}] : !ascendc.local_tensor<32x64xi8>, i32, !ascendc.local_tensor<32x64xi8>
// CHECK: %[[ROW_U16:.*]] = ascendc.reinterpret_cast %[[ROW_SUB]] : !ascendc.local_tensor<32x64xi8> to !ascendc.local_tensor<32x64xui16>
// CHECK: %[[ROW_P:.*]] = ascendc.construct !ascendc.init_const_value_params({{.*}}, %[[PACKED]]) [ui16, ui16, ui16, ui16]
// CHECK: ascendc.fill %[[ROW_U16]], %[[ROW_P]]
// CHECK: %[[COL_SUB:.*]] = ascendc.local_tensor.subindex %{{.*}}[%{{.*}}] : !ascendc.local_tensor<32x64xi8>, i32, !ascendc.local_tensor<32x64xi8>
// CHECK: %[[COL_U16:.*]] = ascendc.reinterpret_cast %[[COL_SUB]] : !ascendc.local_tensor<32x64xi8> to !ascendc.local_tensor<32x64xui16>
// CHECK: %[[COL_P:.*]] = ascendc.construct !ascendc.init_const_value_params(%c1_i32, {{.*}}, %c0_i32, %[[PACKED]]) [ui16, ui16, ui16, ui16]
// CHECK: ascendc.fill %[[COL_U16]], %[[COL_P]]
func.func @lower_load_gm_l1_real_shape_i8_nonzero_pad(%ptr: memref<*xi8, 22>, %rows: i32) -> tensor<32x64xi8, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %cols = arith.constant 32 : i32
  %pad = arith.constant 3 : i8
  %gm = asctile.tensor %ptr() : memref<*xi8, 22>, tensor<48x64xi8, #asctile.global>
  %tile = asctile.load %gm[%zero, %zero], %pad, (%rows, %cols) : tensor<48x64xi8, #asctile.global>, tensor<32x64xi8, #asctile.local<L1>>
  return %tile : tensor<32x64xi8, #asctile.local<L1>>
}

// Dn2Nz takes the aligned inner extent from GM rows and allows dynamic columns.
// CHECK-LABEL: func.func @lower_load_gm_l1_transpose_a_nonzero_pad(
// CHECK: %[[PAD:.*]] = arith.constant -1.000000e+00 : f32
// CHECK: %[[LIMIT:.*]] = arith.minsi %arg1, %c32_i32
// CHECK: %[[OUTER:.*]] = arith.maxsi %[[LIMIT]], %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.dn2nz_params(%c1_i32, %[[OUTER]], %c24_i32, %c0_i32, %c48_i32, %c32_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: ascendc.construct !ascendc.init_const_value_params({{.*}}, %[[OUTER]], %[[PAD]]) [ui16, ui16, ui16, f32]
// CHECK: ascendc.fill
// CHECK: ascendc.construct !ascendc.init_const_value_params(%c1_i32, {{.*}}, %c0_i32, %[[PAD]]) [ui16, ui16, ui16, f32]
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_transpose_a_nonzero_pad(%ptr: memref<*xf32, 22>, %cols: i32) -> tensor<32x64xf32, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %rows = arith.constant 24 : i32
  %pad = arith.constant -1.0 : f32
  %gm = asctile.tensor %ptr() : memref<*xf32, 22>, tensor<64x48xf32, #asctile.global>
  %tile = asctile.load %gm[%zero, %zero], %pad, (%rows, %cols) {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<64x48xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
  return %tile : tensor<32x64xf32, #asctile.local<L1>>
}

// An empty GM tail fills the entire tile and performs no data transfer.
// CHECK-LABEL: func.func @lower_load_gm_l1_empty_tail(
// CHECK: %[[PAD:.*]] = arith.constant 1.000000e+00 : f16
// CHECK-NOT: ascendc.data_copy_l2
// CHECK: %[[L1:.*]] = ascendc.local_tensor_auto a1() : <16x32xf16>
// CHECK: %[[INIT:.*]] = ascendc.construct !ascendc.init_const_value_params(%c1_i32, %c32_i32, %c0_i32, %[[PAD]]) [ui16, ui16, ui16, f16]
// CHECK: ascendc.fill %[[L1]], %[[INIT]]
// CHECK-NOT: ascendc.data_copy_l2
// CHECK: return
func.func @lower_load_gm_l1_empty_tail(%ptr: memref<*xf16, 22>) -> tensor<16x32xf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %rows = arith.constant 16 : i32
  %cols = arith.constant 32 : i32
  %pad = arith.constant 1.0 : f16
  %gm = asctile.tensor %ptr() : memref<*xf16, 22>, tensor<16x32xf16, #asctile.global>
  %tile = asctile.load %gm[%zero, %cols], %pad, (%rows, %cols) : tensor<16x32xf16, #asctile.global>, tensor<16x32xf16, #asctile.local<L1>>
  return %tile : tensor<16x32xf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_store_fixpipe_empty_tail(
// CHECK-NOT: ascendc.fixpipe
// CHECK: return
func.func @lower_store_fixpipe_empty_tail(%ptr: memref<*xf32, 22>, %acc: tensor<16x16xf32, #asctile.local<L0C>>) {
  %zero = arith.constant 0 : i32
  %size = arith.constant 16 : i32
  %gm = asctile.tensor %ptr() : memref<*xf32, 22>, tensor<16x16xf32, #asctile.global>
  asctile.store_fixpipe %acc, %gm [%size, %zero], (%size, %size) : tensor<16x16xf32, #asctile.local<L0C>>, tensor<16x16xf32, #asctile.global>
  return
}

// B stays in GM order in L1. In f32 the 24 physical rows need 32 rows of storage,
// even though the transposed logical shape has a C0-aligned width of 24.
// CHECK-LABEL: func.func @lower_load_gm_l1_transpose_b_physical_shape(
// CHECK: %[[PHYSICAL:.*]] = ascendc.local_tensor_auto a1() : <24x32xf32>
// CHECK: %[[L1:.*]] = ascendc.reinterpret_cast %[[PHYSICAL]] : !ascendc.local_tensor<24x32xf32> to !ascendc.local_tensor<32x24xf32>
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %c24_i32, %c32_i32, %c0_i32, %c32_i32, %c32_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 %[[L1]], {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: ascendc.construct !ascendc.init_const_value_params(%c4_i32, %c8_i32, %c24_i32, %c0_i32)
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_transpose_b_physical_shape(%ptr: memref<*xf32, 22>) -> tensor<32x24xf32, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %pad = arith.constant 0.0 : f32
  %gm = asctile.tensor %ptr() : memref<*xf32, 22>, tensor<24x32xf32, #asctile.global>
  %tile = asctile.load %gm[%zero, %zero], %pad {asctile.transpose_b_l1} : tensor<24x32xf32, #asctile.global>, tensor<32x24xf32, #asctile.local<L1>>
  return %tile : tensor<32x24xf32, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_transpose_b_real_shape(
// CHECK: %[[ROWS:.*]] = arith.minsi {{.*}}, %c64_i32
// CHECK: arith.minsi %[[ROWS]], %arg5
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: %[[COLS:.*]] = arith.minsi {{.*}}, %c32_i32
// CHECK: arith.minsi %[[COLS]], %arg6
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.nd2nz_params(%c1_i32, %[[M]], %[[N]], %c0_i32, %arg2, %c64_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: %[[COPIED:.*]] = arith.select {{.*}}, %[[N]], %c0_i32
// CHECK: %[[BLOCKS:.*]] = arith.ceildivsi %[[COPIED]], %c16_i32
// CHECK: %[[TAIL:.*]] = arith.subi %c64_i32, %[[M]]
// CHECK: ascendc.construct !ascendc.init_const_value_params(%[[BLOCKS]], %[[TAIL]], %[[M]], %c0_i32)
// CHECK: ascendc.fill
// CHECK: arith.subi %c2_i32, %[[BLOCKS]]
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_transpose_b_real_shape(%arg0: memref<*xbf16, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<32x64xbf16, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : bf16
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xbf16, 22>, tensor<?x?xbf16, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst, (%arg5, %arg6) {asctile.transpose_b_l1} : tensor<?x?xbf16, #asctile.global>, tensor<32x64xbf16, #asctile.local<L1>>
  return %1 : tensor<32x64xbf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_load_gm_l1_transpose_a_real_shape(
// CHECK: %[[ROWS:.*]] = arith.minsi {{.*}}, %c64_i32
// CHECK: arith.minsi %[[ROWS]], %arg5
// CHECK: %[[M:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: %[[COLS:.*]] = arith.minsi {{.*}}, %c32_i32
// CHECK: arith.minsi %[[COLS]], %arg6
// CHECK: %[[N:.*]] = arith.maxsi {{.*}}, %c0_i32
// CHECK: scf.if
// CHECK: ascendc.construct !ascendc.dn2nz_params(%c1_i32, %[[N]], %[[M]], %c0_i32, %arg2, %c32_i32, %c1_i32, %c0_i32)
// CHECK: ascendc.data_copy_l2 {{.*}} {direction = #ascendc.copy_direction<gm, a1>}
// CHECK: %[[COPIED:.*]] = arith.select {{.*}}, %[[M]], %c0_i32
// CHECK: %[[BLOCKS:.*]] = arith.ceildivsi %[[COPIED]], %c16_i32
// CHECK: %[[TAIL:.*]] = arith.subi %c32_i32, %[[N]]
// CHECK: ascendc.construct !ascendc.init_const_value_params(%[[BLOCKS]], %[[TAIL]], %[[N]], %c0_i32)
// CHECK: ascendc.fill
// CHECK: arith.subi %c4_i32, %[[BLOCKS]]
// CHECK: ascendc.fill
func.func @lower_load_gm_l1_transpose_a_real_shape(%arg0: memref<*xbf16, 22>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) -> tensor<32x64xbf16, #asctile.local<L1>> {
  %cst = arith.constant 0.000000e+00 : bf16
  %0 = asctile.tensor %arg0(%arg1, %arg2) : memref<*xbf16, 22>, tensor<?x?xbf16, #asctile.global>
  %1 = asctile.load %0[%arg3, %arg4], %cst, (%arg5, %arg6) {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<?x?xbf16, #asctile.global>, tensor<32x64xbf16, #asctile.local<L1>>
  return %1 : tensor<32x64xbf16, #asctile.local<L1>>
}

// CHECK-LABEL: func.func @lower_store_fixpipe_real_shape_clamped(
// CHECK: %[[NONNEG_N:.*]] = arith.cmpi sge, %arg3, %c0_i32
// CHECK: %[[SAFE_N:.*]] = arith.select %[[NONNEG_N]], %arg3, %c32_i32
// CHECK: %[[LEFT_N:.*]] = arith.subi %c32_i32, %[[SAFE_N]]
// CHECK: %[[TILE_N:.*]] = arith.minsi %[[LEFT_N]], %c16_i32
// CHECK: %[[REAL_N:.*]] = arith.minsi %[[TILE_N]], %arg5
// CHECK: %[[N:.*]] = arith.maxsi %[[REAL_N]], %c0_i32
// CHECK: %[[NONNEG_M:.*]] = arith.cmpi sge, %arg2, %c0_i32
// CHECK: %[[SAFE_M:.*]] = arith.select %[[NONNEG_M]], %arg2, %c32_i32
// CHECK: %[[LEFT_M:.*]] = arith.subi %c32_i32, %[[SAFE_M]]
// CHECK: %[[TILE_M:.*]] = arith.minsi %[[LEFT_M]], %c16_i32
// CHECK: %[[REAL_M:.*]] = arith.minsi %[[TILE_M]], %arg4
// CHECK: %[[M:.*]] = arith.maxsi %[[REAL_M]], %c0_i32
// CHECK: scf.if
// CHECK: emitasc.init_struct !ascendc.fixpipe_params_v220("nSize" = %[[N]] : i32, "mSize" = %[[M]] : i32, "srcStride" = %c16_i32 : i32, "dstStride" = %c32_i32 : i32)
// CHECK: ascendc.fixpipe {{.*}} {direction = #ascendc.copy_direction<co1, gm>}
// CHECK-NEXT: }
func.func @lower_store_fixpipe_real_shape_clamped(%arg0: memref<*xf32, 22>, %arg1: tensor<16x16xf32, #asctile.local<L0C>>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x32xf32, #asctile.global>
  asctile.store_fixpipe %arg1, %0 [%arg2, %arg3], (%arg4, %arg5) : tensor<16x16xf32, #asctile.local<L0C>>, tensor<32x32xf32, #asctile.global>
  return
}

// -----

module attributes {ascendc.cv_ratio = 2 : i64} {
  // CHECK-LABEL: func.func @lower_copy_ub_l1_dual_vector_fp16(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf16, #asctile.local<UB>> to !ascendc.local_tensor<16x32xf16>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xf16>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c1_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c2_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %4 = arith.muli %arg1, %c16_i32 : i32
  // CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c256_i32 : i32
  // CHECK-NEXT:    %7 = arith.addi %6, %c80_i32 : i32
  // CHECK-NEXT:    %8 = ascendc.local_tensor.subindex %1[%7] : !ascendc.local_tensor<16x32xf16>, i32, !ascendc.local_tensor<16x32xf16>
  // CHECK-NEXT:  ascendc.data_copy_l2 %8, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x32xf16>, !ascendc.local_tensor<16x32xf16>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x32xf16, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_dual_vector_fp16(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf16> to tensor<16x32xf16, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x32xf16, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_dual_vector_fp16(%arg0: tensor<16x32xf16, #asctile.local<UB>>) -> tensor<16x32xf16, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %c5_i32 = arith.constant 5 : i32
    %0 = asctile.copy %arg0[%c5_i32, %c0_i32] : tensor<16x32xf16, #asctile.local<UB>>, tensor<16x32xf16, #asctile.local<L1>>
    return %0 : tensor<16x32xf16, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_dual_vector_fp32(%arg0: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x32xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x32xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x32xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c3_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c4_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %4 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:    %7 = arith.addi %6, %c24_i32 : i32
  // CHECK-NEXT:    %8 = ascendc.local_tensor.subindex %1[%7] : !ascendc.local_tensor<16x32xf32>, i32, !ascendc.local_tensor<16x32xf32>
  // CHECK-NEXT:  ascendc.data_copy_l2 %8, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<16x32xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x32xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_dual_vector_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x32xf32> to tensor<16x32xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x32xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_dual_vector_fp32(%arg0: tensor<16x32xf32, #asctile.local<UB>>) -> tensor<16x32xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %c3_i32 = arith.constant 3 : i32
    %0 = asctile.copy %arg0[%c3_i32, %c0_i32] : tensor<16x32xf32, #asctile.local<UB>>, tensor<16x32xf32, #asctile.local<L1>>
    return %0 : tensor<16x32xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_dual_vector_split_by_m_fp32(%arg0: tensor<8x128xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<8x128xf32, #asctile.local<UB>> to !ascendc.local_tensor<8x128xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x128xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c8_i32, %c1_i32, %c15_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c16_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %4 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<8x128xf32>, i32, !ascendc.local_tensor<8x128xf32>
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:    %7 = arith.addi %6, %c64_i32 : i32
  // CHECK-NEXT:    %8 = ascendc.local_tensor.subindex %1[%7] : !ascendc.local_tensor<16x128xf32>, i32, !ascendc.local_tensor<16x128xf32>
  // CHECK-NEXT:  ascendc.data_copy_l2 %8, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x128xf32>, !ascendc.local_tensor<8x128xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_dual_vector_split_by_m_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x128xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_dual_vector_split_by_m_fp32(%arg0: tensor<8x128xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = asctile.copy %arg0[%c8_i32, %c0_i32] : tensor<8x128xf32, #asctile.local<UB>>, tensor<16x128xf32, #asctile.local<L1>>
    return %0 : tensor<16x128xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_dual_vector_split_by_n_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x64xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x128xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c7_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c8_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %4 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:    %5 = ascendc.local_tensor.subindex %0[%4] : !ascendc.local_tensor<16x64xf32>, i32, !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:    %7 = arith.addi %6, %c1024_i32 : i32
  // CHECK-NEXT:    %8 = ascendc.local_tensor.subindex %1[%7] : !ascendc.local_tensor<16x128xf32>, i32, !ascendc.local_tensor<16x128xf32>
  // CHECK-NEXT:  ascendc.data_copy_l2 %8, %5, %3 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x128xf32>, !ascendc.local_tensor<16x64xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_dual_vector_split_by_n_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x128xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_dual_vector_split_by_n_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = asctile.copy %arg0[%c0_i32, %c64_i32] : tensor<16x64xf32, #asctile.local<UB>>, tensor<16x128xf32, #asctile.local<L1>>
    return %0 : tensor<16x128xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_join_by_m_fp32(%arg0: tensor<8x128xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<8x128xf32, #asctile.local<UB>> to !ascendc.local_tensor<8x128xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x128xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.get_sub_block_idx : i32
  // CHECK-NEXT:  %4 = arith.muli %3, %c64_i32 : i32
  // CHECK-NEXT:  %5 = ascendc.construct !ascendc.data_copy_params(%c8_i32, %c1_i32, %c15_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c16_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %0[%6] : !ascendc.local_tensor<8x128xf32>, i32, !ascendc.local_tensor<8x128xf32>
  // CHECK-NEXT:    %8 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:    %9 = arith.addi %8, %4 : i32
  // CHECK-NEXT:    %10 = ascendc.local_tensor.subindex %1[%9] : !ascendc.local_tensor<16x128xf32>, i32, !ascendc.local_tensor<16x128xf32>
  // CHECK-NEXT:  ascendc.data_copy_l2 %10, %7, %5 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x128xf32>, !ascendc.local_tensor<8x128xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_join_by_m_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x128xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_join_by_m_fp32(%arg0: tensor<8x128xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %0 = asctile.copy %arg0[%c0_i32, %c0_i32] {distrib = #asctile.distrib_mode<join_by_m>} : tensor<8x128xf32, #asctile.local<UB>>, tensor<16x128xf32, #asctile.local<L1>>
    return %0 : tensor<16x128xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_join_by_n_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x64xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x128xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.get_sub_block_idx : i32
  // CHECK-NEXT:  %4 = arith.muli %3, %c1024_i32 : i32
  // CHECK-NEXT:  %5 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c7_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.for %arg1 = %c0_i32 to %c8_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:    %6 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:    %7 = ascendc.local_tensor.subindex %0[%6] : !ascendc.local_tensor<16x64xf32>, i32, !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:    %8 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:    %9 = arith.addi %8, %4 : i32
  // CHECK-NEXT:    %10 = ascendc.local_tensor.subindex %1[%9] : !ascendc.local_tensor<16x128xf32>, i32, !ascendc.local_tensor<16x128xf32>
  // CHECK-NEXT:  ascendc.data_copy_l2 %10, %7, %5 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x128xf32>, !ascendc.local_tensor<16x64xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x128xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_join_by_n_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x128xf32> to tensor<16x128xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x128xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_join_by_n_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x128xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %0 = asctile.copy %arg0[%c0_i32, %c0_i32] {distrib = #asctile.distrib_mode<join_by_n>} : tensor<16x64xf32, #asctile.local<UB>>, tensor<16x128xf32, #asctile.local<L1>>
    return %0 : tensor<16x128xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_full_vec0_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x64xf32, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x64xf32, #asctile.local<UB>> to !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x64xf32>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x64xf32> to tensor<16x64xf32, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.get_sub_block_idx : i32
  // CHECK-NEXT:  %4 = arith.cmpi eq, %3, %c0_i32 : i32
  // CHECK-NEXT:  %5 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c7_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.if %4 {
  // CHECK-NEXT:      scf.for %arg1 = %c0_i32 to %c8_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:      %6 = arith.muli %arg1, %c8_i32 : i32
  // CHECK-NEXT:      %7 = ascendc.local_tensor.subindex %0[%6] : !ascendc.local_tensor<16x64xf32>, i32, !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:      %8 = arith.muli %arg1, %c128_i32 : i32
  // CHECK-NEXT:      %9 = ascendc.local_tensor.subindex %1[%8] : !ascendc.local_tensor<16x64xf32>, i32, !ascendc.local_tensor<16x64xf32>
  // CHECK-NEXT:    ascendc.data_copy_l2 %9, %7, %5 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x64xf32>, !ascendc.local_tensor<16x64xf32>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x64xf32, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_full_vec0_fp32(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x64xf32> to tensor<16x64xf32, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x64xf32, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_full_vec0_fp32(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x64xf32, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %0 = asctile.copy %arg0[%c0_i32, %c0_i32] {distrib = #asctile.distrib_mode<full_vec0>} : tensor<16x64xf32, #asctile.local<UB>>, tensor<16x64xf32, #asctile.local<L1>>
    return %0 : tensor<16x64xf32, #asctile.local<L1>>
  }

  // CHECK-LABEL: func.func @lower_copy_ub_l1_full_vec1_fp16(%arg0: tensor<16x64xf16, #asctile.local<UB>>) -> tensor<16x64xf16, #asctile.local<L1>> {
  // CHECK:       %0 = builtin.unrealized_conversion_cast %arg0 : tensor<16x64xf16, #asctile.local<UB>> to !ascendc.local_tensor<16x64xf16>
  // CHECK-NEXT:  %1 = ascendc.local_tensor_auto a1() : <16x64xf16>
  // CHECK-NEXT:  %2 = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x64xf16> to tensor<16x64xf16, #asctile.local<L1>>
  // CHECK-NEXT:  %3 = ascendc.get_sub_block_idx : i32
  // CHECK-NEXT:  %4 = arith.cmpi eq, %3, %c1_i32 : i32
  // CHECK-NEXT:  %5 = ascendc.construct !ascendc.data_copy_params(%c16_i32, %c1_i32, %c3_i32, %c0_i32) : i32, i32, i32, i32
  // CHECK-NEXT:    scf.if %4 {
  // CHECK-NEXT:      scf.for %arg1 = %c0_i32 to %c4_i32 step %c1_i32  : i32 {
  // CHECK-NEXT:      %6 = arith.muli %arg1, %c16_i32 : i32
  // CHECK-NEXT:      %7 = ascendc.local_tensor.subindex %0[%6] : !ascendc.local_tensor<16x64xf16>, i32, !ascendc.local_tensor<16x64xf16>
  // CHECK-NEXT:      %8 = arith.muli %arg1, %c256_i32 : i32
  // CHECK-NEXT:      %9 = ascendc.local_tensor.subindex %1[%8] : !ascendc.local_tensor<16x64xf16>, i32, !ascendc.local_tensor<16x64xf16>
  // CHECK-NEXT:    ascendc.data_copy_l2 %9, %7, %5 {direction = #ascendc.copy_direction<veccalc, a1>} : !ascendc.local_tensor<16x64xf16>, !ascendc.local_tensor<16x64xf16>, !ascendc.data_copy_params
  // CHECK-NEXT:  }
  // CHECK-NEXT:  }
  // CHECK-NEXT:  return %2 : tensor<16x64xf16, #asctile.local<L1>>
  // CHECK-NEXT:}
  // RESULT-LABEL: func.func @lower_copy_ub_l1_full_vec1_fp16(
  // RESULT:      %[[RES:[0-9]+]] = builtin.unrealized_conversion_cast %1 : !ascendc.local_tensor<16x64xf16> to tensor<16x64xf16, #asctile.local<L1>>
  // RESULT:      return %[[RES]] : tensor<16x64xf16, #asctile.local<L1>>
  func.func @lower_copy_ub_l1_full_vec1_fp16(%arg0: tensor<16x64xf16, #asctile.local<UB>>) -> tensor<16x64xf16, #asctile.local<L1>> {
    %c0_i32 = arith.constant 0 : i32
    %0 = asctile.copy %arg0[%c0_i32, %c0_i32] {distrib = #asctile.distrib_mode<full_vec1>} : tensor<16x64xf16, #asctile.local<UB>>, tensor<16x64xf16, #asctile.local<L1>>
    return %0 : tensor<16x64xf16, #asctile.local<L1>>
  }
}
