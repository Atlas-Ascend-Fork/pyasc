// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -split-input-file -verify-diagnostics %s

func.func @broadcast_source_rank_higher(%arg0: tensor<2x1xf32, #asctile.local<UB>>) -> tensor<2xf32, #asctile.local<UB>> {
  // expected-error@below {{operand type is not broadcastable to result type}}
  %0 = asctile.broadcast %arg0 : tensor<2x1xf32, #asctile.local<UB>> to tensor<2xf32, #asctile.local<UB>>
  return %0 : tensor<2xf32, #asctile.local<UB>>
}

// -----

func.func @broadcast_dimension_mismatch(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<32x128xf32, #asctile.local<UB>> {
  // expected-error@below {{operand type is not broadcastable to result type}}
  %0 = asctile.broadcast %arg0 : tensor<32xf32, #asctile.local<UB>> to tensor<32x128xf32, #asctile.local<UB>>
  return %0 : tensor<32x128xf32, #asctile.local<UB>>
}

// -----

func.func @broadcast_result_dimension_not_maximum(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<1xf32, #asctile.local<UB>> {
  // expected-error@below {{operand type is not broadcastable to result type}}
  %0 = asctile.broadcast %arg0 : tensor<32xf32, #asctile.local<UB>> to tensor<1xf32, #asctile.local<UB>>
  return %0 : tensor<1xf32, #asctile.local<UB>>
}

// -----

// expected-error@below {{global tensor must have at least one dimension}}
func.func private @global_tensor_0d(tensor<f32, #asctile.global>)

// -----

// expected-error@below {{local tensor must have at least one dimension}}
func.func private @local_tensor_0d(tensor<f32, #asctile.local<UB>>)

// -----

// expected-error@below {{local tensor must have static shape}}
func.func private @local_tensor_dynamic_shape(tensor<32x?xf32, #asctile.local<L1>>)

// -----

func.func @tensor_wrong_sizes(%arg0: memref<*xf32, 22>, %arg1: i32) -> tensor<?x?xf32, #asctile.global> {
  // expected-error@below {{must have value in 'sizes' for each dynamic dimension}}
  %0 = asctile.tensor %arg0(%arg1) : memref<*xf32, 22>, tensor<?x?xf32, #asctile.global>
  return %0 : tensor<?x?xf32, #asctile.global>
}

// -----

func.func @dim_index_exceeds_rank(%arg0: memref<*xf32, 22>) -> i32 {
  %0 = asctile.tensor %arg0() : memref<*xf32, 22>, tensor<32x64xf32, #asctile.global>
  // expected-error@below {{'index' 2 must not exceed the tensor rank 2}}
  %d = asctile.dim %0, 2 : tensor<32x64xf32, #asctile.global>
  return %d : i32
}

// -----

func.func @load_real_shape_non_ub(%arg0: tensor<64xf16, #asctile.global>, %arg1: f16, %arg2: i32) -> tensor<64xf16, #asctile.local<L1>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{only supports 2D 'real_shape' for cube location L1}}
  %0 = asctile.load %arg0[%c0], %arg1, (%arg2) : tensor<64xf16, #asctile.global>, tensor<64xf16, #asctile.local<L1>>
  return %0 : tensor<64xf16, #asctile.local<L1>>
}

// -----

func.func @load_real_shape_bt(%arg0: tensor<64xf16, #asctile.global>, %arg1: f16, %arg2: i32) -> tensor<64xf16, #asctile.local<BT>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{only supports 'real_shape' with UB, L1, L0A, L0B, or Auto location, got BT}}
  %0 = asctile.load %arg0[%c0], %arg1, (%arg2) : tensor<64xf16, #asctile.global>, tensor<64xf16, #asctile.local<BT>>
  return %0 : tensor<64xf16, #asctile.local<BT>>
}

// -----

func.func @load_real_shape_l1_transpose_exceeds(%arg0: tensor<64x64xf16, #asctile.global>, %arg1: f16) -> tensor<32x64xf16, #asctile.local<L1>> {
  %c0 = arith.constant 0 : i32
  %c60 = arith.constant 60 : i32
  %c40 = arith.constant 40 : i32
  // expected-error@below {{real_shape exceeds tensor shape: real_dim is 40 but tile_dim is 32}}
  %0 = asctile.load %arg0[%c0, %c0], %arg1, (%c60, %c40) {asctile.transpose_b_l1} : tensor<64x64xf16, #asctile.global>, tensor<32x64xf16, #asctile.local<L1>>
  return %0 : tensor<32x64xf16, #asctile.local<L1>>
}

// -----

func.func @load_real_shape_size_mismatch(%arg0: tensor<64x128xf16, #asctile.global>, %arg1: f16, %arg2: i32) -> tensor<64x64xf16, #asctile.local<UB>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{real_shape must have same size as tensor shape}}
  %0 = asctile.load %arg0[%c0, %c0], %arg1, (%arg2) : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<UB>>
  return %0 : tensor<64x64xf16, #asctile.local<UB>>
}

// -----

func.func @load_real_shape_exceeds_tile(%arg0: tensor<64x128xf16, #asctile.global>, %arg1: f16) -> tensor<64x64xf16, #asctile.local<UB>> {
  %c0 = arith.constant 0 : i32
  %c128 = arith.constant 128 : i32
  // expected-error@below {{real_shape exceeds tensor shape}}
  %0 = asctile.load %arg0[%c0, %c0], %arg1, (%c128, %c128) : tensor<64x128xf16, #asctile.global>, tensor<64x64xf16, #asctile.local<UB>>
  return %0 : tensor<64x64xf16, #asctile.local<UB>>
}

// -----

func.func @store_real_shape_size_mismatch(%arg0: tensor<16x16xf32, #asctile.local<UB>>, %arg1: tensor<?x?xf32, #asctile.global>, %arg2: i32) {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{real_shape must have same size as tensor shape}}
  asctile.store %arg0, %arg1[%c0, %c0], (%arg2) : tensor<16x16xf32, #asctile.local<UB>>, tensor<?x?xf32, #asctile.global>
  return
}

// -----

func.func @store_real_shape_exceeds_tile(%arg0: tensor<16x16xf32, #asctile.local<UB>>, %arg1: tensor<?x?xf32, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  %c32 = arith.constant 32 : i32
  // expected-error@below {{real_shape exceeds tensor shape}}
  asctile.store %arg0, %arg1[%c0, %c0], (%c32, %c32) : tensor<16x16xf32, #asctile.local<UB>>, tensor<?x?xf32, #asctile.global>
  return
}

// -----

func.func @store_fixpipe_flat_gm(%tile: tensor<16x16xf32, #asctile.local<L0C>>, %gm: tensor<256xf32, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  // expected-error@below {{requires a 2D L0C tile, a 2D global tensor and two offsets}}
  asctile.store_fixpipe %tile, %gm[%c0], (%c16, %c16) : tensor<16x16xf32, #asctile.local<L0C>>, tensor<256xf32, #asctile.global>
  return
}

// -----

func.func @store_fixpipe_batched_gm(%tile: tensor<16x16xf32, #asctile.local<L0C>>, %gm: tensor<?x?x?xf32, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{requires a 2D L0C tile, a 2D global tensor and two offsets}}
  asctile.store_fixpipe %tile, %gm[%c0, %c0, %c0] : tensor<16x16xf32, #asctile.local<L0C>>, tensor<?x?x?xf32, #asctile.global>
  return
}

// -----

func.func @store_fixpipe_missing_offset(%tile: tensor<16x16xf32, #asctile.local<L0C>>, %gm: tensor<?x?xf32, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{requires a 2D L0C tile, a 2D global tensor and two offsets}}
  asctile.store_fixpipe %tile, %gm[%c0] : tensor<16x16xf32, #asctile.local<L0C>>, tensor<?x?xf32, #asctile.global>
  return
}

// -----

func.func @store_fixpipe_type_mismatch(%arg0: tensor<16x16xf32, #asctile.local<L0C>>, %arg1: tensor<16x16xi8, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{failed to verify that all of {base, value} have same element type}}
  asctile.store_fixpipe %arg0, %arg1[%c0, %c0] : tensor<16x16xf32, #asctile.local<L0C>>, tensor<16x16xi8, #asctile.global>
  return
}

// -----

func.func @store_fixpipe_real_shape_exceeds(%arg0: tensor<16x16xf32, #asctile.local<L0C>>, %arg1: tensor<?x?xf32, #asctile.global>) {
  %c0 = arith.constant 0 : i32
  %c32 = arith.constant 32 : i32
  // expected-error@below {{real_shape exceeds tensor shape}}
  asctile.store_fixpipe %arg0, %arg1[%c0, %c0], (%c32, %c32) : tensor<16x16xf32, #asctile.local<L0C>>, tensor<?x?xf32, #asctile.global>
  return
}

// -----

func.func @copy_fixpipe_type_mismatch(%arg0: tensor<16x16xf32, #asctile.local<L0C>>) -> tensor<16x16xi8, #asctile.local<UB>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{failed to verify that all of {base, result} have same element type}}
  %0 = asctile.copy_fixpipe %arg0[%c0, %c0] : tensor<16x16xf32, #asctile.local<L0C>>, tensor<16x16xi8, #asctile.local<UB>>
  return %0 : tensor<16x16xi8, #asctile.local<UB>>
}

// -----

func.func @copy_split_by_n_ub_to_l1(%arg0: tensor<16x64xf32, #asctile.local<UB>>) -> tensor<16x64xf32, #asctile.local<L1>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{'distrib' mode split_by_n is only supported when copying from L0C to UB}}
  %0 = asctile.copy %arg0[%c0, %c0] {distrib = #asctile.distrib_mode<split_by_n>} : tensor<16x64xf32, #asctile.local<UB>>, tensor<16x64xf32, #asctile.local<L1>>
  return %0 : tensor<16x64xf32, #asctile.local<L1>>
}

// -----

func.func @copy_join_by_m_l0c_to_ub(%arg0: tensor<32x64xf32, #asctile.local<L0C>>) -> tensor<32x64xf32, #asctile.local<UB>> {
  %c0 = arith.constant 0 : i32
  // expected-error@below {{'distrib' mode join_by_m is only supported when copying from UB to L1}}
  %0 = asctile.copy %arg0[%c0, %c0] {distrib = #asctile.distrib_mode<join_by_m>} : tensor<32x64xf32, #asctile.local<L0C>>, tensor<32x64xf32, #asctile.local<UB>>
  return %0 : tensor<32x64xf32, #asctile.local<UB>>
}

// -----

func.func @accumulator_bias_shape_mismatch(%arg0: tensor<16xf32, #asctile.local<BT>>) -> tensor<8x8xf32, #asctile.local<L0C>> {
  // expected-error@below {{bias shape must match result's second dimension}}
  %0 = asctile.accumulator %arg0 : tensor<8x8xf32, #asctile.local<L0C>>, tensor<16xf32, #asctile.local<BT>>
  return %0 : tensor<8x8xf32, #asctile.local<L0C>>
}

// -----

func.func @cube_group_yield_type_mismatch(%arg0: tensor<32xf32, #asctile.local<L1>>) -> tensor<32xf32, #asctile.local<UB>> {
  // expected-error@below {{yield operand type at index 0 ('tensor<32xf32, #asctile.local<L1>>') does not match result type ('tensor<32xf32, #asctile.local<UB>>')}}
  %0 = asctile.vector_group(%arg0 : tensor<32xf32, #asctile.local<L1>>) {
    %1 = asctile.relu %arg0 : tensor<32xf32, #asctile.local<L1>>
    asctile.yield %1 : tensor<32xf32, #asctile.local<L1>>
  } : tensor<32xf32, #asctile.local<UB>>
  return %0 : tensor<32xf32, #asctile.local<UB>>
}

// -----

func.func @vector_group_yield_count_mismatch(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<32xf32, #asctile.local<UB>> {
  // expected-error@below {{number of yield operands (2) must match number of results (1)}}
  %0 = asctile.vector_group(%arg0 : tensor<32xf32, #asctile.local<UB>>) {
    %1 = asctile.relu %arg0 : tensor<32xf32, #asctile.local<UB>>
    asctile.yield %1, %1 : tensor<32xf32, #asctile.local<UB>>, tensor<32xf32, #asctile.local<UB>>
  } : tensor<32xf32, #asctile.local<UB>>
  return %0 : tensor<32xf32, #asctile.local<UB>>
}

// -----

func.func @cv_strategy_yield_count_mismatch(%arg0: tensor<32x64xf32, #asctile.local<UB>>) -> tensor<32x64xf32, #asctile.local<UB>> {
  // expected-error@below {{number of yield operands (2) must match number of results (1)}}
  %0 = asctile.cv_strategy <split_by_m> -> tensor<32x64xf32, #asctile.local<UB>> {
    asctile.yield %arg0, %arg0 : tensor<32x64xf32, #asctile.local<UB>>, tensor<32x64xf32, #asctile.local<UB>>
  }
  return %0 : tensor<32x64xf32, #asctile.local<UB>>
}

// -----

func.func @cv_strategy_yield_type_mismatch(%arg0: tensor<32x64xf32, #asctile.local<UB>>) -> tensor<32x64xf32, #asctile.local<L1>> {
  // expected-error@below {{yield operand #0 type 'tensor<32x64xf32, #asctile.local<UB>>' does not match result type 'tensor<32x64xf32, #asctile.local<L1>>'}}
  %0 = asctile.cv_strategy <split_by_m> -> tensor<32x64xf32, #asctile.local<L1>> {
    asctile.yield %arg0 : tensor<32x64xf32, #asctile.local<UB>>
  }
  return %0 : tensor<32x64xf32, #asctile.local<L1>>
}

// -----

func.func @cv_strategy_yield_rank_mismatch(%arg0: tensor<32xf32, #asctile.local<UB>>) -> tensor<1x32xf32, #asctile.local<UB>> {
  // expected-error@below {{yield operand #0 type 'tensor<32xf32, #asctile.local<UB>>' does not match result type 'tensor<1x32xf32, #asctile.local<UB>>'}}
  %0 = asctile.cv_strategy <split_by_m> -> tensor<1x32xf32, #asctile.local<UB>> {
    asctile.yield %arg0 : tensor<32xf32, #asctile.local<UB>>
  }
  return %0 : tensor<1x32xf32, #asctile.local<UB>>
}

// -----

func.func @arange_rank_not_one(%start: f32, %step: f32) -> tensor<2x4xf32, #asctile.local<UB>> {
  // expected-error@below {{of ranks 1}}
  %0 = asctile.arange %start, %step : tensor<2x4xf32, #asctile.local<UB>>
  return %0 : tensor<2x4xf32, #asctile.local<UB>>
}

// -----

func.func @arange_invalid_location(%start: f32, %step: f32) -> tensor<4xf32, #asctile.local<L1>> {
  // expected-error@below {{op result must be in UB}}
  %0 = asctile.arange %start, %step : tensor<4xf32, #asctile.local<L1>>
  return %0 : tensor<4xf32, #asctile.local<L1>>
}

// -----

func.func @arange_unsupported_dtype(%start: i8, %step: i8) -> tensor<4xi8, #asctile.local<UB>> {
  // expected-error@below {{must be local tensor of 16-bit signless integer or 32-bit signless integer or 64-bit signless integer or 16-bit float or 32-bit float values of ranks 1}}
  %0 = asctile.arange %start, %step : tensor<4xi8, #asctile.local<UB>>
  return %0 : tensor<4xi8, #asctile.local<UB>>
}

// -----

// expected-note@below {{prior use here}}
func.func @arange_start_step_type_mismatch(%start: f32, %step: i32) -> tensor<4xf32, #asctile.local<UB>> {
  // expected-error@below {{use of value '%step' expects different type than prior uses: 'f32' vs 'i32'}}
  %0 = asctile.arange %start, %step : tensor<4xf32, #asctile.local<UB>>
  return %0 : tensor<4xf32, #asctile.local<UB>>
}
