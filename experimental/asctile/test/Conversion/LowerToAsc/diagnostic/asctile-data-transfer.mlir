// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -asclower-asctile-data-transfer -split-input-file -verify-diagnostics %s

// A nonzero pad cannot overwrite the unused lanes of the last 32-byte block.
func.func @nonzero_pad_unaligned(%ptr: memref<*xf16, 22>) -> tensor<32x32xf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %m = arith.constant 5 : i32
  %k = arith.constant 24 : i32
  %pad = arith.constant 1.0 : f16
  %gm = asctile.tensor %ptr() : memref<*xf16, 22>, tensor<48x48xf16, #asctile.global>
  // expected-error@below {{non-zero pad_value for L1 load requires a statically known inner extent aligned to 16}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%zero, %zero], %pad, (%m, %k) : tensor<48x48xf16, #asctile.global>, tensor<32x32xf16, #asctile.local<L1>>
  return %tile : tensor<32x32xf16, #asctile.local<L1>>
}

// -----

// The requested 32 columns are aligned, but only 24 columns remain in GM.
func.func @nonzero_pad_clipped_by_offset(%ptr: memref<*xbf16, 22>) -> tensor<32x32xbf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %offset = arith.constant 24 : i32
  %size = arith.constant 32 : i32
  %pad = arith.constant 1.0 : bf16
  %gm = asctile.tensor %ptr() : memref<*xbf16, 22>, tensor<48x48xbf16, #asctile.global>
  // expected-error@below {{non-zero pad_value for L1 load requires a statically known inner extent aligned to 16}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%zero, %offset], %pad, (%size, %size) : tensor<48x48xbf16, #asctile.global>, tensor<32x32xbf16, #asctile.local<L1>>
  return %tile : tensor<32x32xbf16, #asctile.local<L1>>
}

// -----

// Transposing B still uses Nd2Nz, whose inner extent is the GM column count.
func.func @nonzero_pad_dynamic_columns(%ptr: memref<*xf32, 22>, %cols: i32) -> tensor<32x64xf32, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %rows = arith.constant 64 : i32
  %pad = arith.constant 1.0 : f32
  %gm = asctile.tensor %ptr() : memref<*xf32, 22>, tensor<64x32xf32, #asctile.global>
  // expected-error@below {{non-zero pad_value for L1 load requires a statically known inner extent aligned to 8}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%zero, %zero], %pad, (%rows, %cols) {asctile.transpose_b_l1} : tensor<64x32xf32, #asctile.global>, tensor<32x64xf32, #asctile.local<L1>>
  return %tile : tensor<32x64xf32, #asctile.local<L1>>
}

// -----

func.func @matrix_load_flat_gm(%ptr: memref<*xf16, 22>) -> tensor<16x16xf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %size = arith.constant 16 : i32
  %pad = arith.constant 0.0 : f16
  %gm = asctile.tensor %ptr() : memref<*xf16, 22>, tensor<256xf16, #asctile.global>
  // expected-error@below {{L1 matrix load requires a 2D tile, a 2D global tensor and two offsets}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%zero], %pad, (%size, %size) : tensor<256xf16, #asctile.global>, tensor<16x16xf16, #asctile.local<L1>>
  return %tile : tensor<16x16xf16, #asctile.local<L1>>
}

// -----

// Transposing A uses Dn2Nz. A runtime row offset can reduce the inner extent.
func.func @nonzero_pad_dynamic_row_offset(%ptr: memref<*xf16, 22>, %row: i32) -> tensor<32x64xf16, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %size = arith.constant 32 : i32
  %pad = arith.constant 1.0 : f16
  %gm = asctile.tensor %ptr() : memref<*xf16, 22>, tensor<64x32xf16, #asctile.global>
  // expected-error@below {{non-zero pad_value for L1 load requires a statically known inner extent aligned to 16}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%row, %zero], %pad, (%size, %size) {asctile.is_matrix_a, asctile.transpose_a_l1} : tensor<64x32xf16, #asctile.global>, tensor<32x64xf16, #asctile.local<L1>>
  return %tile : tensor<32x64xf16, #asctile.local<L1>>
}

// -----

func.func @matrix_load_unsupported_64bit(%ptr: memref<*xf64, 22>) -> tensor<16x16xf64, #asctile.local<L1>> {
  %zero = arith.constant 0 : i32
  %size = arith.constant 16 : i32
  %pad = arith.constant 0.0 : f64
  %gm = asctile.tensor %ptr() : memref<*xf64, 22>, tensor<16x16xf64, #asctile.global>
  // expected-error@below {{L1 matrix load only supports 8-bit, 16-bit and 32-bit element types}}
  // expected-error@below {{failed to legalize operation 'asctile.load'}}
  %tile = asctile.load %gm[%zero, %zero], %pad, (%size, %size) : tensor<16x16xf64, #asctile.global>, tensor<16x16xf64, #asctile.local<L1>>
  return %tile : tensor<16x16xf64, #asctile.local<L1>>
}
