// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -split-input-file -verify-diagnostics -ascvf2-merge-into-transfer %s

func.func @reject_widening_without_read(%arg0: vector<64xf16>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  // expected-error@+1 {{widening cast requires an unpacking load or a producer with a matching register layout}}
  %0 = ascvf2.cast <noround> %arg0 : vector<64xf16> to vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

func.func @reject_narrowing_with_non_store_user(%arg0: memref<64xf32, 26>, %arg1: vector<64xf16>) -> vector<64xf16> attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f32
  %src = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf32, 26>, vector<64xf32>
  // expected-error@+1 {{narrowing cast requires packing stores or users with a matching register layout}}
  %narrow = ascvf2.cast <rint> %src : vector<64xf32> to vector<64xf16>
  %prod = arith.mulf %narrow, %arg1 : vector<64xf16>
  vector.transfer_write %prod, %arg0[%c0] {in_bounds = [true]} : vector<64xf16>, memref<64xf32, 26>
  return %prod : vector<64xf16>
}

// -----

func.func @reject_mixed_load_consumers(%arg0: memref<64xf16, 26>, %arg1: memref<64xf32, 26>, %arg2: memref<64xf16, 26>) attributes {ascvf2.vector_func} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.000000e+00 : f16
  // expected-error@+1 {{load has consumers with incompatible register layouts}}
  %src = vector.transfer_read %arg0[%c0], %pad {in_bounds = [true]} : memref<64xf16, 26>, vector<64xf16>
  %wide = ascvf2.cast <noround> %src : vector<64xf16> to vector<64xf32>
  vector.transfer_write %wide, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, 26>
  vector.transfer_write %src, %arg2[%c0] {in_bounds = [true]} : vector<64xf16>, memref<64xf16, 26>
  return
}
