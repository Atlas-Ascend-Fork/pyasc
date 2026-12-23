// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt -split-input-file -verify-diagnostics -ascvf2-lower-to-reg %s

func.func @reject_passthru_cast(%arg0: vector<64xf16>, %arg1: vector<64xf32>, %arg2: vector<64xi1>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  // expected-error@+2 {{cast with a passthru value is not implemented by the register lowering}}
  // expected-error@+1 {{failed to legalize operation 'vector.mask'}}
  %0 = vector.mask %arg2, %arg1 { ascvf2.cast <noround> %arg0 : vector<64xf16> to vector<64xf32> } : vector<64xi1> -> vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

func.func @reject_unsupported_pair(%arg0: vector<64xf32>) -> vector<64xf64> attributes {ascvf2.vector_func} {
  // expected-error@+2 {{unsupported cast from 'f32' to 'f64'}}
  // expected-error@+1 {{failed to legalize operation 'ascvf2.cast'}}
  %0 = ascvf2.cast <noround> %arg0 : vector<64xf32> to vector<64xf64>
  return %0 : vector<64xf64>
}

// -----

func.func @reject_unsupported_round_mode(%arg0: vector<64xf16>) -> vector<64xf32> attributes {ascvf2.vector_func} {
  // expected-error@+2 {{round_mode rint is not supported for cast from 'f16' to 'f32'}}
  // expected-error@+1 {{failed to legalize operation 'ascvf2.cast'}}
  %0 = ascvf2.cast <rint> %arg0 : vector<64xf16> to vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

func.func @reject_masked_rank_two_cast(%arg0: vector<2x4xf16>, %arg1: vector<2x4xi1>) -> vector<2x4xf32> attributes {ascvf2.vector_func} {
  // expected-error@+1 {{failed to legalize operation 'vector.mask'}}
  %0 = vector.mask %arg1 { ascvf2.cast <noround> %arg0 : vector<2x4xf16> to vector<2x4xf32> } : vector<2x4xi1> -> vector<2x4xf32>
  return %0 : vector<2x4xf32>
}
