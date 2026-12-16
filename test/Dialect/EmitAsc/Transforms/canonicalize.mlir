// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: ascir-opt -canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @fold_empty_body
// CHECK-NOT:     emitasc.vf_for
// CHECK:         return %arg1 : f32
func.func @fold_empty_body(%n: index, %init: f32) -> f32 {
  %0 = emitasc.vf_for %n, %init : index, f32 -> f32 {
  ^bb0(%iv: index, %arg: f32):
    emitasc.yield %arg : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @fold_zero_bound
// CHECK-NOT:     emitasc.vf_for
// CHECK:         return %arg0 : i32
func.func @fold_zero_bound(%init: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %0 = emitasc.vf_for %c0, %init : index, i32 -> i32 {
  ^bb0(%iv: index, %arg: i32):
    %1 = arith.addi %arg, %arg : i32
    emitasc.yield %1 : i32
  }
  return %0 : i32
}

// CHECK-LABEL: func.func @keep_nonempty
// CHECK:         emitasc.vf_for %arg0, %arg1 : index, i32 -> i32 {
// CHECK:         return %0 : i32
func.func @keep_nonempty(%n: index, %init: i32) -> i32 {
  %0 = emitasc.vf_for %n, %init : index, i32 -> i32 {
  ^bb0(%iv: index, %arg: i32):
    %1 = arith.addi %arg, %arg : i32
    emitasc.yield %1 : i32
  }
  return %0 : i32
}
