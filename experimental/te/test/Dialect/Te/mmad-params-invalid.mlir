// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// RUN: te-opt %s -split-input-file -verify-diagnostics

func.func @missing_runtime_fields(%m: i32) {
  // expected-error@+1 {{runtime parameters require m, n, k, unit flag, and accumulator init}}
  %p = te.make_mmad_params(%m) : (i32) -> !te.mmad_params
  return
}

// -----

func.func @invalid_static_dimension() {
  // expected-error@+1 {{matrix dimensions must be in [0, 4095]}}
  %p = te.make_mmad_params() {params = #te.mmad_params<m = 4096, n = 16, k = 16, unitFlag = 0, cmatrixInit = true>} : () -> !te.mmad_params
  return
}

// -----

func.func @extra_static_operands(%m: i32, %n: i32) {
  // expected-error@+1 {{static parameters accept at most one runtime accumulator-init operand}}
  %p = te.make_mmad_params(%m, %n) {params = #te.mmad_params<m = 16, n = 16, k = 16, unitFlag = 0, cmatrixInit = true>} : (i32, i32) -> !te.mmad_params
  return
}

// -----

func.func @invalid_unit_flag() {
  // expected-error@+1 {{unit flag must be 0, 2, or 3}}
  %p = te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 16, k = 16, unitFlag = 1, cmatrixInit = true>} : () -> !te.mmad_params
  return
}
