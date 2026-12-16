// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: ascir-opt -verify-diagnostics -split-input-file %s

func.func @vf_for_missing_iter_arg(%n: index, %init: f32) {
  // expected-error@+1 {{block must have an induction variable argument plus one argument per init value}}
  %0 = emitasc.vf_for %n, %init : index, f32 -> f32 {
  ^bb0(%iv: index):
    emitasc.yield %init : f32
  }
  return
}
