// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt %s -ascendc-dispatch-alloc -split-input-file | FileCheck %s --check-prefix=IR
// RUN: %if asctile-debug-only %{ asctile-opt %s -ascendc-dispatch-alloc -split-input-file -debug-only=ascendc-dispatch-alloc 2>&1 | FileCheck %s %}

// A vecin allocation distinguishes static storage, a TPipe queue and C310's
// buffer-only path even when LLVM was built without debug logging.

// CHECK: 'asc.static_alloc' is set to 1
// CHECK-NEXT: static tensor allocation is selected
// IR-LABEL: func.func @test_static_alloc_true(
// IR-NEXT: %{{[0-9]+}} = ascendc.local_tensor_v3 veccalc, 0, 64 : !ascendc.local_tensor<64xf32>
// IR-NEXT: return
module attributes {asc.static_alloc = true} {
  func.func @test_static_alloc_true() {
    %input = ascendc.local_tensor_auto vecin() input : <64xf32>
    return
  }
}

// -----

// CHECK: 'asc.static_alloc' is set to 0
// CHECK-NEXT: TPipe-backed tensor allocation is selected (alwaysBuf=0)
// IR-LABEL: func.func @test_static_alloc_false(
// IR: %[[PIPE:[0-9]+]] = ascendc.pipe
// IR-NEXT: %[[Q:[0-9]+]] = ascendc.queue : <vecin, 1>
// IR-NEXT: ascendc.pipe.init_queue %[[PIPE]], %[[Q]],
// IR-NEXT: %[[T:[0-9]+]] = ascendc.que_bind.alloc_tensor %[[Q]] : !ascendc.queue<vecin, 1>, !ascendc.local_tensor<64xf32>
// IR-NEXT: ascendc.que_bind.free_tensor %[[Q]], %[[T]]
// IR-NEXT: return
module attributes {asc.static_alloc = false} {
  func.func @test_static_alloc_false() {
    %input = ascendc.local_tensor_auto vecin() input : <64xf32>
    return
  }
}

// -----

// CHECK: 'asc.static_alloc' is not set
// CHECK-NEXT: TPipe-backed tensor allocation is selected (alwaysBuf=0)
// IR-LABEL: func.func @test_no_attr_non_c310(
// IR: %[[PIPE:[0-9]+]] = ascendc.pipe
// IR-NEXT: %[[Q:[0-9]+]] = ascendc.queue : <vecin, 1>
// IR-NEXT: ascendc.pipe.init_queue %[[PIPE]], %[[Q]],
// IR-NEXT: %[[T:[0-9]+]] = ascendc.que_bind.alloc_tensor %[[Q]] : !ascendc.queue<vecin, 1>, !ascendc.local_tensor<64xf32>
// IR-NEXT: ascendc.que_bind.free_tensor %[[Q]], %[[T]]
// IR-NEXT: return
module {
  func.func @test_no_attr_non_c310() {
    %input = ascendc.local_tensor_auto vecin() input : <64xf32>
    return
  }
}

// -----

// CHECK: 'asc.static_alloc' is not set
// CHECK-NEXT: static tensor allocation is selected
// IR-LABEL: func.func @test_c310_no_broadcast(
// IR-NEXT: %{{[0-9]+}} = ascendc.local_tensor_v3 veccalc, 0, 64 : !ascendc.local_tensor<64xf32>
// IR-NEXT: return
module attributes {asc.compilation_arch = "c310"} {
  func.func @test_c310_no_broadcast() {
    %input = ascendc.local_tensor_auto vecin() input : <64xf32>
    return
  }
}

// -----

// CHECK: 'asc.static_alloc' is not set
// CHECK-NEXT: TPipe-backed tensor allocation is selected (alwaysBuf=1)
// IR-LABEL: func.func @test_c310_with_broadcast(
// IR: %[[PIPE:[0-9]+]] = ascendc.pipe
// IR-NEXT: %[[BUF:[0-9]+]] = ascendc.tbuf : <vecin>
// IR-NEXT: ascendc.pipe.init_buffer %[[PIPE]], %[[BUF]],
// IR-NEXT: %{{[0-9]+}} = ascendc.tbuf.get_tensor %[[BUF]] : !ascendc.tbuf<vecin>, !ascendc.local_tensor<64xf32>
// IR-NEXT: ascendc.broadcast
// IR-NEXT: return
module attributes {asc.compilation_arch = "c310"} {
  func.func @test_c310_with_broadcast(%arg0: !ascendc.local_tensor<16x32xf32>, %arg1: !ascendc.local_tensor<16x1xf32>, %arg2: i32) {
    %input = ascendc.local_tensor_auto vecin() input : <64xf32>
    ascendc.broadcast %arg0, %arg1, %arg2, %arg2, %arg2, %arg2, %arg2, %arg2 {operandSegmentSizes = array<i32: 1, 1, 3, 3>} : !ascendc.local_tensor<16x32xf32>, !ascendc.local_tensor<16x1xf32>, i32, i32, i32, i32, i32, i32
    return
  }
}
