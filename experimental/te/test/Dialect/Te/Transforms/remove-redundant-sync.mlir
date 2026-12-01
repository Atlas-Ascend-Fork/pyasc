// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-remove-redundant-sync | FileCheck %s

// CHECK-LABEL: func.func @full_fence_subsumes_waits
// CHECK-COUNT-1: emitasc.call_opaque "sync_pipe"
// CHECK-NOT: PyAscTeWaitToken
// CHECK: return
func.func @full_fence_subsumes_waits() {
  %all = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_ALL">}> : () -> !emitc.opaque<"pipe_t">
  %mte2 = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_MTE2">}> : () -> !emitc.opaque<"pipe_t">
  %c0 = arith.constant 0 : i32
  emitasc.call_opaque "PyAscTeWaitTokenMTE2"(%c0) : (i32) -> ()
  emitasc.call_opaque "sync_pipe"(%mte2) : (!emitc.opaque<"pipe_t">) -> ()
  emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  emitasc.call_opaque "PyAscTeWaitTokenV"(%c0) : (i32) -> ()
  return
}

// CHECK-LABEL: func.func @same_pipe_is_deduplicated
// CHECK-COUNT-1: emitasc.call_opaque "sync_pipe"
// CHECK: return
func.func @same_pipe_is_deduplicated() {
  %mte2 = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_MTE2">}> : () -> !emitc.opaque<"pipe_t">
  emitasc.call_opaque "sync_pipe"(%mte2) : (!emitc.opaque<"pipe_t">) -> ()
  emitasc.call_opaque "sync_pipe"(%mte2) : (!emitc.opaque<"pipe_t">) -> ()
  return
}

// CHECK-LABEL: func.func @different_pipes_are_preserved
// CHECK-COUNT-2: emitasc.call_opaque "sync_pipe"
// CHECK: return
func.func @different_pipes_are_preserved() {
  %mte2 = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_MTE2">}> : () -> !emitc.opaque<"pipe_t">
  %v = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_V">}> : () -> !emitc.opaque<"pipe_t">
  emitasc.call_opaque "sync_pipe"(%mte2) : (!emitc.opaque<"pipe_t">) -> ()
  emitasc.call_opaque "sync_pipe"(%v) : (!emitc.opaque<"pipe_t">) -> ()
  return
}

// CHECK-LABEL: func.func @real_work_blocks_coalescing
// CHECK: emitasc.call_opaque "sync_pipe"
// CHECK: emitasc.call_opaque "copy"
// CHECK-COUNT-1: emitasc.call_opaque "sync_pipe"
// CHECK-NOT: emitasc.call_opaque "sync_pipe"
// CHECK: return
func.func @real_work_blocks_coalescing() {
  %all = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_ALL">}> : () -> !emitc.opaque<"pipe_t">
  %c0 = arith.constant 0 : i32
  emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  emitasc.call_opaque "copy"(%c0) : (i32) -> ()
  emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  return
}

// CHECK-LABEL: func.func @constructor_blocks_coalescing
// CHECK: emitasc.call_opaque "sync_pipe"
// CHECK: emitasc.call_opaque "make_shape"
// CHECK-COUNT-1: emitasc.call_opaque "sync_pipe"
// CHECK-NOT: emitasc.call_opaque "sync_pipe"
// CHECK: return
func.func @constructor_blocks_coalescing() {
  %all = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_ALL">}> : () -> !emitc.opaque<"pipe_t">
  %c16 = arith.constant 16 : i32
  emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  %shape = emitasc.call_opaque "make_shape"(%c16) : (i32) -> i32
  emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  return
}

// CHECK-LABEL: func.func @each_region_is_independent
// CHECK-COUNT-2: emitasc.call_opaque "sync_pipe"
// CHECK: return
func.func @each_region_is_independent() {
  %all = "emitc.constant"() <{value = #emitc.opaque<"pipe_t::PIPE_ALL">}> : () -> !emitc.opaque<"pipe_t">
  %true = arith.constant true
  scf.if %true {
    emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  }
  scf.if %true {
    emitasc.call_opaque "sync_pipe"(%all) : (!emitc.opaque<"pipe_t">) -> ()
  }
  return
}
