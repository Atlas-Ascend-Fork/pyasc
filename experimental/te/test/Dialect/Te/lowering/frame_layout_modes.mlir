// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Both frame-layout lowering modes materialize the result type; they differ only
// in the emitted call_opaque (concrete make_layout vs make_frame_layout + targs).

// RUN: te-opt %s -te-to-emitasc | FileCheck %s --check-prefix=MATERIALIZE
// RUN: te-opt %s -te-to-emitasc=materialize-layout=false | FileCheck %s --check-prefix=FRAME

// materialize-layout=true (default): emit make_shape/make_stride + make_layout.
// MATERIALIZE: emitasc.call_opaque "make_shape"(%{{.*}}, %{{.*}})
// MATERIALIZE: emitasc.call_opaque "make_stride"(%{{.*}}, %{{.*}})
// MATERIALIZE: emitasc.call_opaque "make_layout"(%{{.*}}, %{{.*}})
// MATERIALIZE-NOT: make_frame_layout

// materialize-layout=false: emit make_frame_layout with structured template_args;
// the result type is still materialized (concrete shape/stride leaves).
// FRAME: emitasc.call_opaque "make_frame_layout" template_args [#emitc.opaque<"nz_layout_ptn">, #emitc.opaque<"layout_trait<half, Std::Int<16>>">](%{{.*}}, %{{.*}})
// FRAME-SAME: #te.int<16, 32, true>
// FRAME-NOT: emitasc.call_opaque "make_layout"
func.func @nz() {
  %m = arith.constant 64 : i32
  %n = arith.constant 64 : i32
  %l = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p = te.make_local_pointer() {engine = #te<address_space L0A>, elem_type = f16} : () -> !te.ptr<L0A, f16>
  %t = te.make_tensor(%p, %l) : (!te.ptr<L0A, f16>, !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  te.set_l2_cache_hint(%t) {mode = #te<cache_mode NORMAL>} : (!te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  return
}
