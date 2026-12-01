// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// REQUIRES: te

// RUN: te-translate -mlir-to-ascendc %s | FileCheck %s

// Task 15: translate the te->emitasc lowering output into AscendC C++,
// materialize-layout=false form so te results stay template_args-bearing.
// The emitted callee<...>(operands) is equivalent to the jit.py/layout.py
// helper path: snake-case asc::te constructors/actions with pattern +
// layout_trait, location + dtype, the LoadData/Mmad trait template params, and
// te result types deduced as `auto`.
//
// The template arguments here are the **normalized** spelling the pass emits -
// #emitc.opaque<"nd_layout_ptn">, not the structured #te<layout_pattern ND>.
// normalizeTemplateArgs turns one into the other, and the translator only
// accepts the second, so hand-writing the structured form makes this fixture
// untranslatable even though it looks like pass output. te_cube_fragment.mlir
// and te_hif8.mlir cover the pass-to-translator path end to end; this one pins
// the translator alone, which is why it is fed post-pass IR.

// CHECK-LABEL: void cube() {
// te result types print as `auto` (Task 7), make_frame_layout carries the
// pattern + trait template args (Task 5/6).
// CHECK: auto {{.*}} = make_frame_layout<nd_layout_ptn, layout_trait<half, Std::Int<16>>>({{.*}}, {{.*}});
// No template_args -> plain callee path unchanged (no `<...>`).
// CHECK: auto {{.*}} = make_mem_ptr({{.*}});
// CHECK: auto {{.*}} = make_tensor({{.*}}, {{.*}});
// CHECK: auto {{.*}} = make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>({{.*}}, {{.*}});
// Local pointer: location::<engine> + dtype template args.
// CHECK: auto {{.*}} = make_mem_ptr<location::l0a, half>({{.*}});
// CHECK: auto {{.*}} = make_tensor({{.*}}, {{.*}});
// LoadData trait: i1 transposed -> true.
// CHECK: auto {{.*}} = PyAscTeLoadDataTraitL12L0A<true>();
// CHECK: auto {{.*}} = PyAscTeMakeCopyL12L0A({{.*}});
// CHECK: copy({{.*}}, {{.*}}, {{.*}});
// Mmad trait: i32 fm_offset + 3x i1 + scoped mmad_type::normal.
// CHECK: auto {{.*}} = PyAscTeMmadTrait<0, true, false, false, mmad_type::normal>();
// CHECK: auto {{.*}} = PyAscTeMakeMmad({{.*}});
// CHECK: mmad({{.*}}, {{.*}}, {{.*}}, {{.*}});
module {
  func.func @cube() {
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = emitasc.call_opaque "make_frame_layout" template_args [#emitc.opaque<"nd_layout_ptn">, #emitc.opaque<"layout_trait<half, Std::Int<16>>">](%c64_i32, %c64_i32) : (i32, i32) -> !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<0, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>]>>>
    %1 = emitasc.call_opaque "make_mem_ptr"(%c0_i32) : (i32) -> !te.ptr<GM, f16>
    %2 = emitasc.call_opaque "make_tensor"(%1, %0) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = none, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<0, 32, true>>, #te.int_tuple<#te.int<64, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<0, 32, true>>, #te.int_tuple<#te.int<1, 32, true>>]>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    %3 = emitasc.call_opaque "make_frame_layout" template_args [#emitc.opaque<"nz_layout_ptn">, #emitc.opaque<"layout_trait<half, Std::Int<16>>">](%c64_i32, %c64_i32) : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>]>>>
    %4 = emitasc.call_opaque "make_mem_ptr" template_args [#emitc.opaque<"location::l0a">, f16](%c0_i32) : (i32) -> !te.ptr<L0A, f16>
    %5 = emitasc.call_opaque "make_tensor"(%4, %3) : (!te.ptr<L0A, f16>, !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<4, 32, true>>]>]> : <[#te.int_tuple<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<256, 32, true>>]>, #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>, #te.int_tuple<#te.int<1024, 32, true>>]>]>>>) -> !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
    %6 = emitasc.call_opaque "PyAscTeLoadDataTraitL12L0A" template_args [true]() : () -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
    %7 = emitasc.call_opaque "PyAscTeMakeCopyL12L0A"(%6) : (!te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>) -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
    emitasc.call_opaque "copy"(%7, %5, %2) : (!te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
    %8 = emitasc.call_opaque "PyAscTeMmadTrait" template_args [0 : i32, true, false, false, #emitc.opaque<"mmad_type::normal">]() : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
    %9 = emitasc.call_opaque "PyAscTeMakeMmad"(%8) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>) -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
    emitasc.call_opaque "mmad"(%9, %5, %5, %5) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
    return
  }
}
