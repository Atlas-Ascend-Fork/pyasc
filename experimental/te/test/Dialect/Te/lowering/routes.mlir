// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc | FileCheck %s
// RUN: te-opt %s -te-to-emitasc=target=3510 | FileCheck %s

// One atom per row of the copy / mmad route table
// (include/ascir/Dialect/Te/IR/TeRoutes.td). The callee names and the
// template-argument lists below are produced entirely from that table -- the
// lowering never inspects the arch -- so this file is what catches a row whose
// trait kind or trait_args list is wrong.

#datacopy = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
#load = #te.copy_trait<kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
#load_t = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
#fix_gm = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = true, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>
#fix_ub = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = true, dualDst = DUAL_DST_SPLIT_N>
#mmad_normal = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>
#mmad_mx = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = MX>

// -- DataCopy rows: no trait template args ------------------------------------

// CHECK-LABEL: func.func @data_copy_rows
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitGM2L1"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyGM2L1"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitL12UB"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12UB"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitL12FB"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12FB"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitL12BT"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12BT"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitGM2UB"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyGM2UB"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitUB2L1"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyUB2L1"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitUB2GM"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyUB2GM"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeDataCopyTraitUB2UB"()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyUB2UB"(%{{.*}})
func.func @data_copy_rows() -> (!te.copy_atom<GM2L1, #datacopy>, !te.copy_atom<L12UB, #datacopy>, !te.copy_atom<L12FB, #datacopy>, !te.copy_atom<L12BT, #datacopy>, !te.copy_atom<GM2UB, #datacopy>, !te.copy_atom<UB2L1, #datacopy>, !te.copy_atom<UB2GM, #datacopy>, !te.copy_atom<UB2UB, #datacopy>) {
  %0 = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #datacopy} : () -> !te.copy_atom<GM2L1, #datacopy>
  %1 = te.make_copy() {arch = #te<copy_arch L12UB>, trait = #datacopy} : () -> !te.copy_atom<L12UB, #datacopy>
  %2 = te.make_copy() {arch = #te<copy_arch L12FB>, trait = #datacopy} : () -> !te.copy_atom<L12FB, #datacopy>
  %3 = te.make_copy() {arch = #te<copy_arch L12BT>, trait = #datacopy} : () -> !te.copy_atom<L12BT, #datacopy>
  %4 = te.make_copy() {arch = #te<copy_arch GM2UB>, trait = #datacopy} : () -> !te.copy_atom<GM2UB, #datacopy>
  %5 = te.make_copy() {arch = #te<copy_arch UB2L1>, trait = #datacopy} : () -> !te.copy_atom<UB2L1, #datacopy>
  %6 = te.make_copy() {arch = #te<copy_arch UB2GM>, trait = #datacopy} : () -> !te.copy_atom<UB2GM, #datacopy>
  %7 = te.make_copy() {arch = #te<copy_arch UB2UB>, trait = #datacopy} : () -> !te.copy_atom<UB2UB, #datacopy>
  return %0, %1, %2, %3, %4, %5, %6, %7 : !te.copy_atom<GM2L1, #datacopy>, !te.copy_atom<L12UB, #datacopy>, !te.copy_atom<L12FB, #datacopy>, !te.copy_atom<L12BT, #datacopy>, !te.copy_atom<GM2UB, #datacopy>, !te.copy_atom<UB2L1, #datacopy>, !te.copy_atom<UB2GM, #datacopy>, !te.copy_atom<UB2UB, #datacopy>
}

// -- LoadData rows: trait_args = [transposed] ---------------------------------

// CHECK-LABEL: func.func @load_data_rows
// CHECK-DAG: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0A" template_args [true]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12L0A"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0B" template_args [false]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12L0B"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0ScaleA" template_args [false]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12L0ScaleA"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0ScaleB" template_args [false]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL12L0ScaleB"(%{{.*}})
func.func @load_data_rows() -> (!te.copy_atom<L12L0A, #load_t>, !te.copy_atom<L12L0B, #load>, !te.copy_atom<L12L0ScaleA, #load>, !te.copy_atom<L12L0ScaleB, #load>) {
  %0 = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #load_t} : () -> !te.copy_atom<L12L0A, #load_t>
  %1 = te.make_copy() {arch = #te<copy_arch L12L0B>, trait = #load} : () -> !te.copy_atom<L12L0B, #load>
  %2 = te.make_copy() {arch = #te<copy_arch L12L0ScaleA>, trait = #load} : () -> !te.copy_atom<L12L0ScaleA, #load>
  %3 = te.make_copy() {arch = #te<copy_arch L12L0ScaleB>, trait = #load} : () -> !te.copy_atom<L12L0ScaleB, #load>
  return %0, %1, %2, %3 : !te.copy_atom<L12L0A, #load_t>, !te.copy_atom<L12L0B, #load>, !te.copy_atom<L12L0ScaleA, #load>, !te.copy_atom<L12L0ScaleB, #load>
}

// -- Fixpipe rows: L0C2UB carries the extra dualDst template arg ---------------

// CHECK-LABEL: func.func @fixpipe_rows
// CHECK-DAG: emitasc.call_opaque "PyAscTeFixpipeTraitL0C2GM" template_args [#emitc.opaque<"round_mode::default_round">, true, false]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL0C2GM"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeFixpipeTraitL0C2L1" template_args [#emitc.opaque<"round_mode::default_round">, true, false]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL0C2L1"(%{{.*}})
// CHECK-DAG: emitasc.call_opaque "PyAscTeFixpipeTraitL0C2UB" template_args [#emitc.opaque<"round_mode::default_round">, false, true, #emitc.opaque<"dual_dst_mode::split_n">]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeCopyL0C2UB"(%{{.*}})
func.func @fixpipe_rows() -> (!te.copy_atom<L0C2GM, #fix_gm>, !te.copy_atom<L0C2L1, #fix_gm>, !te.copy_atom<L0C2UB, #fix_ub>) {
  %0 = te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #fix_gm} : () -> !te.copy_atom<L0C2GM, #fix_gm>
  %1 = te.make_copy() {arch = #te<copy_arch L0C2L1>, trait = #fix_gm} : () -> !te.copy_atom<L0C2L1, #fix_gm>
  %2 = te.make_copy() {arch = #te<copy_arch L0C2UB>, trait = #fix_ub} : () -> !te.copy_atom<L0C2UB, #fix_ub>
  return %0, %1, %2 : !te.copy_atom<L0C2GM, #fix_gm>, !te.copy_atom<L0C2L1, #fix_gm>, !te.copy_atom<L0C2UB, #fix_ub>
}

// -- Mmad rows ----------------------------------------------------------------

// CHECK-LABEL: func.func @mmad_rows
// CHECK-DAG: emitasc.call_opaque "PyAscTeMmadTrait" template_args [0 : i32, false, false, true, #emitc.opaque<"mmad_type::normal">]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMmadTrait" template_args [0 : i32, false, false, true, #emitc.opaque<"mmad_type::mx">]()
// CHECK-DAG: emitasc.call_opaque "PyAscTeMakeMmad"(%{{.*}})
func.func @mmad_rows() -> (!te.mma_atom<#mmad_normal>, !te.mma_atom<#mmad_mx>) {
  %0 = te.make_mmad() {trait = #mmad_normal} : () -> !te.mma_atom<#mmad_normal>
  %1 = te.make_mmad() {trait = #mmad_mx} : () -> !te.mma_atom<#mmad_mx>
  return %0, %1 : !te.mma_atom<#mmad_normal>, !te.mma_atom<#mmad_mx>
}
