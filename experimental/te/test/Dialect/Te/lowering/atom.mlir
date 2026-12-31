// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -te-to-emitasc | FileCheck %s

// Atom-op lowering (Task 10): arch selects a bracket-free callee suffix; trait
// `<...>` template parameters become structured template_args.

// CHECK-LABEL: func.func @copy_datacopy
// CHECK: emitasc.call_opaque "PyAscTeDataCopyTraitGM2L1"()
// CHECK: emitasc.call_opaque "PyAscTeMakeCopyGM2L1"(%{{.*}})
func.func @copy_datacopy() -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>> {
  %c = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  return %c : !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
}

// CHECK-LABEL: func.func @copy_loaddata
// CHECK: emitasc.call_opaque "PyAscTeLoadDataTraitL12L0A" template_args [true]()
// CHECK: emitasc.call_opaque "PyAscTeMakeCopyL12L0A"(%{{.*}})
func.func @copy_loaddata() -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>> {
  %c = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  return %c : !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
}

// CHECK-LABEL: func.func @copy_fixpipe_gm
// CHECK: emitasc.call_opaque "PyAscTeFixpipeTraitL0C2GM" template_args [#emitc.opaque<"round_mode::hybrid">, true, true]()
// CHECK: emitasc.call_opaque "PyAscTeMakeCopyL0C2GM"(%{{.*}})
func.func @copy_fixpipe_gm() -> !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_DISABLE>> {
  %c = te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_DISABLE>>
  return %c : !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = true, dualDst = DUAL_DST_DISABLE>>
}

// CHECK-LABEL: func.func @copy_fixpipe_ub
// CHECK: emitasc.call_opaque "PyAscTeFixpipeTraitL0C2UB" template_args [#emitc.opaque<"round_mode::hybrid">, true, false, #emitc.opaque<"dual_dst_mode::split_m">]()
// CHECK: emitasc.call_opaque "PyAscTeMakeCopyL0C2UB"(%{{.*}})
func.func @copy_fixpipe_ub() -> !te.copy_atom<L0C2UB, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = false, dualDst = DUAL_DST_SPLIT_M>> {
  %c = te.make_copy() {arch = #te<copy_arch L0C2UB>, trait = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = false, dualDst = DUAL_DST_SPLIT_M>} : () -> !te.copy_atom<L0C2UB, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = false, dualDst = DUAL_DST_SPLIT_M>>
  return %c : !te.copy_atom<L0C2UB, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = true, enableChannelSplit = false, dualDst = DUAL_DST_SPLIT_M>>
}

// CHECK-LABEL: func.func @mmad_atom
// CHECK: emitasc.call_opaque "PyAscTeMmadTrait" template_args [0 : i32, false, false, true, #emitc.opaque<"mmad_type::normal">]()
// CHECK: emitasc.call_opaque "PyAscTeMakeMmad"(%{{.*}})
func.func @mmad_atom() -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>> {
  %m = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
  return %m : !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
}

// CHECK-LABEL: func.func @params
// CHECK: emitasc.call_opaque "PyAscTeMmadParams"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
// CHECK: emitasc.call_opaque "PyAscTeFixpipeParams"(%{{.*}}, %{{.*}})
func.func @params() -> (!te.mmad_params, !te.fixpipe_params) {
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 8, k = 32, unitFlag = 2, cmatrixInit = true>} : () -> !te.mmad_params
  %fp = te.make_fixpipe_params() {params = #te.fixpipe_params<unitFlag = 2, subBlockId = 7>} : () -> !te.fixpipe_params
  return %mp, %fp : !te.mmad_params, !te.fixpipe_params
}

// A dynamic cmatrixInit (an i32 runtime operand, e.g. `extui (k_iter == 0)`) is forwarded
// as the fifth PyAscTeMmadParams operand instead of the static placeholder in the attr.
// CHECK-LABEL: func.func @params_dynamic_cmatrix_init
// CHECK: %[[E:.*]] = arith.extui %arg0 : i1 to i32
// CHECK: emitasc.call_opaque "PyAscTeMmadParams"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[E]])
func.func @params_dynamic_cmatrix_init(%cond: i1) -> !te.mmad_params {
  %e = arith.extui %cond : i1 to i32
  %mp = te.make_mmad_params(%e) {params = #te.mmad_params<m = 128, n = 256, k = 64, unitFlag = 0, cmatrixInit = false>} : (i32) -> !te.mmad_params
  return %mp : !te.mmad_params
}

// CHECK-LABEL: func.func @with_params
// CHECK: emitasc.call_opaque "PyAscTeWith"(%{{.*}}, %{{.*}})
func.func @with_params() -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>> {
  %m = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 16, n = 16, k = 16, unitFlag = 0, cmatrixInit = false>} : () -> !te.mmad_params
  %wp = te.with_params(%m, %mp) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>, !te.mmad_params) -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
  return %wp : !te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>
}
