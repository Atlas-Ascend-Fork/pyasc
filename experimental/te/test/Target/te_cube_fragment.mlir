// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// REQUIRES: te

// Task 16: a single-tile cube matmul (M=128,K=64,N=256) written entirely in the
// structured te dialect, mirroring the cube section of
// examples/tensor_api/06_matmul_tensor_api (and _single_core_matmul in
// experimental/te_mlir/test_upstream_bindings.py). GM pointers come from the kernel's
// __gm__ args; on-chip tensors from local pointers; the chain is
// GM2L1 -> L12L0A/L12L0B -> mmad(with params) -> L0C2GM. Driven through
// -te-to-emitasc + te-translate by python/test/unit/te_mlir/test_te_e2e_cube.py.
//
// This file is the lowering/translate fixture; it is exercised by the e2e python
// test (lit only parses/lowers it here as a smoke check that it stays valid te IR).

// RUN: te-opt %s -te-to-emitasc=materialize-layout=false | te-translate -mlir-to-ascendc | FileCheck %s

// CHECK: __aicore__ void cube_te_kernel(__gm__ half* {{.*}}, __gm__ half* {{.*}}, __gm__ half* {{.*}})
// The structured callee<...>(operands) spellings are emitted in SSA order, but we
// only assert their presence (order-independent) via CHECK-DAG. All constructor /
// action callees are the snake-case asc::te Tensor API; sync/init is the C API.
// CHECK-DAG: make_mem_ptr({{.*}})
// CHECK-DAG: make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>
// CHECK-DAG: make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>
// CHECK-DAG: make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>
// CHECK-DAG: make_mem_ptr<location::l0a, half>({{.*}})
// CHECK-DAG: PyAscTeLoadDataTraitL12L0A<true>()
// CHECK-DAG: PyAscTeMakeCopyL12L0A({{.*}})
// CHECK-DAG: PyAscTeLoadDataTraitL12L0B<false>()
// CHECK-DAG: PyAscTeMmadTrait<0, true, false, false, mmad_type::normal>()
// CHECK-DAG: PyAscTeWith({{.*}}, {{.*}})
// CHECK-DAG: PyAscTeFixpipeTraitL0C2GM<round_mode::default_round, false, false>()
// CHECK-DAG: PyAscTeMakeCopyL0C2GM({{.*}})
// CHECK-DAG: mmad({{.*}}, {{.*}}, {{.*}}, {{.*}})
// CHECK-DAG: copy({{.*}}, {{.*}}, {{.*}})
func.func @cube_te_kernel(%a: memref<?xf16, 22>, %b: memref<?xf16, 22>, %c: memref<?xf16, 22>)
    attributes {ascendc.aicore, ascendc.global} {
  %m = arith.constant 128 : i32
  %k = arith.constant 64 : i32
  %n = arith.constant 256 : i32
  %z = arith.constant 0 : i32
  %offb = arith.constant 16384 : i32

  // GM A (ND M x K)
  %la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pa = te.make_pointer(%a) {engine = #te<address_space GM>, elem_type = f16} : (memref<?xf16, 22>) -> !te.ptr<GM, f16>
  %ga = te.make_tensor(%pa, %la) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // GM B (ND K x N)
  %lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pb = te.make_pointer(%b) {engine = #te<address_space GM>, elem_type = f16} : (memref<?xf16, 22>) -> !te.ptr<GM, f16>
  %gb = te.make_tensor(%pb, %lb) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // GM C (ND M x N)
  %lc = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pc = te.make_pointer(%c) {engine = #te<address_space GM>, elem_type = f16} : (memref<?xf16, 22>) -> !te.ptr<GM, f16>
  %gc = te.make_tensor(%pc, %lc) : (!te.ptr<GM, f16>, !te.layout<<ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L1 A (NZ M x K)
  %l1la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p1a = te.make_local_pointer(%z) {engine = #te<address_space L1>, elem_type = f16} : (i32) -> !te.ptr<L1, f16>
  %l1a = te.make_tensor(%p1a, %l1la) : (!te.ptr<L1, f16>, !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L1 B (NZ K x N)
  %l1lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p1b = te.make_local_pointer(%offb) {engine = #te<address_space L1>, elem_type = f16} : (i32) -> !te.ptr<L1, f16>
  %l1b = te.make_tensor(%p1b, %l1lb) : (!te.ptr<L1, f16>, !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0A (NZ M x K)
  %l0la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0a = te.make_local_pointer(%z) {engine = #te<address_space L0A>, elem_type = f16} : (i32) -> !te.ptr<L0A, f16>
  %l0a = te.make_tensor(%p0a, %l0la) : (!te.ptr<L0A, f16>, !te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0B (ZN K x N)
  %l0lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = f16, c0 = 16>} : (i32, i32) -> !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0b = te.make_local_pointer(%z) {engine = #te<address_space L0B>, elem_type = f16} : (i32) -> !te.ptr<L0B, f16>
  %l0b = te.make_tensor(%p0b, %l0lb) : (!te.ptr<L0B, f16>, !te.layout<<ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0C (L0C M x N, f32 accumulator)
  %l0lc = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern L0C>, trait = #te.layout_trait<dtype = none, c0 = 16>} : (i32, i32) -> !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0c = te.make_local_pointer(%z) {engine = #te<address_space L0C>, elem_type = f32} : (i32) -> !te.ptr<L0C, f32>
  %l0c = te.make_tensor(%p0c, %l0lc) : (!te.ptr<L0C, f32>, !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // copy GM -> L1 (DataCopy)
  %cgl = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%cgl, %l1a, %ga) : (!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  te.copy(%cgl, %l1b, %gb) : (!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // copy L1 -> L0A (LoadData, transposed) and L1 -> L0B (LoadData)
  %cla = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%cla, %l0a, %l1a) : (!te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  %clb = te.make_copy() {arch = #te<copy_arch L12L0B>, trait = #te.copy_trait<kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0B, <kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%clb, %l0b, %l1b) : (!te.copy_atom<L12L0B, <kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L1, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // mmad: C = A * B (atom carries explicit trait + runtime params)
  %mma = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 128, n = 256, k = 64, unitFlag = 0, cmatrixInit = true>} : () -> !te.mmad_params
  %mma2 = te.with_params(%mma, %mp) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>, !te.mmad_params) -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
  te.mmad(%mma2, %l0c, %l0a, %l0b) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>, !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L0A, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f16, L0B, <ZN, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // copy L0C -> GM (fixpipe writeback)
  %ccg = te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%ccg, %gc, %l0c) : (!te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<f16, GM, <ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  return
}
