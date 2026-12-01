// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// REQUIRES: te

// Huawei HiFloat8 (!te.hif8) end to end: a single-tile cube matmul whose A/B
// operands are hif8 (GM -> L1 -> L0A/L0B), accumulating into f32 on L0C, then
// quantized back to hif8 on GM by the fixpipe (the F322HIF8 quant pair, which
// is also the only RoundMode::HYBRID-legal pair). The dialect element type is
// emitted as the AscendC hifloat8_t spelling everywhere — never an OCP fp8
// look-alike.

// RUN: te-opt %s -te-to-emitasc=materialize-layout=false | te-translate -mlir-to-ascendc | FileCheck %s
// RUN: not ascir-translate -mlir-to-ascendc %s 2>&1 | FileCheck %s --check-prefix=CORE
// CORE: error: {{.*}}te

// CHECK: __aicore__ void hif8_te_kernel(__gm__ hifloat8_t* {{.*}}, __gm__ hifloat8_t* {{.*}}, __gm__ hifloat8_t* {{.*}})
// CHECK-DAG: make_mem_ptr({{.*}})
// CHECK-DAG: make_frame_layout<nz_layout_ptn, layout_trait<hifloat8_t, Std::Int<32>>>
// CHECK-DAG: make_frame_layout<zn_layout_ptn, layout_trait<hifloat8_t, Std::Int<32>>>
// CHECK-DAG: make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>
// CHECK-DAG: make_mem_ptr<location::l0a, hifloat8_t>({{.*}})
// CHECK-DAG: make_mem_ptr<location::l0b, hifloat8_t>({{.*}})
// CHECK-DAG: make_mem_ptr<location::l0c, float>({{.*}})
// CHECK-DAG: PyAscTeLoadDataTraitL12L0A<true>()
// CHECK-DAG: PyAscTeLoadDataTraitL12L0B<false>()
// CHECK-DAG: PyAscTeMmadTrait<0, true, false, false, mmad_type::normal>()
// CHECK-DAG: mmad({{.*}}, {{.*}}, {{.*}}, {{.*}})
// The quant writeback: HYBRID round mode, and the f32 quant tensor is forwarded
// as the trailing Copy(atom, dst, src, quant) operand.
// CHECK-DAG: PyAscTeFixpipeTraitL0C2GM<round_mode::hybrid, false, false>()
// CHECK-DAG: copy({{.*}}, {{.*}}, {{.*}}, {{.*}})
// No OCP fp8 spelling may leak into an hif8 kernel.
// CHECK-NOT: fp8_e4m3fn_t
// CHECK-NOT: fp8_e5m2_t
func.func @hif8_te_kernel(%a: memref<?x!te.hif8, 22>, %b: memref<?x!te.hif8, 22>, %c: memref<?x!te.hif8, 22>)
attributes {ascendc.aicore, ascendc.global} {
  %m = arith.constant 128 : i32
  %k = arith.constant 64 : i32
  %n = arith.constant 256 : i32
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %offb = arith.constant 16384 : i32
  %offq = arith.constant 131072 : i32

  // GM A (ND M x K, hif8)
  %la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pa = te.make_pointer(%a) {engine = #te<address_space GM>, elem_type = !te.hif8} : (memref<?x!te.hif8, 22>) -> !te.ptr<GM, !te.hif8>
  %ga = te.make_tensor(%pa, %la) : (!te.ptr<GM, !te.hif8>, !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // GM B (ND K x N, hif8)
  %lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pb = te.make_pointer(%b) {engine = #te<address_space GM>, elem_type = !te.hif8} : (memref<?x!te.hif8, 22>) -> !te.ptr<GM, !te.hif8>
  %gb = te.make_tensor(%pb, %lb) : (!te.ptr<GM, !te.hif8>, !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // GM C (ND M x N, hif8 — quant target)
  %lc = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %pc = te.make_pointer(%c) {engine = #te<address_space GM>, elem_type = !te.hif8} : (memref<?x!te.hif8, 22>) -> !te.ptr<GM, !te.hif8>
  %gc = te.make_tensor(%pc, %lc) : (!te.ptr<GM, !te.hif8>, !te.layout<<ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L1 A (NZ M x K, hif8)
  %l1la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p1a = te.make_local_pointer(%z) {engine = #te<address_space L1>, elem_type = !te.hif8} : (i32) -> !te.ptr<L1, !te.hif8>
  %l1a = te.make_tensor(%p1a, %l1la) : (!te.ptr<L1, !te.hif8>, !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L1 B (NZ K x N, hif8)
  %l1lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p1b = te.make_local_pointer(%offb) {engine = #te<address_space L1>, elem_type = !te.hif8} : (i32) -> !te.ptr<L1, !te.hif8>
  %l1b = te.make_tensor(%p1b, %l1lb) : (!te.ptr<L1, !te.hif8>, !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0A (NZ M x K, hif8)
  %l0la = te.make_frame_layout(%m, %k) {pattern = #te<layout_pattern NZ>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0a = te.make_local_pointer(%z) {engine = #te<address_space L0A>, elem_type = !te.hif8} : (i32) -> !te.ptr<L0A, !te.hif8>
  %l0a = te.make_tensor(%p0a, %l0la) : (!te.ptr<L0A, !te.hif8>, !te.layout<<NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, L0A, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0B (ZN K x N, hif8)
  %l0lb = te.make_frame_layout(%k, %n) {pattern = #te<layout_pattern ZN>, trait = #te.layout_trait<dtype = !te.hif8, c0 = 32>} : (i32, i32) -> !te.layout<<ZN, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0b = te.make_local_pointer(%z) {engine = #te<address_space L0B>, elem_type = !te.hif8} : (i32) -> !te.ptr<L0B, !te.hif8>
  %l0b = te.make_tensor(%p0b, %l0lb) : (!te.ptr<L0B, !te.hif8>, !te.layout<<ZN, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<!te.hif8, L0B, <ZN, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L0C (L0C M x N, f32 accumulator)
  %l0lc = te.make_frame_layout(%m, %n) {pattern = #te<layout_pattern L0C>, trait = #te.layout_trait<dtype = none, c0 = 16>} : (i32, i32) -> !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p0c = te.make_local_pointer(%z) {engine = #te<address_space L0C>, elem_type = f32} : (i32) -> !te.ptr<L0C, f32>
  %l0c = te.make_tensor(%p0c, %l0lc) : (!te.ptr<L0C, f32>, !te.layout<<L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // L1 quant scale (ND 1 x N, f32)
  %l1lq = te.make_frame_layout(%one, %n) {pattern = #te<layout_pattern ND>, trait = #te.layout_trait<dtype = f32, c0 = 8>} : (i32, i32) -> !te.layout<<ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>
  %p1q = te.make_local_pointer(%offq) {engine = #te<address_space L1>, elem_type = f32} : (i32) -> !te.ptr<L1, f32>
  %q = te.make_tensor(%p1q, %l1lq) : (!te.ptr<L1, f32>, !te.layout<<ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> !te.tensor<f32, L1, <ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>

  // copy GM -> L1 (DataCopy, same-type hif8 rows)
  %cgl = te.make_copy() {arch = #te<copy_arch GM2L1>, trait = #te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%cgl, %l1a, %ga) : (!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  te.copy(%cgl, %l1b, %gb) : (!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // copy L1 -> L0A (LoadData, transposed) and L1 -> L0B (LoadData)
  %cla = te.make_copy() {arch = #te<copy_arch L12L0A>, trait = #te.copy_trait<kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%cla, %l0a, %l1a) : (!te.copy_atom<L12L0A, <kind = LoadData, transposed = true, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<!te.hif8, L0A, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  %clb = te.make_copy() {arch = #te<copy_arch L12L0B>, trait = #te.copy_trait<kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L12L0B, <kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%clb, %l0b, %l1b) : (!te.copy_atom<L12L0B, <kind = LoadData, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<!te.hif8, L0B, <ZN, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, L1, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // mmad: C(f32) = A(hif8) * B(hif8)
  %mma = te.make_mmad() {trait = #te.mmad_trait<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>} : () -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
  %mp = te.make_mmad_params() {params = #te.mmad_params<m = 128, n = 256, k = 64, unitFlag = 0, cmatrixInit = true>} : () -> !te.mmad_params
  %mma2 = te.with_params(%mma, %mp) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>, !te.mmad_params) -> !te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>
  te.mmad(%mma2, %l0c, %l0a, %l0b) : (!te.mma_atom<<fmOffset = 0, kDirectionAlign = true, cmatrixSource = false, disableGemv = false, mmadType = NORMAL>>, !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, L0A, <NZ, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<!te.hif8, L0B, <ZN, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()

  // copy L0C -> GM (fixpipe quant f32 -> hif8, HYBRID round mode, quant tensor)
  %ccg = te.make_copy() {arch = #te<copy_arch L0C2GM>, trait = #te.copy_trait<kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>} : () -> !te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>
  te.copy(%ccg, %gc, %l0c, %q) : (!te.copy_atom<L0C2GM, <kind = Fixpipe, transposed = false, roundMode = HYBRID, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>, !te.tensor<!te.hif8, GM, <ND, <dtype = !te.hif8, c0 = 32>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, L0C, <L0C, <dtype = none, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>, !te.tensor<f32, L1, <ND, <dtype = f32, c0 = 8>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>) -> ()
  return
}
