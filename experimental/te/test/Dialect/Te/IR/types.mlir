// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s | te-opt | FileCheck %s
// RUN: te-opt %s --mlir-print-op-generic | te-opt | FileCheck %s

// The 8 te value types, each carried by a function signature so parse -> print
// -> reparse exercises the default type printer/parser round-trip.

// CHECK-LABEL: func.func private @t_int_tuple
// CHECK-SAME: !te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>{{.*}}]>>
func.func private @t_int_tuple(!te.int_tuple<<[#te.int_tuple<#te.int<16, 32, true>>, #te.int_tuple<#te.int<32, 32, true>>]>>)

// CHECK-LABEL: func.func private @t_layout
// CHECK-SAME: !te.layout<<{{.*}}NZ, <dtype = f16, c0 = 16>,{{.*}}>>
func.func private @t_layout(!te.layout<<NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>)

// CHECK-LABEL: func.func private @t_ptr
// CHECK-SAME: !te.ptr<{{.*}}L1, f16>
func.func private @t_ptr(!te.ptr<L1, f16>)

// CHECK-LABEL: func.func private @t_tensor
// CHECK-SAME: !te.tensor<f16,{{.*}}GM,{{.*}}>
func.func private @t_tensor(!te.tensor<f16, GM, <NZ, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]> : <[#te.int_tuple<#te.int<0, 32, false>>, #te.int_tuple<#te.int<0, 32, false>>]>>>)

// CHECK-LABEL: func.func private @t_copy_atom
// CHECK-SAME: !te.copy_atom<{{.*}}GM2L1, <kind ={{.*}}DataCopy,{{.*}}>>
func.func private @t_copy_atom(!te.copy_atom<GM2L1, <kind = DataCopy, transposed = false, roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>>)

// CHECK-LABEL: func.func private @t_mma_atom
// CHECK-SAME: !te.mma_atom<<fmOffset = 0,{{.*}}mmadType ={{.*}}NORMAL>>
func.func private @t_mma_atom(!te.mma_atom<<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, disableGemv = true, mmadType = NORMAL>>)

// CHECK-LABEL: func.func private @t_mmad_params
// CHECK-SAME: !te.mmad_params
func.func private @t_mmad_params(!te.mmad_params)

// CHECK-LABEL: func.func private @t_fixpipe_params
// CHECK-SAME: !te.fixpipe_params
func.func private @t_fixpipe_params(!te.fixpipe_params)
