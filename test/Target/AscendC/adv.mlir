// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: ascir-translate -mlir-to-ascendc %s | FileCheck %s

// CHECK-LABEL:void emit_softmax(AscendC::LocalTensor<half> v1, AscendC::LocalTensor<half> v2, AscendC::LocalTensor<half> v3, AscendC::LocalTensor<half> v4, SoftMaxTiling v5, AscendC::SoftMaxShapeInfo v6) {
// CHECK-NEXT:  AscendC::SimpleSoftMax<half, 0, 0, 0>(v1, v2, v3, v4, v5, v6);
// CHECK-NEXT:  AscendC::SoftMax<half, 1, 1>(v1, v2, v3, v4, v5, v6);
// CHECK-NEXT:  return;
// CHECK-NEXT: }
func.func @emit_softmax(%arg0: !ascendc.local_tensor<*xf16>, %arg1: !ascendc.local_tensor<*xf16>, %arg2: !ascendc.local_tensor<*xf16>, %arg3: !ascendc.local_tensor<*xf16>, %arg4: !ascendc.softmax_tiling, %arg5: !ascendc.softmax_shape_info) {
  ascendc.simple_softmax %arg0, %arg1, %arg2, %arg3, %arg4, %arg5 {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 1>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info
  ascendc.softmax %arg0, %arg1, %arg2, %arg3, %arg4, %arg5 {basicBlock, operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 1>, reuseSource} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info
  return
}

// CHECK-LABEL:void emit_unary_math_ops(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, int32_t v4, bool v5) {
// CHECK-NEXT:   AscendC::Acosh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Acos<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Asinh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Asin<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Atanh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Atan<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Ceil<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Cosh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Cos<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Digamma<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Erfc<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Erf<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Floor<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Frac<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Lgamma<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Log<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Round<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Sign<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Sinh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Sin<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Tanh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Tan<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Trunc<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_unary_math_ops(%dst: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %calCount : i32, %isReuseSource : i1) {
  ascendc.acosh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.acos %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.asinh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.asin %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.atanh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.atan %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.ceil %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.cosh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.cos %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.digamma %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.erfc %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.erf %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.floor %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.frac %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.lgamma %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.log %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.round %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.sign %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.sinh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.sin %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.tanh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.tan %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.trunc %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  return
}

// CHECK-LABEL:void emit_unary_math_ops_test_params(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, int32_t v4, bool v5) {
// CHECK-NEXT:   AscendC::Acosh<float, v5>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Acosh<float, v5>(v1, v2);
// CHECK-NEXT:   AscendC::Acosh<float, v5>(v1, v2, v3);
// CHECK-NEXT:   AscendC::Acosh<float, v5>(v1, v2, v4);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_unary_math_ops_test_params(%dst: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %calCount : i32, %isReuseSource : i1) {
  ascendc.acosh %dst, %src, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.acosh %dst, %src, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 0, 0, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i1
  ascendc.acosh %dst, %src, %sharedTmpBuffer, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 0, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i1
  ascendc.acosh %dst, %src, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  return
}

// CHECK-LABEL:void emit_binary_math_ops(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, AscendC::LocalTensor<float> v4, int32_t v5, bool v6) {
// CHECK-NEXT:   AscendC::Power<float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   AscendC::Xor<float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_binary_math_ops(%dst: !ascendc.local_tensor<1024xf32>, %src0: !ascendc.local_tensor<1024xf32>, %src1: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %calCount : i32, %isReuseSource : i1) {
  ascendc.power %dst, %src0, %src1, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.xor   %dst, %src0, %src1, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  return
}

// CHECK-LABEL:void emit_binary_math_ops_test_params(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, AscendC::LocalTensor<float> v4, int32_t v5, bool v6) {
// CHECK-NEXT:   AscendC::Power<float, v6>(v1, v2, v3);
// CHECK-NEXT:   AscendC::Power<float, v6>(v1, v2, v3, v5);
// CHECK-NEXT:   AscendC::Power<float, v6>(v1, v2, v3, v4);
// CHECK-NEXT:   AscendC::Power<float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_binary_math_ops_test_params(%dst: !ascendc.local_tensor<1024xf32>, %src0: !ascendc.local_tensor<1024xf32>, %src1: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %calCount : i32, %isReuseSource : i1) {
  ascendc.power %dst, %src0, %src1, %isReuseSource                              {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i1
  ascendc.power %dst, %src0, %src1, %calCount, %isReuseSource                   {operandSegmentSizes = array<i32: 1, 1, 1, 0, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.power %dst, %src0, %src1, %sharedTmpBuffer, %isReuseSource            {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i1
  ascendc.power %dst, %src0, %src1, %sharedTmpBuffer, %calCount, %isReuseSource {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i1
  return
}

// CHECK-LABEL:void emit_clamp(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, int32_t v4, int32_t v5, bool v6) {
// CHECK-NEXT:   AscendC::ClampMax<float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   AscendC::ClampMax<float, v6>(v1, v2, v4, v5);
// CHECK-NEXT:   AscendC::ClampMin<float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   AscendC::ClampMin<float, v6>(v1, v2, v4, v5);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_clamp(%dst: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %scalar : i32, %calCount : i32, %isReuseSource : i1) {
  ascendc.clamp_max %dst, %src, %sharedTmpBuffer, %scalar, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i1
  ascendc.clamp_max %dst, %src, %scalar, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i1
  ascendc.clamp_min %dst, %src, %sharedTmpBuffer, %scalar, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i1
  ascendc.clamp_min %dst, %src, %scalar, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i1
  return
}

// CHECK-LABEL:void emit_cumsum(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, AscendC::LocalTensor<float> v4, int32_t v5, int32_t v6, int32_t v7) {
// CHECK-NEXT:   AscendC::CumSum(v1, v2, v3, v4, AscendC::CumSumInfo(v5, v6, v7));
// CHECK-NEXT:   AscendC::CumSum(v1, v2, v3, AscendC::CumSumInfo(v5, v6, v7));
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_cumsum(%dst: !ascendc.local_tensor<1024xf32>, %lastRaw: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %lastAxis : i32, %reuseSource : i32, %outputLastRow : i32) {
  ascendc.cumsum %dst, %lastRaw, %src, %sharedTmpBuffer, %lastAxis, %reuseSource, %outputLastRow :  !ascendc.local_tensor<1024xf32>,  !ascendc.local_tensor<1024xf32>,  !ascendc.local_tensor<1024xf32>,  !ascendc.local_tensor<1024xf32>, i32, i32, i32
  ascendc.cumsum %dst, %lastRaw, %src, %lastAxis, %reuseSource, %outputLastRow :  !ascendc.local_tensor<1024xf32>,  !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i32
  return
}

// CHECK-LABEL:void emit_axpy(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, int32_t v3, AscendC::LocalTensor<float> v4, int32_t v5, bool v6) {
// CHECK-NEXT:   AscendC::Axpy<float, float, v6>(v1, v2, v3, v4, v5);
// CHECK-NEXT:   AscendC::Axpy<float, float, v6>(v1, v2, v3, v5);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_axpy(%dst: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %scalar : i32, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %calCount : i32, %isReuseSource : i1) {
  ascendc.axpy %dst, %src, %scalar, %sharedTmpBuffer, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, !ascendc.local_tensor<1024xf32>, i32, i1
  ascendc.axpy %dst, %src, %scalar, %calCount, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, i32, i1
  return
}

// CHECK-LABEL:void emit_exp(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, int32_t v3, uint8_t v4, AscendC::LocalTensor<float> v5, bool v6) {
// CHECK-NEXT:   AscendC::Exp<float, v4, v6>(v1, v2, v5, v3);
// CHECK-NEXT:   AscendC::Exp<float, v4, v6>(v1, v2, v3);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_exp(%dst: !ascendc.local_tensor<1024xf32>, %src: !ascendc.local_tensor<1024xf32>, %calCount : i32, %taylorExpandLevel: ui8, %sharedTmpBuffer : !ascendc.local_tensor<1024xf32>, %isReuseSource : i1) {
  ascendc.exp %dst, %src, %calCount, %taylorExpandLevel, %sharedTmpBuffer, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, ui8, !ascendc.local_tensor<1024xf32>, i1
  ascendc.exp %dst, %src, %calCount, %taylorExpandLevel, %isReuseSource : !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<1024xf32>, i32, ui8, i1
  return
}

// CHECK-LABEL:void emit_cube_tiling_operator_equal(TCubeTiling* v1, TCubeTiling* v2) {
// CHECK-NEXT:  constexpr uint32_t c0_idx = 0;
// CHECK-NEXT:  TCubeTiling v3 = v2[c0_idx];
// CHECK-NEXT:  constexpr uint32_t c0_idx = 0;
// CHECK-NEXT:  v1[c0_idx] = v3;
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_cube_tiling_operator_equal(%arg0: memref<?x!ascendc.cube_tiling>, %arg1: memref<?x!ascendc.cube_tiling>) {
  %c0 = arith.constant 0 : index
  %0 = memref.load %arg1[%c0] : memref<?x!ascendc.cube_tiling>
  %c0_0 = arith.constant 0 : index
  memref.store %0, %arg0[%c0_0] : memref<?x!ascendc.cube_tiling>
  return
}

// CHECK-LABEL: void emit_concat(__gm__ uint64_t* v1) {
// CHECK-NEXT:   set_ffts_base_addr(*v1);
// CHECK-NEXT:   constexpr uint32_t v2 = 128;
// CHECK-NEXT:   constexpr uint32_t v3 = 0;
// CHECK-NEXT:   constexpr uint32_t v4 = 256;
// CHECK-NEXT:   constexpr int32_t c4_i32 = 4;
// CHECK-NEXT:   AscendC::LocalTensor<half> v5 = AscendC::LocalTensor<half>(AscendC::TPosition::VECOUT, v3, v2);
// CHECK-NEXT:   AscendC::LocalTensor<half> v6 = AscendC::LocalTensor<half>(AscendC::TPosition::VECIN, v3, v2);
// CHECK-NEXT:   AscendC::LocalTensor<half> v7 = AscendC::LocalTensor<half>(AscendC::TPosition::VECIN, v3, v4);
// CHECK-NEXT:   AscendC::Concat(v5, v6, v7, c4_i32);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_concat(%arg0: memref<?xui64, 22>){
  ascendc.set_ffts_base_addr %arg0 : memref<?xui64, 22>
  %0 = "emitc.constant"() <{value = 128 : ui32}> : () -> ui32
  %1 = "emitc.constant"() <{value = 0 : ui32}> : () -> ui32
  %2 = "emitc.constant"() <{value = 256 : ui32}> : () -> ui32
  %c4_i32 = arith.constant 4 : i32
  %3 = ascendc.local_tensor_v2 vecout, %1, %0 : !ascendc.local_tensor<*xf16>
  %4 = ascendc.local_tensor_v2 vecin, %1, %0 : !ascendc.local_tensor<*xf16>
  %5 = ascendc.local_tensor_v2 vecin, %1, %2 : !ascendc.local_tensor<*xf16>
  ascendc.concat %3, %4, %5, %c4_i32 : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, i32
  return
}

// CHECK-LABEL: void emit_extract(__gm__ uint64_t* v1) {
// CHECK-NEXT:   set_ffts_base_addr(*v1);
// CHECK-NEXT:   constexpr uint32_t v2 = 128;
// CHECK-NEXT:   constexpr uint32_t v3 = 0;
// CHECK-NEXT:   constexpr uint32_t v4 = 256;
// CHECK-NEXT:   constexpr int32_t c8_i32 = 8;
// CHECK-NEXT:   AscendC::LocalTensor<half> v5 = AscendC::LocalTensor<half>(AscendC::TPosition::VECOUT, v3, v2);
// CHECK-NEXT:   AscendC::LocalTensor<uint32_t> v6 = AscendC::LocalTensor<uint32_t>(AscendC::TPosition::VECOUT, v3, v2);
// CHECK-NEXT:   AscendC::LocalTensor<half> v7 = AscendC::LocalTensor<half>(AscendC::TPosition::VECIN, v3, v4);
// CHECK-NEXT:   AscendC::Extract(v5, v6, v7, c8_i32);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_extract(%arg0: memref<?xui64, 22>){
  ascendc.set_ffts_base_addr %arg0 : memref<?xui64, 22>
  %0 = "emitc.constant"() <{value = 128 : ui32}> : () -> ui32
  %1 = "emitc.constant"() <{value = 0 : ui32}> : () -> ui32
  %2 = "emitc.constant"() <{value = 256 : ui32}> : () -> ui32
  %c8_i32 = arith.constant 8 : i32
  %3 = ascendc.local_tensor_v2 vecout, %1, %0 : !ascendc.local_tensor<*xf16>
  %4 = ascendc.local_tensor_v2 vecout, %1, %0 : !ascendc.local_tensor<*xui32>
  %5 = ascendc.local_tensor_v2 vecin, %1, %2 : !ascendc.local_tensor<*xf16>
  ascendc.extract %3, %4, %5, %c8_i32 : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xui32>, !ascendc.local_tensor<*xf16>, i32
  return
}

// CHECK-LABEL: void emit_swiglu(__gm__ uint64_t* v1) {
// CHECK-NEXT:   set_ffts_base_addr(*v1);
// CHECK-NEXT:   constexpr float c1_f32 = (float)1.000000000e+00;
// CHECK-NEXT:   constexpr int32_t c128_i32 = 128;
// CHECK-NEXT:   AscendC::LocalTensor<float> v2;
// CHECK-NEXT:   AscendC::LocalTensor<float> v3;
// CHECK-NEXT:   AscendC::LocalTensor<float> v4;
// CHECK-NEXT:   AscendC::LocalTensor<uint8_t> v5;
// CHECK-NEXT:   AscendC::SwiGLU<float>(v2, v3, v4, c1_f32);
// CHECK-NEXT:   AscendC::SwiGLU<float>(v2, v3, v4, c1_f32, c128_i32);
// CHECK-NEXT:   AscendC::SwiGLU<float>(v2, v3, v4, c1_f32, v5);
// CHECK-NEXT:   AscendC::SwiGLU<float>(v2, v3, v4, c1_f32, v5, c128_i32);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_swiglu(%arg0: memref<?xui64, 22>){
  ascendc.set_ffts_base_addr %arg0 : memref<?xui64, 22>
  %cst = arith.constant 1.000000e+00 : f32
  %c128_i32 = arith.constant 128 : i32
  %0 = ascendc.local_tensor : !ascendc.local_tensor<*xf32>
  %1 = ascendc.local_tensor : !ascendc.local_tensor<*xf32>
  %2 = ascendc.local_tensor : !ascendc.local_tensor<*xf32>
  %3 = ascendc.local_tensor : !ascendc.local_tensor<*xui8>
  ascendc.swiglu %0, %1, %2, %cst {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0>} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32
  ascendc.swiglu %0, %1, %2, %cst, %c128_i32 {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1>} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32, i32
  ascendc.swiglu %0, %1, %2, %cst, %3 {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0>} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32, !ascendc.local_tensor<*xui8>
  ascendc.swiglu %0, %1, %2, %cst, %3, %c128_i32 {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32, !ascendc.local_tensor<*xui8>, i32
  return
}

// CHECK-LABEL: void emit_reduce_sum(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<uint8_t> v3, int32_t v4, int32_t v5) {
// CHECK-NEXT:  {
// CHECK-NEXT:    const uint32_t shape[2] = {v4, v5};
// CHECK-NEXT:    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(v1, v2, v3, shape, false);
// CHECK-NEXT:  }
// CHECK-NEXT:  {
// CHECK-NEXT:    const uint32_t shape[2] = {v4, v5};
// CHECK-NEXT:    AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(v1, v2, v3, shape, false);
// CHECK-NEXT:  }
// CHECK-NEXT:  {
// CHECK-NEXT:    const uint32_t shape[2] = {v4, v5};
// CHECK-NEXT:    AscendC::ReduceMin<float, AscendC::Pattern::Reduce::AR, true>(v1, v2, v3, shape, false);
// CHECK-NEXT:  }
// CHECK-NEXT:  {
// CHECK-NEXT:    const uint32_t shape[2] = {v4, v5};
// CHECK-NEXT:    AscendC::ReduceProd<float, AscendC::Pattern::Reduce::AR, false>(v1, v2, v3, shape, false);
// CHECK-NEXT:  }
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_reduce_sum(%dst: !ascendc.local_tensor<1xf32>, %src: !ascendc.local_tensor<1024xf32>, %tmp: !ascendc.local_tensor<8192xui8>, %0: i32, %1: i32) {
    ascendc.reduce_sum %dst, %src, %tmp, %0, %1 {isReuseSource, pattern = 1 : i32} : !ascendc.local_tensor<1xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<8192xui8>, i32, i32
    ascendc.reduce_max %dst, %src, %tmp, %0, %1 {pattern = 1 : i32} : !ascendc.local_tensor<1xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<8192xui8>, i32, i32
    ascendc.reduce_min %dst, %src, %tmp, %0, %1 {isReuseSource, pattern = 1 : i32} : !ascendc.local_tensor<1xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<8192xui8>, i32, i32
    ascendc.reduce_prod %dst, %src, %tmp, %0, %1 {pattern = 1 : i32} : !ascendc.local_tensor<1xf32>, !ascendc.local_tensor<1024xf32>, !ascendc.local_tensor<8192xui8>, i32, i32
    return
}

// CHECK-LABEL: void emit_broadcast(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6) {
// CHECK-NEXT: {
// CHECK-NEXT: const uint32_t dstShape[2] = {v3, v4};
// CHECK-NEXT: const uint32_t srcShape[2] = {v5, v6};
// CHECK-NEXT: AscendC::BroadcastTiling bcTiling;
// CHECK-NEXT: AscendC::GetBroadcastTilingInfo<float, 2>(2, dstShape, srcShape, false, bcTiling);
// CHECK-NEXT: AscendC::Broadcast(v1, v2, dstShape, srcShape, &bcTiling);
// CHECK-NEXT: }
// CHECK-NEXT: return;
// CHECK-NEXT: }
func.func @emit_broadcast(%dst: !ascendc.local_tensor<*xf32>, %src: !ascendc.local_tensor<*xf32>, %d0: i32, %d1: i32, %s0: i32, %s1: i32) {
  ascendc.broadcast %dst, %src, %d0, %d1, %s0, %s1 {operandSegmentSizes = array<i32: 1, 1, 2, 2>} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, i32, i32, i32, i32
  return
}

// CHECK-LABEL: void emit_rms_norm(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, float v4, RmsNormTiling v5) {
// CHECK-NEXT: AscendC::RmsNorm<float, 0>(v1, v2, v3, v4, v5);
// CHECK-NEXT: return;
// CHECK-NEXT: }
func.func @emit_rms_norm(%dst: !ascendc.local_tensor<*xf32>, %src: !ascendc.local_tensor<*xf32>, %gamma: !ascendc.local_tensor<*xf32>, %epsilon: f32, %tiling: !ascendc.rmsnorm_tiling) {
  ascendc.rms_norm %dst, %src, %gamma, %epsilon, %tiling : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32, !ascendc.rmsnorm_tiling
  return
}

// CHECK-LABEL: void emit_layer_norm(AscendC::LocalTensor<float> v1, AscendC::LocalTensor<float> v2, AscendC::LocalTensor<float> v3, AscendC::LocalTensor<float> v4, AscendC::LocalTensor<float> v5, AscendC::LocalTensor<float> v6, float v7, AscendC::LocalTensor<uint8_t> v8, AscendC::LayerNormPara v9, LayerNormSeparateTiling v10) {
// CHECK-NEXT: {
// CHECK-NEXT:   static constexpr AscendC::LayerNormConfig lnConfig = {.isNoBeta = false, .isNoGamma = false, .isOnlyOutput = false, .isOutputRstd = true};
// CHECK-NEXT:   AscendC::LayerNorm<float, float, false, lnConfig>(v1, v2, v3, v4, v5, v6, v7, v8, v9, v10);
// CHECK-NEXT: }
// CHECK-NEXT: ;
// CHECK-NEXT: return;
// CHECK-NEXT: }
func.func @emit_layer_norm(%dst: !ascendc.local_tensor<*xf32>, %dstMean: !ascendc.local_tensor<*xf32>, %dstVarRstd: !ascendc.local_tensor<*xf32>, %src: !ascendc.local_tensor<*xf32>, %gamma: !ascendc.local_tensor<*xf32>, %beta: !ascendc.local_tensor<*xf32>, %epsilon: f32, %sharedTmpBuffer: !ascendc.local_tensor<*xui8>, %para: !ascendc.layer_norm_para, %separateTiling: !ascendc.layer_norm_separate_tiling) {
  ascendc.layer_norm %dst, %dstMean, %dstVarRstd, %src, %gamma, %beta, %epsilon, %separateTiling, %para, %sharedTmpBuffer {outputRstd} : !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, f32, !ascendc.layer_norm_separate_tiling, !ascendc.layer_norm_para, !ascendc.local_tensor<*xui8>
  return
}

// CHECK-LABEL: void emit_quant(AscendC::LocalTensor<int8_t> v1, AscendC::LocalTensor<float> v2, float v3, float v4, int32_t v5) {
// CHECK-NEXT: AscendC::AscendQuant<float, 0>(v1, v2, v3, v4, v5);
// CHECK-NEXT: return;
// CHECK-NEXT: }
func.func @emit_quant(%dst: !ascendc.local_tensor<*xi8>, %src: !ascendc.local_tensor<*xf32>, %scale: f32, %offset: f32, %calCount: i32) {
  ascendc.quant %dst, %src, %scale, %offset, %calCount {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0>} : !ascendc.local_tensor<*xi8>, !ascendc.local_tensor<*xf32>, f32, f32, i32
  return
}

// CHECK-LABEL: void emit_softmax_flash_v2(__gm__ uint64_t* v1) {
// CHECK-NEXT:   set_ffts_base_addr(*v1);
// CHECK-NEXT:   constexpr int32_t c8_i32 = 8;
// CHECK-NEXT:   constexpr int32_t c512_i32 = 512;
// CHECK-NEXT:   constexpr int32_t c4096_i32 = 4096;
// CHECK-NEXT:   constexpr uint32_t v2 = 8;
// CHECK-NEXT:   constexpr uint32_t v3 = 512;
// CHECK-NEXT:   constexpr int8_t c0_i8 = 0;
// CHECK-NEXT:   constexpr int32_t c1_i32 = 1;
// CHECK-NEXT:   constexpr int32_t c0_i32 = 0;
// CHECK-NEXT:   AscendC::LocalTensor<half> v4;
// CHECK-NEXT:   AscendC::LocalTensor<half> v5;
// CHECK-NEXT:   AscendC::LocalTensor<half> v6;
// CHECK-NEXT:   AscendC::LocalTensor<half> v7;
// CHECK-NEXT:   AscendC::LocalTensor<float> v8;
// CHECK-NEXT:   AscendC::LocalTensor<half> v9;
// CHECK-NEXT:   AscendC::LocalTensor<uint8_t> v10;
// CHECK-NEXT:   SoftMaxTiling v11;
// CHECK-NEXT:   v11.srcM = c8_i32;
// CHECK-NEXT:   v11.srcK = c512_i32;
// CHECK-NEXT:   v11.srcSize = c4096_i32;
// CHECK-NEXT:   AscendC::SoftMaxShapeInfo v12{v2, v3, v2, v3};
// CHECK-NEXT:   static constexpr AscendC::SoftmaxConfig v13{static_cast<bool>(c0_i8), v2, v3, static_cast<AscendC::SoftmaxMode>(c1_i32)};
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 0, 0, 0, 0>(v4, v5, v5, v6, v7, v5, v5, v11, v12);
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 1, 0, 0, 0, v13>(v4, v9, v5, v5, v6, v7, v5, v5, v11, v12);
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 0, 0, 0, 0>(v4, v8, v8, v6, v7, v8, v8, v11, v12);
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 0, 0, 0, 0>(v4, v5, v5, v6, v7, v5, v5, v10, v11, v12);
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 1, 0, 0, 0, v13>(v4, v9, v5, v5, v6, v7, v5, v5, v10, v11, v12);
// CHECK-NEXT:   static constexpr AscendC::SoftmaxConfig v14{static_cast<bool>(c0_i8), v2, v3, static_cast<AscendC::SoftmaxMode>(c0_i32)};
// CHECK-NEXT:   AscendC::SoftmaxFlashV2<half, 0, 0, 1, 0, v14>(v4, v8, v8, v6, v7, v8, v8, v10, v11, v12);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_softmax_flash_v2(%arg0: memref<?xui64, 22>){
  ascendc.set_ffts_base_addr %arg0 : memref<?xui64, 22>
  %c8_i32 = arith.constant 8 : i32
  %c512_i32 = arith.constant 512 : i32
  %c4096_i32 = arith.constant 4096 : i32
  %0 = "emitc.constant"() <{value = 8 : ui32}> : () -> ui32
  %1 = "emitc.constant"() <{value = 512 : ui32}> : () -> ui32
  %c0_i8 = arith.constant 0 : i8
  %c1_i32 = arith.constant 1 : i32
  %c0_i32 = arith.constant 0 : i32
  %2 = ascendc.local_tensor : !ascendc.local_tensor<*xf16>
  %3 = ascendc.local_tensor : !ascendc.local_tensor<*xf16>
  %4 = ascendc.local_tensor : !ascendc.local_tensor<*xf16>
  %5 = ascendc.local_tensor : !ascendc.local_tensor<*xf16>
  %6 = ascendc.local_tensor : !ascendc.local_tensor<*xf32>
  %7 = ascendc.local_tensor : !ascendc.local_tensor<*xf16>
  %8 = ascendc.local_tensor : !ascendc.local_tensor<*xui8>
  %9 = ascendc.construct !ascendc.softmax_tiling()
  emitasc.set_member %9 "srcM", %c8_i32 : !ascendc.softmax_tiling, i32
  emitasc.set_member %9 "srcK", %c512_i32 : !ascendc.softmax_tiling, i32
  emitasc.set_member %9 "srcSize", %c4096_i32 : !ascendc.softmax_tiling, i32
  %10 = ascendc.construct !ascendc.softmax_shape_info(%0, %1, %0, %1) [ui32, ui32, ui32, ui32] : ui32, ui32, ui32, ui32
  %11 = ascendc.construct !ascendc.softmax_config(%c0_i8, %0, %1, %c1_i32) [i1, ui32, ui32, !ascendc.softmax_mode] constexpr static : i8, ui32, ui32, i32
  ascendc.softmax_flash_v2 %2, %3, %3, %4, %5, %3, %3, %9, %10 {operandSegmentSizes = array<i32: 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info
  ascendc.softmax_flash_v2 %2, %7, %3, %3, %4, %5, %3, %3, %9, %10, %11 {isUpdate, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info, !ascendc.softmax_config
  ascendc.softmax_flash_v2 %2, %6, %6, %4, %5, %6, %6, %9, %10 {operandSegmentSizes = array<i32: 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info
  ascendc.softmax_flash_v2 %2, %3, %3, %4, %5, %3, %3, %8, %9, %10 {operandSegmentSizes = array<i32: 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xui8>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info
  ascendc.softmax_flash_v2 %2, %7, %3, %3, %4, %5, %3, %3, %8, %9, %10, %11 {isUpdate, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xui8>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info, !ascendc.softmax_config
  %12 = ascendc.construct !ascendc.softmax_config(%c0_i8, %0, %1, %c0_i32) [i1, ui32, ui32, !ascendc.softmax_mode] constexpr static : i8, ui32, ui32, i32
  ascendc.softmax_flash_v2 %2, %6, %6, %4, %5, %6, %6, %8, %9, %10, %12 {basicBlock, operandSegmentSizes = array<i32: 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1>} : !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf16>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xf32>, !ascendc.local_tensor<*xui8>, !ascendc.softmax_tiling, !ascendc.softmax_shape_info, !ascendc.softmax_config
  return
}

// CHECK-LABEL:void emit_arange(AscendC::LocalTensor<float> v1, float v2, float v3, int32_t v4) {
// CHECK-NEXT:   AscendC::Arange<float>(v1, v2, v3, v4);
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @emit_arange(%dst: !ascendc.local_tensor<1024xf32>, %firstValue: f32, %diffValue: f32, %calCount: i32) {
  ascendc.arange %dst, %firstValue, %diffValue, %calCount : !ascendc.local_tensor<1024xf32>, f32, f32, i32
  return
}
