// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: ascir-translate -mlir-to-ascendc %s | FileCheck %s

// CHECK-LABEL: int32_t call_opaque_test(int32_t v1, int32_t v2) {
// CHECK-NEXT:   int32_t v3 = add(v1, v2);
// CHECK-NEXT:   empty();
// CHECK-NEXT:   return v3;
// CHECK-NEXT: }
func.func @call_opaque_test(%arg0: i32, %arg1: i32) -> i32 {
    %0 = emitasc.call_opaque "add" (%arg0, %arg1) : (i32, i32) -> i32
    emitasc.call_opaque "empty" () : () -> ()
    return %0 : i32
}

// CHECK-LABEL:void dereference_test(int32_t* v1) {
// CHECK-NEXT:  int32_t& v2 = *v1;
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @dereference_test(%arg0: memref<?xi32>) {
    %0 = emitasc.dereference %arg0: memref<?xi32>, i32
    return
}

// CHECK-LABEL:void ptr_offset_test(int32_t* v1, uint32_t v2) {
// CHECK-NEXT:  int32_t* v3 = v1 + 512;
// CHECK-NEXT:  int32_t* v4 = v1 + v2;
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @ptr_offset_test(%arg0: memref<?xi32>, %arg1: index) {
    %0 = emitasc.ptr_offset %arg0[ 512 ] : memref<?xi32>, memref<?xi32>
    %1 = emitasc.ptr_offset %arg0[%arg1] : memref<?xi32>, memref<123xi32>
    return
}

// CHECK-LABEL: __gm__ int32_t* reinterpret_cast_test(__gm__ float* v1) {
// CHECK-NEXT:   __gm__ int32_t* v2 = reinterpret_cast<__gm__ int32_t*>(v1);
// CHECK-NEXT:   return v2;
// CHECK-NEXT: }
func.func @reinterpret_cast_test(%arg0: memref<5x6xf32, 22>) -> memref<5x6xi32, 22> {
    %0 = emitasc.reinterpret_cast %arg0 : memref<5x6xf32, 22> to memref<5x6xi32, 22>
    return %0 : memref<5x6xi32, 22>
}

// CHECK-LABEL:void variable_test(int32_t v1) {
// CHECK-NEXT:   int32_t v2[1]{512};
// CHECK-NEXT:   int32_t v3[1]{v1};
// CHECK-NEXT:   return;
// CHECK-NEXT: }
func.func @variable_test(%arg0: i32) {
    %0 = emitasc.variable 512 : i32, memref<1xi32>
    %1 = emitasc.variable %arg0 : i32, memref<1xi32>
    return
}

// CHECK:#pragma pack(push, 8)
// CHECK-NEXT:struct PyStruct1 {
// CHECK-NEXT:  int32_t height;
// CHECK-NEXT:  int32_t width;
// CHECK-NEXT:};
// CHECK-NEXT:#pragma pack(pop)
// CHECK:#pragma pack(push, 8)
// CHECK-NEXT:struct PyStruct2 {
// CHECK-NEXT:  int32_t count;
// CHECK-NEXT:};
// CHECK-NEXT:#pragma pack(pop)
// CHECK:#pragma pack(push, 8)
// CHECK-NEXT:struct KernelConfig {
// CHECK-NEXT:  PyStruct1 struct1;
// CHECK-NEXT:  PyStruct2 struct2;
// CHECK-NEXT:};
// CHECK-NEXT:#pragma pack(pop)
// CHECK: __inline__ __attribute__((always_inline)) __aicore__ void copy_struct(__gm__ KernelConfig* v1, __gm__ PyStruct2* v2) {
// CHECK-NEXT: KernelConfig v3;
// CHECK-NEXT: for (size_t i = 0; i < sizeof(v3); i++) {
// CHECK-NEXT:   auto byte = reinterpret_cast<__gm__ uint8_t*>(v1)[i];
// CHECK-NEXT:   reinterpret_cast<uint8_t*>(&v3)[i] = byte;
// CHECK-NEXT: };
// CHECK-NEXT: PyStruct2 v4;
// CHECK-NEXT: for (size_t i = 0; i < sizeof(v4); i++) {
// CHECK-NEXT:   auto byte = reinterpret_cast<__gm__ uint8_t*>(v2)[i];
// CHECK-NEXT:   reinterpret_cast<uint8_t*>(&v4)[i] = byte;
// CHECK-NEXT: };
// CHECK-NEXT: return;
// CHECK-NEXT:}
module {
    emitasc.declare_py_struct !emitasc.py_struct<"PyStruct1", [i32, i32], ["height", "width"]>
    emitasc.declare_py_struct !emitasc.py_struct<"PyStruct2", [i32], ["count"]>
    emitasc.declare_py_struct !emitasc.py_struct<"KernelConfig", [!emitasc.py_struct<"PyStruct1", [i32, i32], ["height", "width"]>, !emitasc.py_struct<"PyStruct2", [i32], ["count"]>], ["struct1", "struct2"]>
    func.func @copy_struct(%arg0: memref<?x!emitasc.py_struct<"KernelConfig", [!emitasc.py_struct<"PyStruct1", [i32, i32], ["height", "width"]>, !emitasc.py_struct<"PyStruct2", [i32], ["count"]>], ["struct1", "struct2"]>, 22>, %arg1: memref<?x!emitasc.py_struct<"PyStruct2", [i32], ["count"]>, 22>) {
        %0 = emitasc.copy_struct %arg0 : memref<?x!emitasc.py_struct<"KernelConfig", [!emitasc.py_struct<"PyStruct1", [i32, i32], ["height", "width"]>, !emitasc.py_struct<"PyStruct2", [i32], ["count"]>], ["struct1", "struct2"]>, 22>, !emitasc.py_struct<"KernelConfig", [!emitasc.py_struct<"PyStruct1", [i32, i32], ["height", "width"]>, !emitasc.py_struct<"PyStruct2", [i32], ["count"]>], ["struct1", "struct2"]>
        %1 = emitasc.copy_struct %arg1 : memref<?x!emitasc.py_struct<"PyStruct2", [i32], ["count"]>, 22>, !emitasc.py_struct<"PyStruct2", [i32], ["count"]>
        return
    }
}

// CHECK-LABEL:void emit_mask(int64_t v1, int64_t v2) {
// CHECK-NEXT:  uint64_t v3[2] = {static_cast<uint64_t>(v2), static_cast<uint64_t>(v1)};
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_mask(%h: i64, %l: i64) {
    %mask = emitasc.mask %h, %l
    return
}

// CHECK-LABEL:void emit_member(int32_t v1) {
// CHECK-NEXT:  int32_t v2 = v1.myField;
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_member(%base: i32) {
    %val = emitasc.member %base "myField" : i32, i32
    return
}

// CHECK-LABEL:void emit_member_ptr(S* v1) {
// CHECK-NEXT:  int32_t* v2 = reinterpret_cast<int32_t*>(&v1->x);
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_member_ptr(%base: memref<?x!emitasc.py_struct<"S", [i32], ["x"]>>) {
    %ptr = emitasc.member_ptr %base[0] "x" : memref<?x!emitasc.py_struct<"S", [i32], ["x"]>>, memref<?xi32>
    return
}

// CHECK-LABEL:void emit_init_struct(int32_t v1, float v2) {
// CHECK-NEXT:  MyStruct v3;
// CHECK-NEXT:  v3.a = v1;
// CHECK-NEXT:  v3.b = v2;
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_init_struct(%a: i32, %b: f32) {
    %s = emitasc.init_struct !emitasc.py_struct<"MyStruct", [i32, f32], ["a", "b"]>("a" = %a : i32, "b" = %b : f32)
    return
}

// CHECK-LABEL:void emit_member_ref(S* v1) {
// CHECK-NEXT:  int32_t& v2 = reinterpret_cast<int32_t&>(v1->x);
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_member_ref(%base: memref<?x!emitasc.py_struct<"S", [i32], ["x"]>>) {
    %ref = emitasc.member_ref %base[0] "x" : memref<?x!emitasc.py_struct<"S", [i32], ["x"]>>, i32
    return
}

// CHECK-LABEL:void emit_verbatim(int32_t v1, float v2) {
// CHECK-NEXT:  some_code(v1, v2);
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_verbatim(%a: i32, %b: f32) {
    emitasc.verbatim "some_code($0, $1)" %a, %b : i32, f32
    return
}

// CHECK-NEXT:void emit_vf(uint32_t v1) {
// CHECK-NEXT:  __VEC_SCOPE__
// CHECK-NEXT:  {
// CHECK-NEXT:    for (uint16_t v2 = 0; v2 < static_cast<uint16_t>(v1); v2 += 1) {
// CHECK-NEXT:    };
// CHECK-NEXT:    ;
// CHECK-NEXT:  };
// CHECK-NEXT:  return;
// CHECK-NEXT:}
func.func @emit_vf(%calCount : index) {
    emitasc.vec_scope {
        emitasc.vf_for %calCount : index {
        ^bb0(%arg0: index):
        }
        emitasc.yield
    }
    return
}

// CHECK: int32_t emit_vf_iter(uint32_t v1, int32_t v2) {
// CHECK-NEXT:  int32_t v3;
// CHECK-NEXT:  int32_t v4 = v2;
// CHECK-NEXT:  for (uint16_t v5 = 0; v5 < static_cast<uint16_t>(v1); v5 += 1) {
// CHECK-NEXT:    int32_t v6 = v4 + v4;
// CHECK-NEXT:    v4 = v6;
// CHECK-NEXT:  }
// CHECK-NEXT:  v3 = v4;
// CHECK-NEXT:  return v3;
// CHECK-NEXT:}
func.func @emit_vf_iter(%calCount : index, %init : i32) -> i32 {
    %0 = emitasc.vf_for %calCount, %init : index, i32 -> i32 {
    ^bb0(%arg0: index, %arg1: i32):
        %1 = arith.addi %arg1, %arg1 : i32
        emitasc.yield %1 : i32
    }
    return %0 : i32
}

// CHECK: int32_t emit_vf_iter2(uint32_t v1, int32_t v2, int32_t v3) {
// CHECK-NEXT:  int32_t v4;
// CHECK-NEXT:  int32_t v5;
// CHECK-NEXT:  int32_t v6 = v2;
// CHECK-NEXT:  int32_t v7 = v3;
// CHECK-NEXT:  for (uint16_t v8 = 0; v8 < static_cast<uint16_t>(v1); v8 += 1) {
// CHECK-NEXT:    int32_t v9 = v6 + v6;
// CHECK-NEXT:    int32_t v10 = v7 + v7;
// CHECK-NEXT:    v6 = v9;
// CHECK-NEXT:    v7 = v10;
// CHECK-NEXT:  }
// CHECK-NEXT:  v4 = v6;
// CHECK-NEXT:  v5 = v7;
// CHECK-NEXT:  return v4;
// CHECK-NEXT:}
func.func @emit_vf_iter2(%calCount : index, %init : i32, %init2 : i32) -> i32 {
    %0:2 = emitasc.vf_for %calCount, %init, %init2 : index, i32, i32 -> i32, i32 {
    ^bb0(%arg0: index, %arg1: i32, %arg2: i32):
        %1 = arith.addi %arg1, %arg1 : i32
        %2 = arith.addi %arg2, %arg2 : i32
        emitasc.yield %1, %2 : i32, i32
    }
    return %0#0 : i32
}
