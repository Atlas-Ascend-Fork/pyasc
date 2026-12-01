# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

message(STATUS "Tensor API (te) extension is enabled")

set(TE_EXTENSION_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(TE_EXTENSION_INCLUDE_DIR ${TE_EXTENSION_DIR}/include)

include_directories(${TE_EXTENSION_INCLUDE_DIR})
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(bin)
add_subdirectory(python/src)

# Extension-owned emission hooks. The standalone translator retains their
# static registrar; the lowering library also calls the normalization helper.
add_library(AscTeEmitHooks STATIC ${CMAKE_CURRENT_SOURCE_DIR}/lib/Target/TeEmitHooks.cpp)
target_include_directories(AscTeEmitHooks PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${TE_EXTENSION_INCLUDE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/include)
target_link_libraries(AscTeEmitHooks PRIVATE MLIRTe MLIRTeUtils)
# TeEmitHooks includes ascir/Target/Asc/CodeEmitter.h, which pulls in the
# generated AscendC dialect headers. Make that dependency explicit for
# parallel builds that only target libpyasc.
add_dependencies(AscTeEmitHooks MLIRAscIncGen)
if(COMMAND llvm_update_compile_flags)
  llvm_update_compile_flags(AscTeEmitHooks)
endif()
# Lowering normalizes template arguments through these extension hooks.
target_link_libraries(MLIRTeTransforms PUBLIC AscTeEmitHooks)

# Export only the extension's include roots, without adding te dependencies to
# the mainline translation library or tools.
target_include_directories(MLIRTe PUBLIC
  ${TE_EXTENSION_INCLUDE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/include)

if(ASCIR_LLT_TEST)
  add_subdirectory(test)
endif()
