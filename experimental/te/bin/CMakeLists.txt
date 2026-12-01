# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

set(LLVM_LINK_COMPONENTS Core Support AsmParser)

add_mlir_tool(te-opt te-opt.cpp PARTIAL_SOURCES_INTENDED SUPPORT_PLUGINS)

target_link_libraries(te-opt PRIVATE
  ${dialect_libs}
  ${conversion_libs}
  ${extension_libs}
  MLIRAffineAnalysis
  MLIRAnalysis
  MLIRCastInterfaces
  MLIRDialect
  MLIROptLib
  MLIRParser
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  MLIRSupport
  MLIRIR
  MLIRAsc
  MLIRAscTransforms
  MLIRAscUtils
  MLIREmitAsc
  MLIRTe
  MLIRTeTransforms
  MLIRTeUtils
  "-Wl,--start-group $<TARGET_FILE:AscTeEmitHooks> $<TARGET_FILE:MLIRTargetAsc> -Wl,--end-group"
  MLIRMlirOptMain
)
add_dependencies(te-opt MLIRTargetAsc AscTeEmitHooks)

llvm_update_compile_flags(te-opt)
mlir_check_all_link_libraries(te-opt)
set_target_properties(te-opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Standalone translator owns te dialect registration and emission hooks.
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)
add_mlir_tool(te-translate te-translate.cpp PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(te-translate)
target_link_libraries(te-translate PRIVATE
  ${translation_libs}
  MLIRTe
  MLIRTeUtils
  MLIRTargetAsc
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRTranslateLib
  MLIRSupport
  AscTeEmitHooks
)
# The registration lives in a static initializer, with no referenced symbol.
target_link_options(te-translate PRIVATE
  "-Wl,--whole-archive"
  "$<TARGET_FILE:AscTeEmitHooks>"
  "-Wl,--no-whole-archive")
mlir_check_all_link_libraries(te-translate)
set_target_properties(te-translate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
