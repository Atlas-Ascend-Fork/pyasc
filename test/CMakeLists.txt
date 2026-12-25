# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(TARGET_NAME check-ascir)

# Some LLVM distributions install the libraries but omit the testing utilities
# (the prebuilt 22.1.8 package, for instance). Look for the FileCheck shipped
# with the LLVM we link against first, so the regression tests are validated by
# the same version. Falling back to an unrelated FileCheck on PATH can silently
# compare output against the wrong expectations, so that case warns instead.
find_program(ASCIR_FILECHECK_EXECUTABLE
  NAMES FileCheck
  HINTS "${LLVM_TOOLS_BINARY_DIR}" "${LLVM_PREFIX_PATH}/bin"
  NO_DEFAULT_PATH
  DOC "FileCheck executable used by AscIR regression tests")
if(ASCIR_FILECHECK_EXECUTABLE)
  message(STATUS "FileCheck: ${ASCIR_FILECHECK_EXECUTABLE}")
else()
  find_program(ASCIR_FILECHECK_EXECUTABLE NAMES FileCheck)
  if(ASCIR_FILECHECK_EXECUTABLE)
    message(WARNING
      "LLVM ${LLVM_PACKAGE_VERSION} does not ship FileCheck; using "
      "${ASCIR_FILECHECK_EXECUTABLE} from PATH instead. The check-ascir tests may "
      "then be validated against expectations from another LLVM version. Install "
      "the LLVM testing tools or set ASCIR_FILECHECK_EXECUTABLE to the FileCheck "
      "that matches the linked LLVM.")
  else()
    # Leave the substituted value empty rather than "...-NOTFOUND", so the lit
    # config can tell the substitution was not resolved and report it.
    set(ASCIR_FILECHECK_EXECUTABLE "")
    message(WARNING
      "FileCheck was not found, so the check-ascir regression tests cannot run. "
      "Install the LLVM testing tools or set ASCIR_FILECHECK_EXECUTABLE to the "
      "FileCheck executable.")
  endif()
endif()

configure_lit_site_cfg(
    ${CMAKE_SOURCE_DIR}/test/lit.site.cfg.in

    ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg 
    MAIN_CONFIG
    ${CMAKE_SOURCE_DIR}/test/lit.cfg
)
list(APPEND MLIR_CLANG_TEST_DEPS
    llvm-config
    ascir-opt
    ascir-translate
)
set(LLVM_LIT_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
message(STATUS "LLVM_EXTERNAL_LIT: ${LLVM_EXTERNAL_LIT}")
add_lit_testsuite(check-ascir "Running the AscIR regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MLIR_CLANG_TEST_DEPS}
  ARGS --xunit-xml-output ${CMAKE_CURRENT_BINARY_DIR}/ascir_lit_test_report.xml
)

set_target_properties(check-ascir PROPERTIES FOLDER "AscIR test")
