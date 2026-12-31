#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -e
CURRENT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
EXTENSION_DIR=$(dirname "${CURRENT_DIR}")
REPO_ROOT=$(cd "${EXTENSION_DIR}/../.." && pwd)
EXTENSION_NAME=$(basename "${EXTENSION_DIR}")
TEST="all"
BUILD_DIR=""
DRY_RUN="false"
REUSE_BUILD_DIR="false"
JOB_NUM="${JOB_NUM:--j1}"

require_option_value() {
    local option_name="$1"
    local arg_count="$2"
    local option_value="${3:-}"
    if [[ "$arg_count" -lt 2 || -z "$option_value" || "$option_value" == -* ]]; then
        echo "Error: Option $option_name requires a value." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
    --test)
        require_option_value "$1" "$#" "${2:-}"
        TEST="$2"
        shift 2
        ;;
    --build-dir)
        require_option_value "$1" "$#" "${2:-}"
        BUILD_DIR="$2"
        shift 2
        ;;
    --reuse-build-dir)
        REUSE_BUILD_DIR="true"
        shift
        ;;
    --dry-run)
        DRY_RUN="true"
        shift
        ;;
    *)
        echo "Error: unknown argument: $1" >&2
        exit 1
        ;;
    esac
done

if [[ -z "${BUILD_DIR}" ]]; then
    echo "Error: --build-dir is required" >&2
    exit 1
fi
if [[ "${TEST}" != "all" ]] && [[ "${TEST}" != "lit" ]] && [[ "${TEST}" != "python_ut" ]]; then
    echo "Error: unsupported test type: ${TEST}" >&2
    exit 1
fi

function run_command() {
    if [[ "${DRY_RUN}" == "true" ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ "${TEST}" == "python_ut" ]]; then
    run_command python3 -m pytest -q "${CURRENT_DIR}/python"
    exit 0
fi

if [[ "${REUSE_BUILD_DIR}" != "true" ]]; then
    run_command rm -rf "${BUILD_DIR}"
fi
run_command mkdir -p "${BUILD_DIR}"

LIT_BUILD_DIR="${BUILD_DIR}"
if [[ -n "${LIT_INSTALL_PATH:-}" ]]; then
    LIT_EXECUTABLE="${LIT_INSTALL_PATH}/bin/lit"
else
    LIT_EXECUTABLE="${LLVM_INSTALL_PATH}/bin/llvm-lit"
fi

CMAKE_GENERATOR_ARGS=()
BUILD_TOOL="make"
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GENERATOR_ARGS=(-G Ninja)
    BUILD_TOOL="ninja"
fi

run_command cmake -S "${REPO_ROOT}" -B "${LIT_BUILD_DIR}" "${CMAKE_GENERATOR_ARGS[@]}" ${CUSTOM_OPTION} \
    "-DLLVM_PREFIX_PATH=${LLVM_INSTALL_PATH}" \
    "-DLLVM_EXTERNAL_LIT=${LIT_EXECUTABLE}" \
    -DCANN_ASC_USE_EXPERIMENTAL=ON \
    "-DCANN_ASC_EXPERIMENTAL_EXTENSIONS=${EXTENSION_NAME}"
if [[ "${BUILD_TOOL}" == "ninja" ]]; then
    run_command ninja -C "${LIT_BUILD_DIR}" "${JOB_NUM}" check-te
else
    run_command make -C "${LIT_BUILD_DIR}" "${JOB_NUM}" check-te
fi
