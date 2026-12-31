#!/bin/bash
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -e
CURRENT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
BUILD_DIR=${CURRENT_DIR}/build
OUTPUT_DIR=${CURRENT_DIR}/output
TEST_PATH=${CURRENT_DIR}/python
UT_PATH=${CURRENT_DIR}/../python/test/unit
CPU_NUM="$(nproc)"
# Calculate a memory-bounded job count. Containers can see the host's CPU and
# memory through nproc and /proc/meminfo, so prefer a smaller cgroup limit when
# one is present. Keep this calculation separate to make the resource handling
# testable without running a build.
function build_jobs_for_resources() {
    local cpu_jobs="$1"
    local host_memory_kb="$2"
    local cgroup_memory_bytes="${3:-}"
    local memory_kb="${host_memory_kb}"
    local memory_jobs

    if [[ "${cgroup_memory_bytes}" =~ ^[0-9]+$ ]] && ((cgroup_memory_bytes > 0)); then
        local cgroup_memory_kb=$((cgroup_memory_bytes / 1024))
        if ((memory_kb <= 0 || cgroup_memory_kb < memory_kb)); then
            memory_kb="${cgroup_memory_kb}"
        fi
    fi

    local jobs="${cpu_jobs}"
    if ((memory_kb > 0)); then
        # Allow roughly 4 GiB per compiler, but always make forward progress.
        memory_jobs=$((memory_kb / 4194304))
        ((memory_jobs < 1)) && memory_jobs=1
        ((jobs > memory_jobs)) && jobs="${memory_jobs}"
    fi
    printf '%s\n' "${jobs}"
}

# Use all available cores when building, subject to the container's memory
# budget. UT_BUILD_JOBS overrides the heuristic.
if [[ -n "${UT_BUILD_JOBS:-}" ]]; then
    BUILD_JOBS="${UT_BUILD_JOBS}"
else
    MEM_KB=0
    if [[ -r /proc/meminfo ]]; then
        MEM_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
    fi
    CGROUP_MEMORY_BYTES=""
    if [[ -r /sys/fs/cgroup/memory.max ]]; then
        read -r CGROUP_MEMORY_BYTES < /sys/fs/cgroup/memory.max
    elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
        read -r CGROUP_MEMORY_BYTES < /sys/fs/cgroup/memory/memory.limit_in_bytes
    fi
    BUILD_JOBS=$(build_jobs_for_resources "${CPU_NUM}" "${MEM_KB}" "${CGROUP_MEMORY_BYTES}")
fi
JOB_NUM="-j${BUILD_JOBS}"
# Prefer Ninja: it schedules the shared library targets much better than Make
# and overlaps the heavy Translation.cpp translation unit with the rest of the
# build, which cuts LLT build time substantially. Fall back to Make if absent.
CMAKE_GENERATOR_ARGS=()
BUILD_TOOL="make"
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GENERATOR_ARGS=(-G Ninja)
    BUILD_TOOL="ninja"
fi
ASAN="false"
COV="false"
PYASC_SETUP_CCACHE="ON"
PYASC_SETUP_CLANG_LLD="OFF"

# PR修改文件列表路径，通过 -f|--filelist 参数传入
# 用于分析修改内容，决定测试触发策略
PR_FILELIST=""

# C++测试目标模块
# 值为 "all" 时执行全量Lit测试
# 值为具体模块名（Adv/Basic/Core/External/Fwk）时执行该模块精准测试
CPP_TEST_TARGET="all"

# Python测试目标模块
# 值为 "all" 时执行全量pytest测试
# 值为具体模块名（language/adv等）时执行该模块精准测试
PYTHON_TEST_TARGET="all"

# 是否需要执行C++ Lit测试
# 由 analyze_pr_filelist() 函数根据PR文件分析结果决定
NEED_CPP_TEST="false"

# 是否需要执行Python UT测试
# 由 analyze_pr_filelist() 函数根据PR文件分析结果决定
NEED_PYTHON_TEST="false"

# 仅打印测试选择和命令，不执行构建或测试
DRY_RUN="false"

# 覆盖率构建回退到 GCC 时，两个体量巨大的翻译单元
# (Target/AscendC/Translation.cpp 与 Dialect/Asc/IR/Ops.cpp) 的模板实例化
# 会主导整个构建的关键路径。若镜像自带的 LLVM clang 可用，则仅用 clang
# 编译这两个翻译单元（不带 gcov 插桩），其余源码仍由 GCC 产出覆盖率。
# 当 PR 本身修改了对应文件时关闭该文件的 clang 加速，保证增量覆盖率准确。
HYBRID_CLANG=""
HYBRID_TRANSLATION=0
HYBRID_IR_OPS=0
HYBRID_LAUNCHER=""

# 扩展通过 experimental/<name>/test/ci.sh 自行委托构建和测试
EXTENSION_TEST_SCRIPTS=()
SELECTED_EXTENSION_SCRIPTS=()
for extension_test_script in "${CURRENT_DIR}"/../experimental/*/test/ci.sh; do
    if [[ -f "${extension_test_script}" ]]; then
        EXTENSION_TEST_SCRIPTS+=("${extension_test_script}")
    fi
done

# 测试跳过白名单配置
# 匹配以下类型的文件修改时不触发测试：
# - 文档类：docs/, *.md, *.txt（CMakeLists.txt 除外）, *.rst
# - 配置类：.github/, .gitignore, .clang-format, .gitattributes
# - 其他：LICENSE, README, CHANGELOG, images/, assets/
NO_TEST_WHITELIST=(
    "docs/"
    "LICENSE"
    "README"
    ".github/"
    ".gitignore"
    "*.md"
    "*.txt"
    "*.rst"
    "images/"
    "assets/"
    ".clang-format"
    ".gitattributes"
    "CHANGELOG"
    "CONTRIBUTING"
)

# 已知C++模块列表
# 对应 lib/Target/AscendC/{模块名}/ 目录下的源码
# 精准匹配后仅触发对应模块的Lit测试
KNOWN_CPP_MODULES=("Adv" "Basic" "Core" "External" "Fwk")

# 已知Python模块列表
# 对应 python/asc/{模块名}/ 目录下的源码
# 精准匹配后仅触发对应模块的pytest测试
KNOWN_PYTHON_MODULES=("language/adv" "language/basic" "language/core" "language/fwk" "lib/host" "lib/runtime" "codegen" "runtime")

# 扩展CI入口可复用核心C++构建目录（避免重复编译同一批核心库）。
# 仅对支持 --reuse-build-dir 的扩展生效。
REUSE_CORE_BUILD_EXTENSIONS=("te")

# 全量测试触发路径
# 修改以下路径下的文件会触发全量C++和Python测试：
# - 核心：lib/Dialect/, lib/TableGen/, include/, bin/
# - 构建及测试入口：CMakeLists.txt, cmake/, test/build_llt.sh
FULL_TEST_PATHS=(
    "lib/Dialect/Asc/IR/"
    "lib/Dialect/Asc/Transforms/"
    "lib/Dialect/EmitAsc/"
    "lib/TableGen/"
    "include/"
    "bin/"
    "CMakeLists.txt"
    "cmake/"
    "test/build_llt.sh"
)

function log() {
    local current_time=`date +"%Y-%m-%d %H:%M:%S"`
    echo "[$current_time] "$1
}

# 判断 PR 是否修改了指定文件；本地全量运行时视为未修改。
function pr_touches_file() {
    local needle="$1"
    [[ -z "${PR_FILELIST}" || ! -f "${PR_FILELIST}" ]] && return 1
    grep -qxF "${needle}" "${PR_FILELIST}"
}

# 生成覆盖率构建使用的编译器启动器：命中的重型翻译单元改由 clang 编译并
# 去掉 gcov 参数，其余翻译单元保持 GCC + ccache。脚本把 clang 路径和命中
# 文件固化进去，避免依赖 ninja 进程的额外环境变量。
function setup_hybrid_launcher() {
    [[ -z "${HYBRID_CLANG}" ]] && return 0

    cat > "${HYBRID_LAUNCHER}" <<EOF
#!/bin/bash
compiler="\$1"; shift
heavy=0
for arg in "\$@"; do
    case "\$arg" in
        */lib/Target/AscendC/Translation.cpp)
            [[ ${HYBRID_TRANSLATION} -eq 1 ]] && heavy=1 ;;
        */lib/Dialect/Asc/IR/Ops.cpp)
            [[ ${HYBRID_IR_OPS} -eq 1 ]] && heavy=1 ;;
    esac
done
if [[ \${heavy} -eq 1 ]]; then
    filtered=()
    for arg in "\$@"; do
        case "\$arg" in
            -fprofile-arcs|-ftest-coverage|-fprofile-update=*|--coverage) ;;
            *) filtered+=("\$arg") ;;
        esac
    done
    if command -v ccache >/dev/null 2>&1; then
        exec ccache "${HYBRID_CLANG}" "\${filtered[@]}"
    fi
    exec "${HYBRID_CLANG}" "\${filtered[@]}"
fi
if command -v ccache >/dev/null 2>&1; then
    exec ccache "\${compiler}" "\$@"
fi
exec "\${compiler}" "\$@"
EOF
    chmod +x "${HYBRID_LAUNCHER}"
}

# 检查文件是否在白名单中
# 参数：$1 - 文件路径
# 返回：0 - 在白名单中（跳过测试）
#       1 - 不在白名单中（继续分析）
function is_in_whitelist() {
    local file="$1"

    # CMake 构建文件需要继续分析测试范围。
    if [[ "${file##*/}" == "CMakeLists.txt" ]]; then
        return 1
    fi

    for pattern in "${NO_TEST_WHITELIST[@]}"; do
        if [[ "$file" == ${pattern}* ]] || [[ "$file" == ${pattern} ]]; then
            return 0
        fi
    done
    return 1
}

function extension_name_from_script() {
    basename "$(dirname "$(dirname "$1")")"
}

# 发现拥有CI入口的扩展；扩展目录中的文档不视为源码变更
function analyze_extension_filelist() {
    SELECTED_EXTENSION_SCRIPTS=()

    # 未传入 -f（本地全量运行）时才执行全部扩展；CI 期望传入文件列表但文件
    # 缺失时只跑核心全量测试，避免无谓地为每个扩展重建整棵工程。
    if [[ -z "${PR_FILELIST}" ]]; then
        SELECTED_EXTENSION_SCRIPTS=("${EXTENSION_TEST_SCRIPTS[@]}")
        return
    fi
    if [[ ! -f "${PR_FILELIST}" ]]; then
        log "Warning: PR file list ${PR_FILELIST} not found; skipping extension tests"
        return
    fi

    local file
    local extension_test_script
    local extension_name
    local extension_dir
    local selected_script
    local already_selected
    while IFS= read -r file || [[ -n "$file" ]]; do
        [[ -z "$file" ]] && continue
        if is_in_whitelist "$file" || [[ "$file" == experimental/*/docs/* ]]; then
            continue
        fi

        for extension_test_script in "${EXTENSION_TEST_SCRIPTS[@]}"; do
            extension_name=$(extension_name_from_script "${extension_test_script}")
            extension_dir="experimental/${extension_name}"
            if [[ "$file" != "${extension_dir}/"* ]]; then
                continue
            fi

            already_selected="false"
            for selected_script in "${SELECTED_EXTENSION_SCRIPTS[@]}"; do
                if [[ "${selected_script}" == "${extension_test_script}" ]]; then
                    already_selected="true"
                    break
                fi
            done
            if [[ "${already_selected}" == "false" ]]; then
                SELECTED_EXTENSION_SCRIPTS+=("${extension_test_script}")
                log "Info: Extension source modified: $file -> ${extension_name} tests required"
            fi
            break
        done
    done < "${PR_FILELIST}"
}

# 分析PR文件列表，决定测试触发策略
#
# 分析流程：
# 1. 白名单检查：CMakeLists.txt 继续分析，其余匹配白名单模式的文件跳过
# 2. 全量触发检查：匹配FULL_TEST_PATHS的文件触发全量测试
# 3. 精准匹配检查：
#    - C++：lib/Target/AscendC/{模块}/ 匹配到KNOWN_CPP_MODULES
#    - Python：python/asc/{模块}/ 匹配到KNOWN_PYTHON_MODULES
#    - 单模块精准测试，多模块触发全量
# 4. 公共文件检查：lib/Target/AscendC/*.cpp 非子目录文件触发全量
# 5. 未知源码兜底：未知路径触发全量测试（安全策略）
#
# 输出变量：
# - NEED_CPP_TEST：是否需要C++测试
# - CPP_TEST_TARGET：C++测试目标（all/模块名）
# - NEED_PYTHON_TEST：是否需要Python测试
# - PYTHON_TEST_TARGET：Python测试目标（all/模块名）
# - SELECTED_EXTENSION_SCRIPTS：需要执行的扩展CI入口
function analyze_pr_filelist() {
    local file_list="${PR_FILELIST}"

    CPP_TEST_TARGET="all"
    PYTHON_TEST_TARGET="all"
    NEED_CPP_TEST="false"
    NEED_PYTHON_TEST="false"
    analyze_extension_filelist
    local HAS_UNKNOWN_SOURCE="false"

    if [[ -z "${file_list}" ]] || [[ ! -f "${file_list}" ]]; then
        NEED_CPP_TEST="true"
        NEED_PYTHON_TEST="true"
        log "Info: No PR file list provided, running full tests"
        return
    fi

    local cpp_module_hits=()
    local python_module_hits=()
    local whitelist_hits=0
    local source_hits=0

    while IFS= read -r file || [[ -n "$file" ]]; do
        [[ -z "$file" ]] && continue

        if is_in_whitelist "$file"; then
            whitelist_hits=$((whitelist_hits + 1))
            continue
        fi

        for full_path in "${FULL_TEST_PATHS[@]}"; do
            if [[ "$file" == ${full_path}* ]]; then
                log "Info: Core path modified: $file -> full tests required"
                NEED_CPP_TEST="true"
                NEED_PYTHON_TEST="true"
                CPP_TEST_TARGET="all"
                PYTHON_TEST_TARGET="all"
                return
            fi
        done

        # 步骤1: 先精准匹配模块子目录
        local matched_cpp="false"
        local cpp_matched_module=""
        for module in "${KNOWN_CPP_MODULES[@]}"; do
            if [[ "$file" == lib/Target/AscendC/${module}/* ]]; then
                NEED_CPP_TEST="true"
                source_hits=$((source_hits + 1))
                cpp_module_hits+=("$module")
                cpp_matched_module="$module"
                matched_cpp="true"
                break
            fi
        done

        # 步骤2: lib/Target/AscendC 目录下的公共文件（非子目录）触发全量
        if [[ "$file" == lib/Target/AscendC/* ]] && [[ "$matched_cpp" == "false" ]]; then
            if [[ "$file" != lib/Target/AscendC/*/* ]]; then
                log "Info: Public source file in lib/Target/AscendC modified: $file -> full tests required"
                NEED_CPP_TEST="true"
                CPP_TEST_TARGET="all"
                PYTHON_TEST_TARGET="all"
                NEED_PYTHON_TEST="true"
                return
            else
                HAS_UNKNOWN_SOURCE="true"
                log "Warning: Unknown C++ source path: $file"
            fi
        fi

        local matched_python="false"
        local py_matched_module=""
        if [[ "$file" == python/asc/* ]]; then
            NEED_PYTHON_TEST="true"
            source_hits=$((source_hits + 1))
            matched_python="true"

            for module in "${KNOWN_PYTHON_MODULES[@]}"; do
                if [[ "$file" == python/asc/${module}* ]]; then
                    python_module_hits+=("$module")
                    py_matched_module="$module"
                    break
                fi
            done

            if [[ -z "${py_matched_module}" ]]; then
                HAS_UNKNOWN_SOURCE="true"
                log "Warning: Unknown Python source path: $file"
            fi
        fi

        if [[ "$file" == lib/* ]] || [[ "$file" == python/* ]]; then
            if [[ "${matched_cpp}" == "false" ]] && [[ "${matched_python}" == "false" ]]; then
                source_hits=$((source_hits + 1))
                HAS_UNKNOWN_SOURCE="true"
                log "Warning: Unknown source path: $file"
            fi
        fi

    done < "$file_list"

    log "Info: File analysis: whitelist=${whitelist_hits}, source=${source_hits}, unknown_source=${HAS_UNKNOWN_SOURCE}"

    if [[ "${HAS_UNKNOWN_SOURCE}" == "true" ]]; then
        log "Warning: Unknown source directory modified, triggering full tests for safety"
        CPP_TEST_TARGET="all"
        PYTHON_TEST_TARGET="all"
        NEED_CPP_TEST="true"
        NEED_PYTHON_TEST="true"
        return
    fi

    if [[ ${#cpp_module_hits[@]} -gt 0 ]]; then
        local unique_cpp=$(printf '%s\n' "${cpp_module_hits[@]}" | sort -u | tr '\n' ' ' | sed 's/ $//')
        local cpp_count=$(echo "$unique_cpp" | wc -w)
        if [[ "$cpp_count" -eq 1 ]]; then
            CPP_TEST_TARGET="$unique_cpp"
            log "Info: C++ precise test target: ${CPP_TEST_TARGET}"
        elif [[ "$cpp_count" -gt 1 ]]; then
            CPP_TEST_TARGET="all"
            log "Info: Multiple C++ modules modified (${unique_cpp}), full test"
        fi
    fi

    if [[ ${#python_module_hits[@]} -gt 0 ]]; then
        local unique_python=$(printf '%s\n' "${python_module_hits[@]}" | sort -u | tr '\n' ' ' | sed 's/ $//')
        local python_count=$(echo "$unique_python" | wc -w)
        if [[ "$python_count" -eq 1 ]]; then
            PYTHON_TEST_TARGET="$unique_python"
            log "Info: Python precise test target: ${PYTHON_TEST_TARGET}"
        elif [[ "$python_count" -gt 1 ]]; then
            PYTHON_TEST_TARGET="all"
            log "Info: Multiple Python modules modified (${unique_python}), full test"
        fi
    fi

    if [[ "${NEED_CPP_TEST}" == "false" ]] && [[ "${NEED_PYTHON_TEST}" == "false" ]] \
        && [[ ${#SELECTED_EXTENSION_SCRIPTS[@]} -eq 0 ]]; then
        log "Info: No source code changes detected, tests may be skipped"
    fi
}

function clean()
{
    if [[ -n "${BUILD_DIR}" ]];then
        rm -rf ${BUILD_DIR}
    fi

    if [[ -z "${TEST}" ]];then
        if [ -n "${OUTPUT_DIR}" ];then
            rm -rf ${OUTPUT_DIR}
        fi
    fi

    mkdir -p ${BUILD_DIR} ${OUTPUT_DIR}
}

function cmake_config()
{
    local extra_option="$1"
    log "Info: cmake config ${CUSTOM_OPTION} ${extra_option} ."
    cmake ../.. "${CMAKE_GENERATOR_ARGS[@]}" ${CUSTOM_OPTION} ${extra_option}
}

# 执行Python单元测试
#
# 测试策略：
# - PYTHON_TEST_TARGET=all：执行 $UT_PATH 全量pytest测试
# - PYTHON_TEST_TARGET=模块名：执行 $UT_PATH/{模块名}/ 精准pytest测试
# - 特殊处理：全量测试按 host 和非host 分组，lib/host 精准测试仅执行串行 host 测试
#
# 覆盖率支持：
# - COV=true：使用 coverage 模块生成覆盖率数据到 ${CURRENT_DIR}/cov_py/
# Auto-enable numeric dav_3510 end-to-end tests only for the documented compatible
# simulator. Another camodel or an NPU device does not make Model-backend tests
# capable of running dav-3510 kernels. Honors an explicit PYASC_SIM_E2E override.
function maybe_enable_numeric_e2e()
{
    if [[ -n "${PYASC_SIM_E2E}" ]]; then
        log "Info: PYASC_SIM_E2E already set (${PYASC_SIM_E2E}); honoring it."
        return
    fi
    local found=""
    local d
    local OLD_IFS="$IFS"; IFS=':'
    for d in ${LD_LIBRARY_PATH}; do
        case "$d" in
            *Ascend950PR_9599*|*dav_3510*)
                if [[ -n "$d" && -e "$d/libruntime_camodel.so" ]]; then
                    found="dav_3510 camodel sim ($d)"
                    break
                fi
                ;;
        esac
    done
    IFS="$OLD_IFS"
    if [[ -n "$found" ]]; then
        export PYASC_SIM_E2E=1
        log "Info: numeric e2e enabled (PYASC_SIM_E2E=1) — detected ${found}."
    else
        log "Info: numeric e2e skipped — no compatible dav_3510 camodel sim libs (set PYASC_SIM_E2E=1 to force)."
    fi
}

function run_python_ut()
{
    export PATH="$LLVM_INSTALL_PATH/bin:$PATH"
    maybe_enable_numeric_e2e

    local test_path="$UT_PATH"

    if [[ "${PYTHON_TEST_TARGET}" != "all" ]]; then
        test_path="$UT_PATH/${PYTHON_TEST_TARGET}"
        if [[ -d "${test_path}" ]]; then
            log "Info: Running precise Python UT: ${test_path}"
        else
            log "Warning: Test path ${test_path} not found, running full tests"
            test_path="$UT_PATH"
        fi
    else
        log "Info: Running full Python UT: ${test_path}"
    fi

    if [[ "${COV}" == "true" ]];then
        COV_DIR=${CURRENT_DIR}/cov_py
        SRC_DIR=$(python3 -c "import pkg_resources; print(pkg_resources.resource_filename('asc', ''))")
        log "Info: source directory is ${SRC_DIR}"

        # pytest-cov starts a collector inside every xdist worker and combines
        # their data afterwards, so the test suite can run in parallel without
        # losing coverage. host cases keep the serial group they had before.
        mkdir -p "${COV_DIR}"
        # pytest-cov honours COVERAGE_FILE in the controller and in every xdist
        # worker, so the combined data lands directly in COV_DIR. The first
        # invocation writes the file, the second one appends to it.
        export COVERAGE_FILE="${COV_DIR}/.coverage"
        # Install the plugins with the interpreter that runs pytest. The CI image
        # ships a bare pytest, and a bare `pip` may target a different prefix.
        python3 -m pip install "pytest==8.3.2" "pytest-xdist==3.6.1" "pytest-cov==5.0.0" \
            -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/
        if ! python3 -c "import xdist, pytest_cov"; then
            log "Error: pytest-xdist/pytest-cov are not importable by $(command -v python3)"
            exit 1
        fi
        if [[ "${PYTHON_TEST_TARGET}" == "lib/host" ]] \
            && [[ "${test_path}" == "$UT_PATH/lib/host" ]]; then
            python3 -m pytest -v "${test_path}" -n 1 -k "host" \
                --cov="$SRC_DIR" --cov-report= \
                -o cache_dir="${COV_DIR}/.pytest_cache"
        elif [[ "${PYTHON_TEST_TARGET}" != "all" ]] \
            && [[ "${PYTHON_TEST_TARGET}" != "lib/host" ]]; then
            python3 -m pytest -v "${test_path}" -n auto \
                --cov="$SRC_DIR" --cov-report= \
                -o cache_dir="${COV_DIR}/.pytest_cache"
        else
            python3 -m pytest -v "${test_path}" -n auto -k "not host" \
                --cov="$SRC_DIR" --cov-report= \
                -o cache_dir="${COV_DIR}/.pytest_cache"
            python3 -m pytest -v "${test_path}" -n 1 -k "host" \
                --cov="$SRC_DIR" --cov-append --cov-report= \
                -o cache_dir="${COV_DIR}/.pytest_cache"
        fi

        log "Info: coverage data directory is ${COV_DIR}"

        cd "${COV_DIR}"
        coverage report
        coverage html
    else
        if [[ "${PYTHON_TEST_TARGET}" == "lib/host" ]] && [[ "${test_path}" == "$UT_PATH/lib/host" ]]; then
            python3 -m pytest -v "${test_path}" -n 1 -k "host"
        elif [[ "${PYTHON_TEST_TARGET}" != "all" ]] && [[ "${PYTHON_TEST_TARGET}" != "lib/host" ]]; then
            python3 -m pytest -v "${test_path}" -n auto
        else
            python3 -m pytest -v "${test_path}" -n auto -k "not host"
            python3 -m pytest -v "${test_path}" -n 1 -k "host"
        fi
    fi
}

# 执行C++ Lit测试
#
# 测试策略：
# - CPP_TEST_TARGET=all：执行 make check-ascir 全量测试
# - CPP_TEST_TARGET=模块名：
#   1. 仅构建必要工具（ascir-opt, ascir-translate）
#   2. 运行对应模块的Lit测试文件（{模块名}.mlir 或 {模块名}/ 目录）
#   3. 若找不到对应测试文件，回退到全量测试
#
# 覆盖率支持：
# - COV=true：生成覆盖率数据到 ${BUILD_DIR}/coverage.info
function run_check_ascir()
{
    clean
    cd ${BUILD_DIR}
    if [[ -z "${LIT_INSTALL_PATH}" ]] || [[ ! -e "${LIT_INSTALL_PATH}" ]];then
        cmake_config "-DLLVM_PREFIX_PATH=${LLVM_INSTALL_PATH} -DLLVM_EXTERNAL_LIT=${LLVM_INSTALL_PATH}/bin/llvm-lit"
    else
        cmake_config "-DLLVM_PREFIX_PATH=${LLVM_INSTALL_PATH} -DLLVM_EXTERNAL_LIT=${LIT_INSTALL_PATH}/bin/lit"
    fi

    if [[ "${COV}" == "true" ]]; then
        export LLVM_PROFILE_FILE="${BUILD_DIR}/%p.profraw"
        log "Info: LLVM_PROFILE_FILE set to ${BUILD_DIR}/%p.profraw"
    fi

    if [[ "${CPP_TEST_TARGET}" == "all" ]]; then
        log "Info: Running full C++ Lit tests"
        ${BUILD_TOOL} ${JOB_NUM} check-ascir
    else
        log "Info: Running precise C++ Lit tests for: ${CPP_TEST_TARGET}"
        ${BUILD_TOOL} ${JOB_NUM} ascir-opt ascir-translate

        local test_base="${CURRENT_DIR}/../test/Target/AscendC"
        local test_file="${test_base}/${CPP_TEST_TARGET}.mlir"
        local test_dir="${test_base}/${CPP_TEST_TARGET}"

        if [[ -f "${test_file}" ]]; then
            lit -v "${test_file}" --param ascir_tools_dir=${BUILD_DIR}/bin
        elif [[ -d "${test_dir}" ]]; then
            lit -v "${test_dir}" --param ascir_tools_dir=${BUILD_DIR}/bin
        else
            log "Warning: Test path not found for ${CPP_TEST_TARGET}, running full tests"
            ${BUILD_TOOL} ${JOB_NUM} check-ascir
        fi
    fi

    cd ${CURRENT_DIR}

    if [[ "${COV}" == "true" ]];then
        cov_file=${BUILD_DIR}/coverage.info
        generate_coverage "${BUILD_DIR}" "${cov_file}"
        filter_coverage   "${cov_file}" "${cov_file}_filtered"
        generate_html     "${cov_file}_filtered" "${CURRENT_DIR}/cov_ascir"
    fi
}

# check clang/lld availability
check_clang_available() {
  if [[ "${PYASC_SETUP_CLANG_LLD}" == "ON" ]]; then
    if ! command -v clang >/dev/null 2>&1; then
      log "Error: clang not found, please install clang or run without --clang"
      exit 1
    fi
    if ! command -v clang++ >/dev/null 2>&1; then
      log "Error: clang++ not found, please install clang or run without --clang"
      exit 1
    fi
    if ! command -v lld >/dev/null 2>&1 && ! command -v ld.lld >/dev/null 2>&1; then
      log "Error: lld not found, please install lld or run without --clang"
      exit 1
    fi
    log "Info: clang/lld detected and available"
  fi
}

# detect compiler type
detect_compiler() {
  if [[ "${PYASC_SETUP_CLANG_LLD}" == "ON" ]]; then
    echo "clang"
  else
    echo "gcc"
  fi
}

# using lcov to generate coverage for cpp files
generate_coverage() {
  local _source_dir="$1"
  local _coverage_file="$2"

  if [[ -z "${_source_dir}" ]]; then
    log "Info: directory required to find coverage files"
    exit 1
  fi

  if [[ ! -d "${_source_dir}" ]]; then
    log "Info: directory is not exist, please check ${_source_dir}"
    exit 1
  fi

  if [[ -z "${_coverage_file}" ]]; then
    _coverage_file="coverage.info"
    log "Info: using default file name to generate coverage"
  fi

  local _path_to_gen="$(dirname ${_coverage_file})"
  if [[ ! -d "${_path_to_gen}" ]]; then
    mkdir -p "${_path_to_gen}"
  fi

  local compiler=$(detect_compiler)
  log "Info: detected compiler: ${compiler}"

  if [[ "${compiler}" == "clang" ]]; then
    generate_llvm_coverage "${_source_dir}" "${_coverage_file}"
  elif [[ "${compiler}" == "gcc" ]]; then
    generate_gcc_coverage "${_source_dir}" "${_coverage_file}"
  else
    log "Info: unknown compiler, trying gcc coverage generation"
    generate_gcc_coverage "${_source_dir}" "${_coverage_file}"
  fi
}

# generate coverage for gcc compiler
generate_gcc_coverage() {
  local _source_dir="$1"
  local _coverage_file="$2"

  \which lcov >/dev/null 2>&1
  if [[ $? -ne 0 ]]; then
    log "Info: lcov is required to generate coverage data, please install"
    exit 1
  fi

  local _path_to_gen="$(dirname ${_coverage_file})"
  if [[ ! -d "${_path_to_gen}" ]]; then
    mkdir -p "${_path_to_gen}"
  fi

  local lcov_ignore_errors=""
  local lcov_version=$(lcov --version 2>&1 | grep -oP 'version \K[0-9]+' | head -1)
  if [[ "${lcov_version}" -ge 2 ]]; then
    lcov_ignore_errors="mismatch,empty,inconsistent,negative,source,unused"
  else
    lcov_ignore_errors="source,graph"
  fi
  log "Info: lcov version ${lcov_version}, using ignore-errors: ${lcov_ignore_errors}"

  lcov -c -d "${_source_dir}" -o "${_coverage_file}" --rc geninfo_unexecuted_blocks=1 --ignore-errors ${lcov_ignore_errors}
  lcov -r "${_coverage_file}" "/home/jenkins/Ascend/ascend-toolkit/latest/*" -o "${_coverage_file}" --ignore-errors unused
  log "Info: generated coverage file ${_coverage_file}"
}

# generate coverage for clang compiler
generate_llvm_coverage() {
  local _source_dir="$1"
  local _coverage_file="$2"

  local llvm_profdata=""
  local llvm_cov=""

  if [[ "${PYASC_SETUP_CLANG_LLD}" == "ON" ]] && [[ -n "${CLANG_CMD}" ]]; then
    local clang_version=""
    if [[ "${CLANG_CMD}" == "clang" ]]; then
      clang_version=$(clang --version 2>&1 | grep -oP 'version \K[0-9]+' | head -1)
    else
      clang_version=$(echo "${CLANG_CMD}" | grep -oP 'clang-\K[0-9]+')
    fi
    log "Info: detected clang version: ${clang_version}"

    if [[ -n "${clang_version}" ]] && command -v llvm-profdata-${clang_version} >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-${clang_version}"
      llvm_cov="llvm-cov-${clang_version}"
      log "Info: using version-matched tools: ${llvm_profdata}"
    fi
  fi

  if [[ -z "${llvm_profdata}" ]]; then
    if command -v llvm-profdata >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata"
      llvm_cov="llvm-cov"
    elif command -v llvm-profdata-19 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-19"
      llvm_cov="llvm-cov-19"
    elif command -v llvm-profdata-18 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-18"
      llvm_cov="llvm-cov-18"
    elif command -v llvm-profdata-17 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-17"
      llvm_cov="llvm-cov-17"
    elif command -v llvm-profdata-16 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-16"
      llvm_cov="llvm-cov-16"
    elif command -v llvm-profdata-15 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-15"
      llvm_cov="llvm-cov-15"
    elif command -v llvm-profdata-14 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-14"
      llvm_cov="llvm-cov-14"
    elif command -v llvm-profdata-13 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-13"
      llvm_cov="llvm-cov-13"
    elif command -v llvm-profdata-12 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-12"
      llvm_cov="llvm-cov-12"
    elif command -v llvm-profdata-11 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-11"
      llvm_cov="llvm-cov-11"
    elif command -v llvm-profdata-10 >/dev/null 2>&1; then
      llvm_profdata="llvm-profdata-10"
      llvm_cov="llvm-cov-10"
    else
      log "Error: llvm-profdata not found, please install llvm package"
      exit 1
    fi
    log "Info: using system tools: ${llvm_profdata}"
  fi

  log "Info: using ${llvm_profdata} and ${llvm_cov} for coverage processing"

  local profdata_file="${_source_dir}/coverage.profdata"
  local profraw_files=$(find "${_source_dir}" -name "*.profraw" 2>/dev/null)

  if [[ -z "${profraw_files}" ]]; then
    log "Info: no .profraw files found in ${_source_dir}"
    exit 1
  fi

  log "Info: found .profraw files"

  ${llvm_profdata} merge -sparse ${profraw_files} -o "${profdata_file}"
  if [[ $? -ne 0 ]]; then
    log "Info: failed to merge profdata files"
    exit 1
  fi

  log "Info: generated profdata file ${profdata_file}"

  local temp_coverage="${_source_dir}/coverage_temp.info"
  rm -f "${temp_coverage}"

  for binary in "${_source_dir}/bin/ascir-opt" "${_source_dir}/bin/ascir-translate"; do
    if [[ -f "${binary}" ]]; then
      log "Info: exporting coverage for ${binary}"
      ${llvm_cov} export "${binary}" -instr-profile="${profdata_file}" -format=lcov >> "${temp_coverage}"
    fi
  done

  if [[ ! -f "${temp_coverage}" ]]; then
    log "Info: no coverage data exported"
    exit 1
  fi

  mv "${temp_coverage}" "${_coverage_file}"

  log "Info: generated coverage file ${_coverage_file}"
}

# filter out some unused directories or files
filter_coverage() {
  local _coverage_file="$1"
  local _filtered_file="$2"

  if [[ ! -f "${_coverage_file}" ]]; then
    log "Info: coverage data file required"
    exit 1
  fi

  \which lcov >/dev/null 2>&1
  if [[ $? -ne 0 ]]; then
    log "Info: lcov is required to generate coverage data, please install"
    exit 1
  fi

  local lcov_version=$(lcov --version 2>&1 | grep -oP 'version \K[0-9]+' | head -1)
  local lcov_filter_ignore=""
  if [[ "${lcov_version}" -ge 2 ]]; then
    lcov_filter_ignore="--ignore-errors unused"
  fi

  lcov --remove "${_coverage_file}" \
       '/usr/include/*' '/usr/local/include/*' \
       '*/llvm-install/*' '*/llvm/*' '*/mlir/*' \
       "${BUILD_DIR}/*" \
       -o "${_filtered_file}" ${lcov_filter_ignore}

  log "Info: Coverage statistics:"
  lcov --summary "${_filtered_file}" 2>&1 | grep -E "lines|functions"
}

# generate html report
generate_html() {
  local _filtered_file="$1"
  local _out_path="$2"

  \which genhtml >/dev/null 2>&1
  if [[ $? -ne 0 ]]; then
    log "Info: genhtml is required to generate coverage html report, please install"
    exit 1
  fi

  local _path_to_gen="$(dirname ${_out_path})"
  if [[ ! -d "${_out_path}" ]]; then
    mkdir -p "${_out_path}"
  fi
  genhtml "${_filtered_file}" -o "${_out_path}"
}

function run_core_cpp_tests() {
    if [[ "${DRY_RUN}" == "true" ]]; then
        log "Info: Dry run: core C++ Lit tests (${CPP_TEST_TARGET})"
    else
        run_check_ascir
    fi
}

function run_core_python_tests() {
    if [[ "${DRY_RUN}" == "true" ]]; then
        log "Info: Dry run: core Python UT (${PYTHON_TEST_TARGET})"
    else
        run_python_ut
    fi
}

function run_selected_extensions() {
    local extension_test_script
    local extension_name
    local extension_build_dir
    local coverage_file
    local args
    local reuse_core
    for extension_test_script in "${SELECTED_EXTENSION_SCRIPTS[@]}"; do
        extension_name=$(extension_name_from_script "${extension_test_script}")
        reuse_core="false"
        if [[ "${DRY_RUN}" != "true" ]] \
            && { [[ -f "${BUILD_DIR}/build.ninja" ]] || [[ -f "${BUILD_DIR}/Makefile" ]]; } \
            && [[ " ${REUSE_CORE_BUILD_EXTENSIONS[*]} " == *" ${extension_name} "* ]]; then
            reuse_core="true"
        fi
        if [[ "${reuse_core}" == "true" ]]; then
            extension_build_dir="${BUILD_DIR}"
            args=(--test "${TEST}" --build-dir "${extension_build_dir}" --reuse-build-dir)
        else
            extension_build_dir="${BUILD_DIR}/extensions/${extension_name}"
            args=(--test "${TEST}" --build-dir "${extension_build_dir}")
        fi
        if [[ "${DRY_RUN}" == "true" ]]; then
            args+=(--dry-run)
        fi
        log "Info: Delegating ${extension_name} tests to ${extension_test_script}"
        CUSTOM_OPTION="${CUSTOM_OPTION}" JOB_NUM="${JOB_NUM}" \
            LLVM_INSTALL_PATH="${LLVM_INSTALL_PATH}" LIT_INSTALL_PATH="${LIT_INSTALL_PATH:-}" \
            ASAN="${ASAN}" COV="${COV}" \
            PYASC_SETUP_CCACHE="${PYASC_SETUP_CCACHE}" \
            PYASC_SETUP_CLANG_LLD="${PYASC_SETUP_CLANG_LLD}" \
            bash "${extension_test_script}" "${args[@]}"

        if [[ "${COV}" == "true" ]] && [[ "${TEST}" != "python_ut" ]]; then
            coverage_file="${extension_build_dir}/coverage.info"
            if [[ "${DRY_RUN}" == "true" ]]; then
                log "Info: Dry run: ${extension_name} coverage at ${coverage_file}"
            else
                generate_coverage "${extension_build_dir}" "${coverage_file}"
                filter_coverage "${coverage_file}" "${coverage_file}_filtered"
                generate_html "${coverage_file}_filtered" "${CURRENT_DIR}/cov_${extension_name}"
            fi
        fi
    done
}

# 测试执行入口函数
#
# 执行逻辑：
# 1. 调用 analyze_pr_filelist() 分析PR文件和扩展CI入口
# 2. 根据TEST参数决定执行流程：
#    - TEST=lit：仅执行C++测试，无核心或扩展变更时 exit 200
#    - TEST=python_ut：仅执行Python测试，无核心或扩展变更时 exit 200
#    - TEST=all：执行全部测试，跳过部分不exit
#
# Exit Code：
# - 0：测试正常执行完成
# - 200：测试跳过（非错误状态）
# - 1：测试执行失败
function build_test() {
    analyze_pr_filelist

    local extension_names=()
    local extension_test_script
    for extension_test_script in "${SELECTED_EXTENSION_SCRIPTS[@]}"; do
        extension_names+=("$(extension_name_from_script "${extension_test_script}")")
    done
    local extension_decision="none"
    if [[ ${#extension_names[@]} -gt 0 ]]; then
        extension_decision="${extension_names[*]}"
    fi
    log "Info: Test decision: CPP=${NEED_CPP_TEST}(${CPP_TEST_TARGET}), Python=${NEED_PYTHON_TEST}(${PYTHON_TEST_TARGET}), Extensions=${extension_decision}"

    if [[ "${TEST}" == "lit" ]]; then
        if [[ "${NEED_CPP_TEST}" == "false" ]] && [[ ${#SELECTED_EXTENSION_SCRIPTS[@]} -eq 0 ]]; then
            log "Info: Skip C++ Lit test - no relevant source changes"
            exit 200
        fi
        if [[ "${NEED_CPP_TEST}" == "true" ]]; then
            run_core_cpp_tests
            log "Info: test check-ascir completed."
        fi
        run_selected_extensions
    elif [[ "${TEST}" == "python_ut" ]]; then
        if [[ "${NEED_PYTHON_TEST}" == "false" ]] && [[ ${#SELECTED_EXTENSION_SCRIPTS[@]} -eq 0 ]]; then
            log "Info: Skip Python UT test - no relevant source changes"
            exit 200
        fi
        if [[ "${NEED_PYTHON_TEST}" == "true" ]]; then
            run_core_python_tests
            log "Info: test run_python_ut completed."
        fi
        run_selected_extensions
    else
        if [[ "${NEED_CPP_TEST}" == "true" ]]; then
            run_core_cpp_tests
        else
            log "Info: Skip C++ Lit test - no relevant source changes"
        fi
        if [[ "${NEED_PYTHON_TEST}" == "true" ]]; then
            run_core_python_tests
        else
            log "Info: Skip Python UT test - no relevant source changes"
        fi
        run_selected_extensions
        log "Info: test all completed."
    fi
}


require_option_value() {
    local opt="$1"
    local argc="$2"
    local val="${3:-}"
    if [[ "${argc}" -lt 2 || -z "${val}" || "${val}" == -* ]]; then
        log "Error: Option ${opt} requires a non-empty value"
        exit 1
    fi
}

TEST="all"
while [[ $# -gt 0 ]]; do
    case $1 in
    -f|--filelist)
        require_option_value "$1" "$#" "${2:-}"
        PR_FILELIST="$2"
        shift 2
        ;;
    --check-ascir)
        TEST="lit"
        shift
        ;;
    --clang)
        PYASC_SETUP_CLANG_LLD="ON"
        shift
        ;;
    --llvm_install_path)
        require_option_value "$1" "$#" "${2:-}"
        LLVM_INSTALL_PATH="$2"
        shift 2
        ;;
    --lit_install_path)
        require_option_value "$1" "$#" "${2:-}"
        LIT_INSTALL_PATH="$2"
        shift 2
        ;;
    --run_python_ut)
        TEST="python_ut"
        shift
        ;;
    --asan)
        ASAN="true"
        shift
        ;;
    --cov)
        COV="true"
        shift
        ;;
    --dry-run)
        DRY_RUN="true"
        shift
        ;;
    -h|--help)
        cat <<'EOF'
Usage: bash test/build_llt.sh [options]
  -f, --filelist PATH       Select tests from changed files.
  --check-ascir            Select C++ Lit tests.
  --run_python_ut          Select Python unit tests.
  --llvm_install_path PATH Set the LLVM installation directory.
  --lit_install_path PATH  Set the Lit installation directory.
  --clang                  Use Clang and LLD.
  --asan                   Enable AddressSanitizer.
  --cov                    Enable coverage.
  --dry-run                Show selected tests without running them.
  -h, --help               Show this help.
EOF
        exit 0
        ;;
    *)
        printf 'Error: Unknown argument: %s (use --help)\n' "$1" >&2
        exit 1
        ;;
    esac
done

PYBIND11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
CUSTOM_OPTION="-DASCIR_LLT_TEST=ON -DCMAKE_INSTALL_PREFIX=${OUTPUT_DIR} -Dpybind11_DIR=${PYBIND11_DIR}"

if [[ -n "${PR_FILELIST}" ]]; then
    if [[ -f "${PR_FILELIST}" ]]; then
        log "Info: PR file list from ${PR_FILELIST}:"
        cat "${PR_FILELIST}"
        log "Info: Analyzing PR file list for precise testing..."
    else
        log "Warning: PR file list file ${PR_FILELIST} not found, running full tests"
    fi
fi

if [[ -z "${LLVM_INSTALL_PATH}" ]] || [[ ! -e "${LLVM_INSTALL_PATH}" ]];then
    log "Error: --llvm_install_path need to be set or LLVM_INSTALL_PATH: ${LLVM_INSTALL_PATH} is not exsit."
    exit 1
fi

if [[ -z "${LIT_INSTALL_PATH}" ]] || [[ ! -e "${LIT_INSTALL_PATH}" ]];then
    if [[ "${TEST}" != "python_ut" ]];then
        log "Warning: --lit_install_path need to be set, otherwise it will use default path: ${LLVM_INSTALL_PATH},\
            please make sure lit exsit at default path!"
    fi
fi

if [[ "${ASAN}" == "true" ]];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCIR_ASAN=true"
fi

if [[ "${COV}" == "true" ]];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCIR_COVERAGE=true"
fi

# Prefer the clang/lld bundled with the selected LLVM. Clang compiles the very
# large generated TypeSwitch in Target/AscendC/Translation.cpp several times
# faster than GCC and lld keeps the links short. Coverage builds additionally
# need clang's profile runtime (libclang_rt.profile*.a); when the LLVM package
# omits compiler-rt, keep GCC so the instrumented link still succeeds. This
# only affects the LLT C++ build; set PYASC_LLT_USE_GCC=1 to force GCC.
use_clang="false"
if [[ "${PYASC_LLT_USE_GCC:-0}" != "1" ]] && [[ "${PYASC_SETUP_CLANG_LLD}" != "ON" ]] \
    && [[ -x "${LLVM_INSTALL_PATH}/bin/clang++" ]] \
    && { command -v lld >/dev/null 2>&1 || command -v ld.lld >/dev/null 2>&1; }; then
    use_clang="true"
    if [[ "${COV}" == "true" ]]; then
        clang_resource_dir=$("${LLVM_INSTALL_PATH}/bin/clang++" -print-resource-dir 2>/dev/null)
        if [[ -z "${clang_resource_dir}" ]] \
            || ! ls "${clang_resource_dir}"/lib/*/libclang_rt.profile*.a >/dev/null 2>&1; then
            log "Info: clang profile runtime not found under ${clang_resource_dir:-<unknown>}; using GCC for coverage build"
            use_clang="false"
        fi
    fi
fi
if [[ "${use_clang}" == "true" ]]; then
    log "Info: using clang/lld from ${LLVM_INSTALL_PATH}"
    export PATH="${LLVM_INSTALL_PATH}/bin:${PATH}"
    PYASC_SETUP_CLANG_LLD="ON"
fi

check_clang_available

# Coverage instrumentation forces GCC when the LLVM bundle lacks compiler-rt.
# In that case let clang compile only the two enormous TUs, which dominate the
# critical path, while every other TU keeps gcov coverage. Skip a file when the
# PR touches it so incremental coverage for that file stays accurate.
if [[ "${COV}" == "true" ]] && [[ "${use_clang}" != "true" ]] \
    && [[ "${PYASC_SETUP_CLANG_LLD}" != "ON" ]] \
    && [[ "${PYASC_LLT_USE_GCC:-0}" != "1" ]] \
    && [[ -x "${LLVM_INSTALL_PATH}/bin/clang++" ]]; then
    HYBRID_CLANG="${LLVM_INSTALL_PATH}/bin/clang++"
    if ! pr_touches_file "lib/Target/AscendC/Translation.cpp"; then
        HYBRID_TRANSLATION=1
    fi
    if ! pr_touches_file "lib/Dialect/Asc/IR/Ops.cpp"; then
        HYBRID_IR_OPS=1
    fi
    if [[ ${HYBRID_TRANSLATION} -eq 0 ]] && [[ ${HYBRID_IR_OPS} -eq 0 ]]; then
        HYBRID_CLANG=""
    else
        HYBRID_LAUNCHER=$(mktemp /tmp/pyasc_hybrid_launcher.XXXXXX.sh)
        setup_hybrid_launcher
        trap 'rm -f "${HYBRID_LAUNCHER}"' EXIT
        CUSTOM_OPTION="${CUSTOM_OPTION} -DCMAKE_CXX_COMPILER_LAUNCHER=${HYBRID_LAUNCHER} -DASCIR_CCACHE=OFF"
        log "Info: coverage keeps GCC for most TUs; clang compiles heavy TUs without instrumentation (Translation=${HYBRID_TRANSLATION}, AscIR/Ops=${HYBRID_IR_OPS})"
    fi
fi

if [[ "${PYASC_SETUP_CCACHE}" == "ON" ]] && [[ -z "${HYBRID_LAUNCHER}" ]];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCIR_CCACHE=ON"
fi

if [[ "${PYASC_SETUP_CLANG_LLD}" == "ON" ]];then
    CUSTOM_OPTION="${CUSTOM_OPTION}
    -DCMAKE_C_COMPILER=clang
    -DCMAKE_CXX_COMPILER=clang++
    -DCMAKE_LINKER=lld
    -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld
    -DCMAKE_MODULE_LINKER_FLAGS=-fuse-ld=lld
    -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld"
fi

if [[ "${PYASC_SETUP_CLANG_LLD}" == "ON" ]]; then
    build_compiler="clang"
else
    build_compiler="gcc"
fi
log "Info: LLT build: cpus=${CPU_NUM}, jobs=${JOB_NUM}, generator=${BUILD_TOOL}, compiler=${build_compiler}"

build_test
