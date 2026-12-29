#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -e
set -o pipefail

echo "start run test case, please wait ..."

export PYASC_SETUP_EXPERIMENTAL=1
export ASCEND_GLOBAL_LOG_LEVEL=2
export ASCEND_SLOG_PRINT_TO_STDOUT=0

source /usr/local/Ascend/cann/set_env.sh
obs_base="https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/${obs_path}/${package_name}"
wget -O "pyasc-1.1.1+ge7eeb79-cp311-cp311-linux_aarch64.whl" ${obs_base}
/opt/conda/bin/python3.11 -m pip install --force-reinstall --quiet pyasc-1.1.1+ge7eeb79-cp311-cp311-linux_aarch64.whl
/opt/conda/bin/python3.11 -m pip install pyyaml --disable-pip-version-check
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
bash test/run_presmoke_npu_test.sh 2>&1 | tee -a ./run_test.log

# 仿真用例（matmul / vadd）原先在 compile 阶段执行，现移到 PreSmoke。
# PreSmoke 镜像与 compile 镜像的 CANN 布局不同，这里按候选路径探测
# libruntime_camodel.so；找不到时写入 ERROR，避免仿真验证被静默跳过。
# 仿真输出通过 tee -a 同时写入控制台和 run_test.log，保证 4_smoke executor
# 日志中可见；失败时写入 ERROR: 标记，由脚本末尾统一扫描 run_test.log 的
# 关键词判定，不单独返回错误码。
# 标记统一使用 "ERROR:" 前缀，与末尾 grep -w -e "ERROR:" 规则对齐。
run_simulator_tests() {
    local camodel_lib=""
    local candidate

    # pyasc 安装在 /opt/conda/bin/python3.11，确保仿真用例用同一解释器。
    if [[ -x /opt/conda/bin/python3.11 ]]; then
        export PATH="/opt/conda/bin:${PATH}"
    fi

    for candidate in \
        "${ASCEND_HOME_PATH:-}/tools/simulator/Ascend910B1/lib" \
        "/usr/local/Ascend/cann/tools/simulator/Ascend910B1/lib" \
        "/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascend910B1/lib"; do
        if [[ -f "${candidate}/libruntime_camodel.so" ]]; then
            camodel_lib="${candidate}"
            break
        fi
    done

    if [[ -z "${camodel_lib}" ]]; then
        echo "ERROR: libruntime_camodel.so not found, simulator model tests cannot run" >> ./run_test.log
        echo "       searched:" >> ./run_test.log
        echo "         ${ASCEND_HOME_PATH:-}/tools/simulator/Ascend910B1/lib" >> ./run_test.log
        echo "         /usr/local/Ascend/cann/tools/simulator/Ascend910B1/lib" >> ./run_test.log
        echo "         /usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascend910B1/lib" >> ./run_test.log
        return 0
    fi

    echo "[INFO] simulator model tests using ${camodel_lib}" >> ./run_test.log
    export LD_LIBRARY_PATH="${camodel_lib}:${LD_LIBRARY_PATH:-}"
    # tee -a 让输出同时出现在控制台和 run_test.log。脚本已开启 pipefail，
    # 因此左侧失败会被管道退出码捕获，进而写入 ERROR: 标记。
    bash test/run_presmoke_model_test.sh 2>&1 | tee -a ./run_test.log || \
        echo "ERROR: simulator model tests failed" >> ./run_test.log
}

run_simulator_tests

# 打包plog
mkdir -p /root/ascend
slog_name="slog.tar.gz"
tar -zcf slog.tar.gz -C /root/ascend log

date_time=$(date +%Y%m%d.%H%M%S)
mkdir -p ./npu_log
npu-smi info  2>&1 | tee ./npu_log/npu_info.log
if grep "dcmi module initialize failed" "./npu_log/npu_info.log";then
  echo "$date_time : dcmi module initialize failed" >> ./npu_log/`date +%Y%m%d`.log
  exit 1
fi
if grep -w -e "FAIL" -e "errors" -e "fail" -e "failed" -e "error" -e "ERROR:" -e "Error" -e "error:" "./run_test.log"; then
  echo "$date_time : run test case failed"
  exit 1
fi
