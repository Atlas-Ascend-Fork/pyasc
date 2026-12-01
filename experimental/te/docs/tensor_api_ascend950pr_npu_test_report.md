<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Tensor API Ascend950PR 端到端测试报告 / End-to-End Test Report

测试日期 / Date：2026-11-10

## 1. 摘要 / Executive summary

本次测试在真实 Ascend950PR NPU 上完成，执行后端为 `Backend.NPU`，实际 SoC 为 `Ascend950PR_9579`，未使用 Model 仿真或 `libruntime_camodel.so`，且 `PYASC_DRY_RUN=0`。仓库中的 23 个 Tensor API 样例数值入口全部执行，原始数值场景为 23/23 通过，共完成 61 组 NumPy 断言并检查 150019 个输出元素。生成代码的原生 Tensor API 表面检查也为 23/23 通过；样例 21 额外确认仅 AIV0 打印两份完整、有序的 16×16 tile，共 512 个元素与输入完全一致。

扩展精度测试对每个样例尝试 10 组数据，实际记录 603 组断言和 1497551 个输出元素。20 个样例完全通过原断言。样例 13、14、15 分别有 6、1、1 组连续浮点输入触发零容差断言失败；所有已记录差异均满足 `|actual - reference| <= 1e-3 + 1e-3 × |reference|`。这些失败被保留并列出，没有通过修改样例容差来消除。

性能测试为每个样例执行 3 次预热和 20 次测量，共解析 640 次受测 kernel launch。23/23 性能运行均成功，且测量期间继续执行原数值断言。动态 GEMM 的独立 Native C++ 与 DSL 配对测试生成了完全相同的 880 字节 `.text`，4 种形状各 20 次测量的 Native/DSL 中位设备时长比为 0.9994–1.0093。

All tests reported here ran on a physical Ascend950PR, not on the Model simulator. The shipped numerical scenarios passed for all 23 samples. Extended testing preserved three samples' strict zero-tolerance failures on continuous inputs instead of hiding them by relaxing assertions. Device profiling succeeded for every sample and covered 640 measured launches. For the paired dynamic GEMM, native C++ and DSL produced byte-identical machine code and nearly identical median small-kernel latencies; this result is scoped to that kernel and is not a claim of API-wide performance parity.

| 项目 Item | 结果 Result |
| --- | --- |
| 原始功能与数值 / Shipped functionality and numerics | 23/23 通过；61 组断言；150019 个输出元素 |
| 生成代码与设备打印 / Generated source and device print | 23/23 原生表面检查通过；样例 21 的 512 个打印元素完全匹配 |
| 扩展精度 / Extended numerics | 20/23 全部通过；13、14、15 保留严格相等失败，观测误差均在 1e-3 组合容差内 |
| 设备性能采集 / Device profiling | 23/23 运行成功；3 次预热、20 次测量；640 次受测 launch |
| Native/DSL 动态 GEMM | `.text` 均为 880 字节且 SHA-256 相同；4 形状逐对数值与设备时间检查通过 |

## 2. 环境与真实性 / Environment and hardware evidence

| 项目 Item | 本次测试值 Tested value |
| --- | --- |
| pyasc 提交 / Commit | `488407af1d91ef1837485b958c0090ef52c8b5d0` |
| 分支 / Branch | `feature/te-extension` |
| NPU | Ascend950PR，device 0，`npu-smi` Health=OK |
| 实际 SoC / Runtime SoC | `Ascend950PR_9579` |
| Tensor API 编译目标 / Codegen target | `dav-3510` |
| 驱动与固件 / Driver and firmware | `25.7.rc1.10`；Firmware `9.0.0.110.220` |
| CANN | 9.3.0，inner version `V100R001C13B046`，timestamp `20261104_000324968` |
| BiSheng | `/home/developer/Ascend/cann-9.3.0/bin/bisheng`，clang 15.0.5 |
| Profiler | `mindstudio-profiler 26.3.0.dev202611040100` |
| LLVM | 本轮实际构建使用 `/workspace/LLVM-22.1.8-Linux-X64`，即 22.1.8；未混入 LLVM 19 结果 |
| asc-devkit | `/tmp/opencode/asc-devkit`，commit `d5b54b82acc593953a35ce4d8e55df85d4ad02d2` |
| Python 与数值依赖 | Python 3.12.9，NumPy 1.26.4，pyasc 0.2.0 |
| 运行隔离 | 每样例独立进程、编译缓存和 IR/Ascend C 转储；`PYASC_DRY_RUN=0` |
| 仿真排除 | `runtime_is_model=false`；预加载仅为 `libgomp.so.1`，未加载 camodel |

每个样例测试结果 JSON 都记录 `soc=Ascend950PR_9579`、`device_id=0`、`device_count=1` 和 `runtime_is_model=false`。输入通过 pyasc 原生 runtime 从 NumPy 主机内存复制到设备，kernel 在设备上执行并同步，再将输出复制回主机进行 NumPy 校验。因此，主机侧 NumPy 只负责输入生成和参考计算，并不替代设备执行。

The runtime evidence explicitly identifies one physical NPU and excludes the simulator. NumPy staging is used only for host-to-device and device-to-host transfer and for reference checks. Compilation, launch, synchronization, output generation, and profiling all involve the real device path.

## 3. 方法 / Methodology

### 3.1 功能与精度 / Functionality and numerical accuracy

原始测试复用每个样例的 kernel、输入规模、参考计算和 NumPy 断言。对于入口固定为 Model 的样例，独立驱动在调用其数值场景前选择 NPU；对于 25–27，驱动按源码复现同一 launch 序列，但将后端选择改为 NPU。没有修改仓库中的样例源码。除数值断言外，还对转储的 `ascir.mlir` 和 `ascendc.cpp` 执行项目原有的原生 Tensor API、调试 ABI、MIX handoff 和打印调用检查。

扩展测试以 1009 为步长偏移随机种子。对 17 个适用的 GEMM/copy 样例，将整数输入替换为同区间连续均匀浮点输入，以覆盖舍入和累加顺序敏感性；INT8、依赖精确中间值的 MLP/GM/MIX 场景、设备打印及原有连续随机向量输入保留其数据契约。样例 25 每组数据包含 160 个逻辑用例，因此 10 组共执行 1600 个逻辑用例，并继续检查尾数、别名、填充和 GM guard。

表中的“不同元素”是所有已执行断言中数值不相等元素的总数。“最大相对误差”仅在参考值非零处计算。零容差断言在某组数据失败时保持原控制流，因此动态样例 13 会停止该组后续形状；603 是实际执行的断言数，而不是将未执行部分也计为通过的 610。

The extended runs use shifted seeds and, where semantically valid, continuous floating-point inputs rather than exactly representable integers. Original assertions remain active. Error metrics are aggregated only over assertions that actually ran, which explains the total of 603 checks. No failed extended case is counted as a pass.

### 3.2 性能 / Performance

性能阶段先完成原始正确性检查，再按函数及 `Constexpr` specialization 保存编译产物，避免重复 BiSheng 编译。每次 launch 仍采用样例原有的注册、执行、同步和注销生命周期，不依赖强制打开的持久函数句柄 cache。每个样例预热 3 次、测量 20 次。`msprof` 使用 `task-time=on`、`runtime-api=on` 和 `aic-metrics=PipeUtilization`，设备数值取自 `op_summary` CSV 的 `Task Duration(us)`。

“设备总时长”是一个完整样例场景内各 kernel profiler duration 之和。样例 13 的场景包含 4 种形状，样例 25 包含两种 dtype 的 4 个 kernel，样例 18、26、27 各包含 2 个 kernel。该求和不包含 kernel 之间的主机间隙，也不等于流上端到端 elapsed time。“主机场景”包括输入生成、NumPy 参考、断言、H2D/D2H、Python/JIT 对象开销和 launch，仅作为补充观察，不能当作 kernel throughput。P95 是 20 个样本的描述统计，不代表长期尾时延保证。

The profiler-based methodology separates compilation from measured execution while preserving the stock launch lifecycle. Device sums are useful for comparing identical scenarios, but they are neither end-to-end wall time nor peak-throughput measurements. The host scenario column intentionally includes reference computation and data movement and must not be interpreted as device latency.

## 4. 功能与精度结果 / Functional and numerical results

| 样例 Sample | 覆盖 Coverage | 数据组 Datasets | 断言 Checks | 不同元素 Diff. | 最大绝对误差 Max abs | 最大相对误差 Max rel | 原始 Stock | 扩展 Extended |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 06 | FP16 GEMM，16×16×16 | 10 | 10 | 1 | 0.03125 | 0.000951475 | 通过 Pass | 通过 Pass |
| 06a | Layout algebra GEMM，16×16×16 | 10 | 10 | 1 | 0.03125 | 0.000951475 | 通过 Pass | 通过 Pass |
| 07 | FP16 GEMM + bias，16×16×16 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 08 | FP16 GEMM + ReLU，16×16×16 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 09 | 双缓冲 GEMM / double-buffered，16×64×16 | 10 | 10 | 1 | 6.10352e-05 | 0.000581734 | 通过 Pass | 通过 Pass |
| 10 | NT 布局 GEMM / transposed B，16×16×16 | 10 | 10 | 1 | 0.00195312 | 0.000652742 | 通过 Pass | 通过 Pass |
| 11 | FP32 GEMM，16×16×16 | 10 | 10 | 636 | 1.14441e-05 | 0.000233375 | 通过 Pass | 通过 Pass |
| 12 | INT8 GEMM → INT32，16×32×32 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 13 | 动态 GEMM：16³、16×32×16、32×16×32、17×19×23 | 10 | 33 | 6 | 0.03125 | 0.000951475 | 通过 Pass | 原断言失败 Fail（6 组数据）；观测值均在 1e-3 容差内 |
| 14 | Constexpr / implicit tensor GEMM，16³ | 10 | 10 | 1 | 0.03125 | 0.000951475 | 通过 Pass | 原断言失败 Fail（1 组数据）；观测值均在 1e-3 容差内 |
| 15 | Layout algebra host checks + GEMM，16³ | 10 | 10 | 1 | 0.015625 | 0.000576369 | 通过 Pass | 原断言失败 Fail（1 组数据）；观测值均在 1e-3 容差内 |
| 16 | GM→UB→UB→GM identity，16×16 FP16 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 17 | GEMM + fixpipe ReLU，16³ | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 18 | 两层 MLP / two kernels，16³ | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 19 | MIX GM→L1→UB→GM，32×32 FP32 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 20 | GEMM + L0C→GM，16³ | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 21 | Native device print + identity，16×16 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 22 | Advanced copy/join/wait/mmad，16³ | 10 | 10 | 2 | 0.0625 | 0.000796178 | 通过 Pass | 通过 Pass |
| 23 | BF16 GEMM → FP32，16³ | 10 | 10 | 97 | 3.05176e-05 | 2.33387e-06 | 通过 Pass | 通过 Pass |
| 24 | Host factories + identity，16×16 | 10 | 10 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 25 | 6 种向量运算；每组数据 160 cases，FP16/FP32 | 10 | 340 | 178 | 4.76837e-07 | 1.19004e-07 | 通过 Pass | 通过 Pass |
| 26 | 32³ GEMM + bias/scale，Cube→GM→Vector | 10 | 20 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |
| 27 | 3 个 32³ GEMM epilogue + 3 个 L1 handoff | 10 | 20 | 0 | 0 | 0 | 通过 Pass | 通过 Pass |

原始场景中，只有样例 25 的 f32 除法出现 36 个非完全相等元素，最大绝对误差为 `2.384185791015625e-07`，满足其一个 ULP 量级的相对容差；其余原始输出均与参考完全一致。扩展输入揭示了常规舍入差异。样例 11 的最大绝对误差虽然为 `1.14441e-05`，但其原断言同时使用 `rtol=1e-5` 和 `atol=1e-5`，因此仍按原标准通过。样例 13、14、15 的零容差断言原本由可精确表示的整数输入支撑，连续输入上的差异说明结果对累加和舍入敏感；现有数据不足以把它归因于硬件缺陷，也不足以继续承诺任意 FP16 输入 bit-equal。

The shipped cases are exact except for the documented f32 division behavior in sample 25. Continuous inputs expose small accumulation and rounding differences in several GEMMs. The strict failures in samples 13, 14, and 15 are real test outcomes, but all observed mismatches remain within the stated 1e-3 combined tolerance. They should be treated as a precision-boundary finding, not concealed and not overinterpreted as proof of a hardware bug.

样例 21 除 identity 输出断言外，还通过了完整设备流检查：仅 AIV0 产生受保护打印，两个 `print_tensor` 各输出 256 个元素，顺序和内容都与确定性输入匹配。样例 20 的数值结论仅覆盖文档所述的 L0C→GM 路径，不把编译专用 `CopyL0C2L1` 或被拒绝的裸 `CopyL0C2UB` 负例计作数值执行成功。

## 5. 设备性能结果 / Device performance results

“通过”在本节表示 profiler 采集、launch 和数值断言成功，并不表示达到预设性能指标。样例均为教学用小 tile，以下时间主要反映短 kernel 延迟和固定开销，不能用于推算 950PR 峰值算力。

| 样例 Sample | Kernel/场景 | 测量 launches | 设备总时长中位/us | 设备总时长 P95/us | 最小–最大/us | 主机场景中位/ms |
| --- | --- | --- | --- | --- | --- | --- |
| 06 | 1 | 20 | 3.982 | 4.022 | 3.764–4.036 | 0.666 |
| 06a | 1 | 20 | 3.767 | 4.012 | 3.658–4.033 | 0.657 |
| 07 | 1 | 20 | 3.827 | 4.043 | 3.697–4.050 | 0.743 |
| 08 | 1 | 20 | 4.131 | 4.458 | 3.888–4.558 | 0.669 |
| 09 | 1 | 20 | 4.103 | 4.256 | 4.013–4.327 | 0.701 |
| 10 | 1 | 20 | 3.875 | 4.018 | 3.767–4.241 | 0.709 |
| 11 | 1 | 20 | 3.814 | 4.174 | 3.714–4.224 | 0.701 |
| 12 | 1 | 20 | 3.679 | 4.021 | 3.558–4.027 | 0.674 |
| 13 | 4 | 80 | 6.340 | 6.566 | 6.289–6.628 | 1.428 |
| 14 | 1 | 20 | 3.710 | 3.875 | 3.505–3.914 | 0.975 |
| 15 | 1 | 20 | 3.566 | 3.758 | 3.443–3.973 | 0.672 |
| 16 | 1 | 20 | 3.117 | 3.481 | 3.024–3.542 | 0.571 |
| 17 | 1 | 20 | 3.716 | 3.792 | 3.503–3.821 | 3.683 |
| 18 | 2 | 40 | 7.197 | 7.622 | 6.824–7.706 | 6.917 |
| 19 | 1 | 20 | 4.522 | 4.736 | 4.351–4.757 | 0.593 |
| 20 | 1 | 20 | 3.440 | 3.549 | 3.308–3.567 | 3.552 |
| 21 | 1 | 20 | 301234.667 | 301244.179 | 301218.139–301244.186 | 348.562 |
| 22 | 1 | 20 | 3.793 | 3.842 | 3.659–3.901 | 3.981 |
| 23 | 1 | 20 | 3.561 | 3.624 | 3.435–3.629 | 3.608 |
| 24 | 1 | 20 | 3.186 | 3.300 | 3.070–3.428 | 0.571 |
| 25 | 4 | 80 | 93.605 | 93.829 | 93.372–93.981 | 3.315 |
| 26 | 2 | 40 | 7.194 | 7.529 | 7.032–7.630 | 1.288 |
| 27 | 2 | 40 | 13.330 | 13.753 | 13.068–13.864 | 1.449 |

非打印单 kernel 样例的中位 profiler duration 为 3.117–4.522 µs。样例 25 的 93.605 µs 是两种 dtype 共 4 个 kernel 的求和；样例 13 的 6.340 µs 是 4 种形状求和。样例 21 的中位设备时间为 301.235 ms，完整设备打印和调试 FIFO/主机消费占主导地位，不能与普通 identity copy 或其他 kernel 直接比较。样例 26 和 27 的 tile 数、同步及数据路径不同，也不能仅凭本表宣称 MIX 相对 GM baseline 的加速或回退。

Most non-printing single-kernel samples have a median profiler duration of 3.117–4.522 µs. These are tiny teaching workloads, so the figures describe latency rather than sustainable throughput. Sample 21 is deliberately isolated from performance comparisons because full-tile native printing dominates its roughly 301 ms device time. Multi-kernel values are sums over the stated scenario and exclude host gaps.

## 6. Native C++ 与 DSL 配对动态 GEMM / Paired native and DSL dynamic GEMM

该测试使用 `experimental/te/benchmarks/dynamic_gemm/native.cpp` 的独立 Native C++ 实现和样例 13 的 DSL kernel，保持算法、布局、同步、编译选项、形状和输入一致。每种形状先验证两种实现，再分别预热 3 对、测量 20 对；每次受测 launch 都执行精确 NumPy 输出检查。编译时间是单次观察值，设备时间来自同一轮 `msprof` 采集。

| 实现 Implementation | 编译/s | .text bytes | SHA-256 |
| --- | --- | --- | --- |
| native | 5.125 | 880 | 215f5381fc7b951ca3b750defec9db3febfe10b226f258b435ae3ea2124d899d |
| dsl | 5.166 | 880 | 215f5381fc7b951ca3b750defec9db3febfe10b226f258b435ae3ea2124d899d |

| M×N×K | Native 中位/us | DSL 中位/us | Native P95/us | DSL P95/us | Native/DSL 中位比 |
| --- | --- | --- | --- | --- | --- |
| 16x16x16 | 3.576 | 3.577 | 3.876 | 3.933 | 0.9996 |
| 16x32x16 | 3.598 | 3.585 | 3.923 | 3.921 | 1.0036 |
| 32x16x32 | 3.639 | 3.606 | 3.799 | 3.939 | 1.0093 |
| 17x19x23 | 3.629 | 3.631 | 3.776 | 3.874 | 0.9994 |

两种实现 `.text` 字节及 SHA-256 完全一致，因此接近的设备时长与代码生成一致的预期相符，小幅比值差异应视为测量波动。该结论只证明这个动态 GEMM 在给定编译选项下的机器码与短 kernel 时延一致性，不证明其他样例、其他形状或整个 Tensor API 的性能等同。

Byte-identical `.text` sections explain the nearly identical latencies. The small ratio differences are measurement noise around the same generated machine code. This is evidence for the paired dynamic GEMM only, not a general native-versus-DSL performance guarantee.

## 7. 限制与额外发现 / Limitations and additional findings

| 项目 Item | 结论与影响 Conclusion and impact |
| --- | --- |
| `torch_npu` 直接入口 | `torch.npu.is_available()` 和设备名查询成功，但 `torch.empty(1, device="npu")` 报 `Unsupported soc version: Ascend950PR 9579`。因此样例 06 的原 `-r NPU` 分支在 tensor 分配处失败；本报告使用 pyasc 原生 NumPy staging 绕开该独立依赖问题，设备 kernel 本身已验证。 |
| 样例 CLI 覆盖 | 06a 及多数后续样例入口固定或拒绝 NPU。测试驱动复用其同一 kernel 和数值检查并显式选择 NPU，所以本报告的硬件结果不等于宣称所有原始 CLI 已支持 `-r NPU`。 |
| 强制持久 cache 实验 | 额外将样例改为 `always_compile=False` 时，06a、19、22、27 触发 cache-key 依赖分析错误，17、18、23 的重复新建 JIT 路径出现 `FunctionRegisterWrapper returned 507028`。这些不是原始配置数值失败；最终性能方法不依赖该 cache，但此现象值得后续单独修复和回归。 |
| 精度边界 | 未覆盖 NaN、Inf、次正规数、溢出、大 K 累加误差或大形状。13、14、15 的连续输入结果说明不能把整数输入上的 bit-equal 外推到全部 FP16 输入。 |
| 性能边界 | 仅单卡、单 SoC、小 tile 和当前 CANN 周构建。未测大规模吞吐、多核扩展、功耗效率或自动调度收益，也未将仿真 tick 当作硬件性能。 |
| 样例 20 附属 kernel | 数值表只覆盖可执行的 L0C→GM GEMM；`CopyL0C2L1` 编译专用场景和裸 `CopyL0C2UB` 负例不被冒充为端到端数值成功。 |
| LLVM 范围 | 本报告只记录当前 LLVM 22.1.8 构建的实际 NPU 结果，没有把先前的 LLVM 19 安装或仿真结果混入本轮数据。 |

## 8. 复现命令与原始证据 / Reproduction commands and raw evidence

以下命令在本次服务器环境中可直接复现主要阶段。测试驱动和原始输出位于 `/tmp/opencode`，未作为产品源码提交；本 Markdown 文件保存了汇总后的全部关键数值。

```bash
export ASC_DEVKIT_PATH=/tmp/opencode/asc-devkit
export PYTHONPATH=/workspace/pyasc_tensor/python:$PYTHONPATH
export PYASC_DRY_RUN=0

python3.12 /tmp/opencode/run_te_npu_suite.py \
  --root /tmp/opencode/te-npu-functional-final-20261110

python3.12 /tmp/opencode/run_te_npu_precision_suite.py \
  --root /tmp/opencode/te-npu-precision-v2-10-datasets-20261110

python3.12 /tmp/opencode/run_te_npu_suite.py \
  --root /tmp/opencode/te-npu-performance-20261110 \
  --warmup 3 --repeat 20 --profile

msprof --output=/tmp/opencode/te-native-dsl-npu/profile \
  --ascendcl=off --runtime-api=on --task-time=on --ai-core=on \
  --aic-metrics=PipeUtilization \
  --python-path=/opt/buildtools/python-3.12.9/bin/python3.12 \
  "--application=/opt/buildtools/python-3.12.9/bin/python3.12 \
   /tmp/opencode/te_native_dsl_npu_benchmark.py \
   --output /tmp/opencode/te-native-dsl-npu --warmup 3 --repeat 20"
```

| 证据 Evidence | 路径 Path |
| --- | --- |
| 最终原始功能运行、日志、JSON、IR 和 Ascend C | `/tmp/opencode/te-npu-functional-final-20261110` |
| 扩展精度结果 | `/tmp/opencode/te-npu-precision-final`；样例 25 修正重跑位于 `/tmp/opencode/te-npu-precision-v2-25-rerun` |
| 全量 profiler CSV 与性能 JSON | `/tmp/opencode/te-npu-performance-20261110` |
| Native/DSL 源码、object、`.text`、report 和 profiler CSV | `/tmp/opencode/te-native-dsl-npu` |
| 汇总机器可读结果 | `/tmp/opencode/te-npu-combined-final-summary.json` |
| 最终生成代码与设备打印检查 | `/tmp/opencode/te-npu-final-artifact-checks.json` |
| Native/DSL 配对汇总 | `/tmp/opencode/te-native-dsl-npu-summary.json` |
| 样例源码 SHA-256 清单 | `/tmp/opencode/te_sample_sources_20261110.sha256` |
| `torch_npu` 分配限制日志 | `/tmp/opencode/torch-npu-allocation-check.log` |

原始证据目录是本次服务器上的临时测试产物，而不是随仓库发布的性能基线。后续复测应重新记录 CANN、驱动、asc-devkit、pyasc 提交和 profiler 版本，并保留相同的数据集、预热、测量及断言规则。

The report is self-contained in its summary tables, while the temporary directories provide auditable logs, generated code, JSON metrics, machine-code artifacts, and profiler CSV files on this server. Future comparisons should use a newly recorded environment fingerprint and identical measurement rules.
