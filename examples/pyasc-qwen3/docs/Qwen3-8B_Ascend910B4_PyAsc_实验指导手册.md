# Ascend 910B4 上基于 PyAsc 的 Qwen3-8B 推理性能优化实验指导手册

本手册从初始推理基线（Step 0）出发，逐步介绍底层算子、投机解码、分页验证和长上下文优化（Step 1–6）。第 8 章将这些历史实测与 **Step 7 · `qwen3-step7-wave1`** 放在同一张表中，比较整套 Wave1 优化对吞吐、首 token 延迟和同步开销的影响。

首次实验可按第 0 章安装，直接切换纯 8B、纯 n-gram 和混合投机模式。复现历史结果时，使用各章标明的代码版本。第 1–7 章中的“终版”指当时的 `qwen3-step6-final`，这些章节的实测值保留为历史对照。

```mermaid
flowchart LR
    S0["Step 0: 初始功能基线<br/>qwen3-step0-baseline (9343de1)<br/>code/c1: 33.26 tok/s"]
    S1["Step 1: 纯底层原语+融合+0-ULP<br/>qwen3-step1-dsl-pure (3b51aa5)<br/>code/c1: 45.66 (+37.3%)"]
    S2["Step 2: 自适应 n-gram 投机<br/>0 B 额外显存 (--speculative-config)<br/>code/c1: 158.25 (3.47x)"]
    S3["Step 3: 0.6B DSL 草稿+1024 图<br/>qwen3-step3-draft-graph (e8f2450)<br/>seed17/c1: 278.95 (+27.5%)"]
    S4["Step 4 (P0): Flash-Verify 注意力<br/>qwen3-step4-flash-verify (5d6f4de)<br/>code/c8_4096: 207.74 (+10.5%)"]
    S5["Step 5 (P1): 原生 40K 上下文<br/>防显存抖动 (TTFT 6.15x)<br/>16K/32K/40K 6/6 一致"]
    S6["Step 6 · 40K 与 P2<br/>qwen3-step6-final (3e4f7b5)<br/>code/c1 183.79 tok/s"]
    S7["Step 7 · Wave1 全栈优化<br/>qwen3-step7-wave1 (6f313d3)<br/>code/c1 210.01 tok/s"]
    VLLM["Hybrid 吞吐对比<br/>默认 A 的 1.63×–9.27×<br/>K15 的 1.17×–1.65×"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> VLLM
```

---

## 第 0 章 · 实验环境、统一评测口径与操作模式总览

### 0.1 硬件平台与软件依赖

实验在单卡 32 GiB **Ascend 910B4**（Linux AArch64、Python 3.12、宿主机驱动 `HDK 25.5.1`）上开展。PyAsc 实验环境与官方 `vllm-ascend` 对照环境相互独立，共享宿主机驱动：

| 环境用途 | PyTorch / `torch_npu` | 核心框架与工具链 |
|---|---|---|
| **PyAsc 实验环境**（Step 0–Step 7） | `2.10.0` / `2.10.0.post4` | `CANN 9.1`、`vLLM 0.23.0`、`vLLM-Ascend 0.23.0`、`PyAsc` |
| **官方基线对照环境**（Final 对比） | `2.10.0` / `2.10.0.post7` | `CANN 9.2.1`、`vLLM 0.30.0`、`vllm-ascend 0.30.0.post2` |

**安装 Step 7** 时从含有本手册的 `perf/chase-surpass` 工作区开始。若刚完成历史实验，先用 `git switch perf/chase-surpass` 返回本分支。

```bash
# 1. 激活 CANN 与驱动库路径（如本地环境使用独立 ATB，请一并 source 对应 set_env.sh）
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

# 2. 安装 PyAsc 及 Qwen3-8B OOT 插件
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/pyasc-qwen3"
python -m pip install --no-deps -e .

# 3. 准备模型权重（Qwen3-8B 目标模型 + 混合投机可选配的 Qwen3-0.6B 草稿模型）
export MODEL="${MODEL:-$(hf download Qwen/Qwen3-8B --quiet)}"
export DRAFT_MODEL="${DRAFT_MODEL:-$(hf download Qwen/Qwen3-0.6B --quiet)}"
```

> **环境避坑提示**：容器仅透传单张物理卡（例如 `/dev/davinci1` 在容器内映射为逻辑设备 `0`）时，**不要设置 `ASCEND_RT_VISIBLE_DEVICES=1`**，否则 `aclInit` 会报 `107001`。

### 0.2 统一评测集与工程/精度红线

1. **统一冻结评测集（共 11 组、476 条请求，贪心 `temperature=0`、固定输出长度 `ignore_eos`，每组 2 次预热 + `4 × 并发数` 条正式请求；独立请求盐值保证前缀缓存命中增量为 `0`）**：
   - **`代码补全场景`（4 组，主基准）**：196 条真实 Python 源码补全请求（`c1/c8/c32 · 1024/256`、`c8 · 4096/128`），无随机输入导致的退化重复循环；
   - **`标准随机压测`（7 组，RandomDataset `seed=17`）**：280 条标准随机压测请求（`c1/c4/c8/c16/c32 · 1024/256`、`c1/c8 · 4096/128`）；
2. **长上下文专项**（Step 5–7）另测 16K、32K、40K 的大海捞针和代码续写，不计入上述 476 条。
3. **Step 7 验收**按同一批输入比较 Pure（B）、空提议（Z）和 Hybrid（C）。Z 保留投机调度且不生成候选。三路必须逐位置核对输出 token ID。另用 GSM8K 前 100 题比较 B、C 的 5-shot 贪心得分和原始文本。
4. **核心 API 与独立前向**分别用 `python -m pytest -q tests/test_core_api_boundary.py` 扫描 `adapters/`、`kernels/`、`models/`，用 `PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/verify_forward.py "$MODEL" --steps 12` 比较 Transformers 的 top-1 和 logits 余弦相似度。结果见 8.3 节。

### 0.3 服务模式与版本里程碑

#### 在 Step 7 切换服务模式

每次启动一个服务，完成测量并停止后再切换。纯 n-gram 行假设没有设置 `PYASC_CAUSAL_DRAFT`。该行仍会提出 n-gram 候选，不能用来代替空提议对照 Z。

| 服务模式 | 环境 | 直接复制执行的启动命令 |
| --- | --- | --- |
| **B · PyAsc 纯 8B** | PyAsc 环境 | `python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000` |
| PyAsc 纯 n-gram | PyAsc 环境 | `python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 --speculative-config '{"method":"ngram"}'` |
| **C · PyAsc 混合投机** | PyAsc 环境 | `python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 --speculative-config '{"method":"ngram"}' --pyasc-causal-draft "$DRAFT_MODEL"` |
| **A · 官方默认** | 官方对照环境 | `vllm serve "$MODEL" --host 127.0.0.1 --port 8000` |
| **K15 · 官方 n-gram** | 官方对照环境 | `vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --speculative-config '{"method":"ngram","num_speculative_tokens":15,"prompt_lookup_min":1,"prompt_lookup_max":4}'` |

PyAsc 服务默认启用 `wave1`。追加 `--pyasc-preset baseline` 或在命令前设置 `PYASC_PRESET=baseline` 可回退预设。命令行预设优先，两种预设均保留显式的单项覆盖。切换时清理无关的环境变量和 `--additional-config`，重启服务捕图。预设开关与单项覆盖规则见 [README](../README.md)「使用 vLLM OOT 插件提供服务」一节。

#### 里程碑与复现入口

| 里程碑 | 对应提交 | 主要优化 | 复现方式 |
|---|---|---|---|
| `qwen3-step0-baseline` | `9343de1` | **Step 0** · 初始功能基线 | `git checkout qwen3-step0-baseline` + 1.2 节显式参数启动 |
| `qwen3-step1-dsl-pure` | `3b51aa5` | **Step 1** · 纯底层原语清零高阶 API + RMSNorm 0-ULP 精度对齐 | `git checkout qwen3-step1-dsl-pure` + 默认纯 8B 启动 |
| `qwen3-step3-draft-graph` | `e8f2450`（同代码 `f240885`） | **Step 2 / Step 3** · 纯 n-gram 与 0.6B DSL 草稿 + 1024 预填充图 + 中并发分块收紧 | `git checkout qwen3-step3-draft-graph`；不传 `--pyasc-causal-draft` 为 **Step 2**，传入为 **Step 3**（严格单变量对照） |
| `qwen3-step4-flash-verify` | `5d6f4de`（同树 `782ca13`） | **Step 4 (P0)** · Flash-Verify 跨位置 KV 复用分页验证注意力（含单 tile 预归一） | `git checkout qwen3-step4-flash-verify` + 混合投机启动 |
| `qwen3-step6-final` | `5e6d075`（实测代码 `3e4f7b5`） | **Step 5–6** · 原生 40K、防显存抖动、压缩主机气泡和草稿追赶图 | `git checkout qwen3-step6-final`，按 7.3 节运行 |
| **`qwen3-step7-wave1`** | **`6f313d3`**（Layer-3 验收 **`7b4e3bb`**） | **Step 7** · Wave1 全栈优化，覆盖分页预填充、验证、草稿与调度 | 在本分支按上表启动 B 或 C，按第 8 章对照 |

Step 7 使用里程碑名称 `qwen3-step7-wave1`。Layer-3 冻结构建 `7b4e3bb` 与本分支 `6f313d3` 的 `adapters/`、`kernels/`、`models/`、`tests/` 下的 Python 代码及 `pyproject.toml` 一致。

---

## 实验一（Step 0）· 初始功能基线：跑通 Qwen3-8B 前向与基础 OOT 服务

- **历史锚定 Tag / Commit**：`qwen3-step0-baseline` → `9343de12bce3eff0d2edc9ca343461ca07564047`（`9343de1`）

### 1.1 初始现状与遇到的问题

作为全实验的原始起点（Baseline-0），`9343de1` 已经打通了 Qwen3-8B BF16 权重加载、基本 Cube/Vector 算子、分页注意力解码和 vLLM Out-of-Tree 插件服务，但在同机实测中存在以下四类基础短板：
1. **核心算子下沉不彻底**：部分辅助路径与采样流程尚未完全剥离高阶框架调用，也未建立核心目录静态 AST 边界守卫；
2. **矩阵分块与调度气泡大**：Decode gate 投影、混合 prefill 投影与 NZ KV 页聚拢分块较粗；基础 `QwenScheduler` 在中等并发与长输入下请求排队严重（如 `seed17/c4` 平均 TTFT 达 `1439.2 ms`，`seed17/c8_4096` 高达 `2154.2 ms`）；
3. **纯自回归受限 HBM 带宽**：每步解码读取约 15.3 GB BF16 权重仅产出 1 个 token，单路 `bs=1` 吞吐停留在 `~33.3 tok/s`（TPOT `~29.7 ms`）；
4. **上下文窗口受限**：默认仅开启 `--max-model-len 4608`，尚不支持 Qwen3-8B 原生 40K 长上下文。

### 1.2 复现命令（检出初始基线 Tag）

```bash
# 1. 检出 Step 0 初始基线并验证独立前向精度
git checkout qwen3-step0-baseline
cd "$repo_root/examples/pyasc-qwen3"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/verify_forward.py "$MODEL" --steps 12

# 2. 按初始基线口径启动基础 OOT 服务
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 4608 \
    --async-scheduling --scheduler-cls adapters.vllm_plugin.scheduler.QwenScheduler \
    --max-num-seqs 32 --max-num-batched-tokens 4128 --gpu-memory-utilization 0.80 \
    --no-enable-prefix-caching \
    --additional-config '{"ascend_compilation_config":{"fuse_qknorm_rope":false}}'
```

另一终端验证连通性与基准采集：

```bash
python tests/verify_service.py --base-url http://127.0.0.1:8000 --model "$MODEL"
python tests/bench_serve.py --model "$MODEL" --tokenizer "$MODEL" \
    --base-url http://127.0.0.1:8000 --result-dir results/step0
```

### 1.3 Step 0 全 11 组同机实测基线（`9343de1`）

| 评测场景 | 并发 · 输入/输出 | 请求数 | 输出吞吐（tok/s） | 平均 TTFT（ms） | 平均 TPOT（ms） | 前缀命中增量 |
|---|---|---:|---:|---:|---:|---:|
| 代码补全场景 | `1 · 1024/256` | 4 | 33.26 | 110.5 | 29.75 | 0.0 |
| 代码补全场景 | `8 · 1024/256` | 32 | 217.17 | 283.7 | 35.75 | 0.0 |
| 代码补全场景 | `32 · 1024/256` | 128 | 678.03 | 701.1 | 44.14 | 0.0 |
| 代码补全场景 | `8 · 4096/128` | 32 | 123.07 | 1269.0 | 55.09 | 0.0 |
| 标准随机压测 | `1 · 1024/256` | 4 | 33.32 | 110.0 | 29.69 | 0.0 |
| 标准随机压测 | `1 · 4096/128` | 4 | 34.35 | 407.6 | 26.12 | 0.0 |
| 标准随机压测 | `4 · 1024/256` | 16 | 99.60 | 1439.2 | 34.62 | 0.0 |
| 标准随机压测 | `8 · 1024/256` | 32 | 218.90 | 284.9 | 35.46 | 0.0 |
| 标准随机压测 | `16 · 1024/256` | 64 | 440.55 | 479.9 | 34.35 | 0.0 |
| 标准随机压测 | `32 · 1024/256` | 128 | 673.42 | 799.4 | 44.08 | 0.0 |
| 标准随机压测 | `8 · 4096/128` | 32 | 109.85 | 2154.2 | 56.01 | 0.0 |

### 1.4 暴露的新瓶颈

与同卡官方默认 `vllm-ascend` 对照可知，Step 0 在全部 11 组负载上均明显落后（例如 `code/c1`: `33.26 vs 39.88`、`code/c8`: `217.17 vs 261.73`、`seed17/c4`: `99.60 vs 144.28`）。必须先从**算子原语融合、Cube GEMM 分块、高精度归一化与纯 8B 异步调度**入手，打牢无投机底盘。

---

## 实验二（Step 1）· 底层原语替换、算子融合与 RMSNorm 0-ULP 精度对齐（纯 8B 全栈 PyAsc 化）

- **历史锚定 Tag / Commit**：`qwen3-step1-dsl-pure` → `3b51aa5c4402fe9169a7a403d6ce2e6dfd1794bc`（`3b51aa5`，演进链 `c91bfcb → 1da6f7e → baad4d0 → 1c9edca → 15c55d3 → 3b51aa5`）
- **终版直跑说明**：在终版 `qwen3-step6-final` 上直接运行默认纯 8B 启动命令即可复现同量级表现（纯 8B 吞吐在 `3b51aa5` / `f240885` / `3e4f7b5` 上波动 `< 0.3%`）。

### 2.1 遇到的瓶颈

1. **访存与算子发射碎片化**：Decode 阶段 gate 权重读取、混合 prefill 投影及 NZ KV 页聚拢未充分对齐 910B4 Cube/Vector 流水线，导致单步 TPOT 偏高（`29.75–56.01 ms`）；
2. **硬件 `asc.rsqrt` 近似精度漂移**：910B4 Vector 核的近似指令 `asc.rsqrt` 最大相对误差达 **`2.42e-3`**，在残差放大与多层累加后易诱发贪心输出分叉；
3. **调度气泡**：请求收尾排空（drain）与稳态解码未重叠，造成 `seed17/c4` 与 `c8_4096` 长尾延迟。

### 2.2 加入的优化技术（关键代码路径与原理）

1. **共享 Panel 权重排布与细粒度 Cube GEMM 重分块**（`kernels/gemm/`）：
   - 统一权重为共享 panel 布局（同时复用于纯 8B 解码与后续投机验证）；
   - Decode gate 权重改为 256 列流式分块（`1da6f7e`），混合 prefill 投影重分块（`e92991f`），对齐 NZ KV 页按 64 行 tile 聚拢（`f180356`）。
2. **全栈纯底层原语与静态边界守卫**（`kernels/`、`tests/test_core_api_boundary.py`）：
   - 词嵌入、融合残差 RMSNorm、融合 Q/K-Norm + RoPE + 分页 KV 写入、融合 SwiGLU、设备端贪心 / Top-K / Top-P 采样全部下沉为 PyAsc Cube/Vector 原语；
   - 新增静态 AST 扫描测试 `tests/test_core_api_boundary.py`，强制核心路径 **0 高阶 API 命中**。
3. **RMSNorm / QK-Norm 0-ULP 精度对齐**（`3b51aa5`，`kernels/norm_rope/fused_add_rmsnorm.py`、`fused_qknorm_rope_kv.py`）：
   - 将硬件近似 `asc.rsqrt` 替换为纯底层 FP32 `asc.sqrt` + `asc.duplicate(1.0)` + `asc.div`，并严格对齐 BF16 残差舍入（`CAST_RINT` → `CAST_NONE`），在零吞吐损耗下将归一化误差压至 `0-ULP`。
4. **纯 8B 异步调度与分段图预热**（`adapters/vllm_plugin/scheduler.py`、`prefill_graph.py`）：
   - 启用 `WholePromptScheduler` + 稳态解码与排空重叠（`c91bfcb`）+ 分段 ACLGraph 预热，默认 CLI 即启用最优纯 8B 配置。

### 2.3 复现命令（含单算子 `asc.rsqrt` vs `sqrt+div` 精度对拍）

```bash
# 【Step 6】在 `qwen3-step6-final` 上直接验收红线、单算子精度与纯 8B 服务
cd "$repo_root/examples/pyasc-qwen3"
python -m pytest -q tests/test_core_api_boundary.py
python -m pytest -q tests/test_add_norm.py -k rsqrt

# 启动纯 8B 服务（不传投机参数，额外草稿显存 0 B）
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000

# 【历史版本检出】如需严格回到 Step 1 历史快照：
# git checkout qwen3-step1-dsl-pure && python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000
```

**单算子对比实验（在 Step 6 代码下直接量化 `asc.rsqrt` 近似漂移 vs `fused_add_rmsnorm` FP32 `sqrt+div`）**：

```bash
# 注意：PyAsc @asc.jit 依赖 inspect.getsource，务必写入 .py 文件执行（勿用 python -）
cat << 'EOF' > /tmp/bench_rsqrt_vs_sqrtdiv.py
import ctypes, asc, torch, torch_npu
import asc.runtime.config as config
from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm

config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))

@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _rsqrt_approx_norm(x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress):
    width = 4096
    off = asc.get_block_idx() * width
    gx, gw, gy = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gx.set_global_buffer(x + off); gw.set_global_buffer(w); gy.set_global_buffer(y + off)
    pipe = asc.TPipe(); buf = asc.TBuf(asc.TPosition.VECCALC); pipe.init_buffer(buf, 28 * width)
    a = buf.get(asc.float32); b = a[width:]; wt = a[2 * width:]; sc = a[3 * width:]; red = a[4 * width:]
    raw = buf.get(asc.bfloat16)[10 * width:]
    asc.data_copy(raw, gx, count=width); asc.data_copy(raw[width:], gw, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0); asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(a, raw, asc.RoundMode.CAST_NONE, count=width)
    asc.cast(wt, raw[width:], asc.RoundMode.CAST_NONE, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.mul(b, a, a, count=width); asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(sc, b, mask=64, repeat_time=64, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(red, sc, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.muls(red, red, 1.0 / width, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.adds(red, red, 1e-6, count=1)
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.rsqrt(red, red, count=1)  # 硬件近似 rsqrt
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.brcb(sc, red, 1, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(a, a, sc, 64, 64, asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.mul(a, a, wt, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V); asc.cast(raw, a, asc.RoundMode.CAST_RINT, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0); asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(gy, raw, count=width)

gen = torch.Generator().manual_seed(911)
x = torch.randn(4, 4096, generator=gen).bfloat16()
r = (torch.randn(4, 4096, generator=gen) * 8.0).bfloat16()
w = (torch.randn(4096, generator=gen) * 32.0).bfloat16()
merged = (x.float() + r.float()).bfloat16()
gold = (merged.float() * (merged.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w.float()).bfloat16()

y_exact, _ = fused_add_rmsnorm(x.npu(), r.npu(), w.npu())
y_approx = torch.empty_like(y_exact)
st = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
_rsqrt_approx_norm[4, st](merged.npu(), w.npu(), y_approx)
torch.npu.synchronize()

for name, y in [("asc.rsqrt (approx)", y_approx.cpu()), ("fused_add_rmsnorm (FP32 sqrt+div)", y_exact.cpu())]:
    diff = (y.float() - gold.float()).abs()
    rel = (diff / gold.float().abs().clamp_min(1e-6)).max().item()
    print(f"{name:<36} max_abs={diff.max().item():.6f}  max_rel={rel:.6e}  exact_match={torch.equal(y, gold)}")
EOF
PYTHONPATH="$PWD:${PYTHONPATH:-}" python /tmp/bench_rsqrt_vs_sqrtdiv.py
```

**同卡 910B4 实测预期输出**：

```text
asc.rsqrt (approx)                   max_abs=1.000000  max_rel=7.812500e-03  exact_match=False
fused_add_rmsnorm (FP32 sqrt+div)    max_abs=0.000000  max_rel=0.000000e+00  exact_match=True
```

### 2.4 实测性能提升（Step 1 纯 8B vs Step 0 基线）

| 代表评测用例 | Step 0 基线<br>`tok/s` (`TTFT / TPOT ms`) | **Step 1 纯 8B**<br>`tok/s` (`TTFT / TPOT ms`) | 吞吐提升 | TPOT 降幅 |
|---|---:|---:|---:|---:|
| `code/c1_in1024_out256` | 33.26 (`110.5 / 29.75`) | **45.66** (`107.7 / 21.56`) | **+37.3%（1.37×）** | **-27.5%** |
| `code/c8_in1024_out256` | 217.17 (`283.7 / 35.75`) | **293.80** (`518.3 / 25.28`) | **+35.3%（1.35×）** | **-29.3%** |
| `code/c32_in1024_out256` | 678.03 (`701.1 / 44.14`) | **749.38** (`1137.5 / 38.30`) | **+10.5%（1.11×）** | **-13.2%** |
| `code/c8_in4096_out128` | 123.07 (`1269.0 / 55.09`) | **143.54** (`1281.2 / 45.88`) | **+16.6%（1.17×）** | **-16.7%** |
| `seed17/c4_in1024_out256` | 99.60 (`1439.2 / 34.62`) | **167.96** (`346.1 / 22.54`) | **+68.6%（1.69×）** | **-34.9%** |
| `seed17/c8_in4096_out128` | 109.85 (`2154.2 / 56.01`) | **144.49** (`1281.2 / 45.51`) | **+31.5%（1.32×）** | **-18.7%** |

> *(注：全 11 组纯 8B 数据基于同一冻结评测集同卡实测；纯 8B 在 `15c55d3`、`f240885` 与终版 `3e4f7b5` 之间波动均在 `< 0.3%` 内，且全部 11 组均超越官方默认 `vllm-ascend`。)*

### 2.5 暴露的新瓶颈

1. **物理内存带宽天花板**：单路 `bs=1` 仍被 8B 权重读取死锁在 `~45.7 tok/s`（TPOT `21.5 ms`），仅靠单步单 token 的算子优化已逼近 910B4 HBM 带宽极限；
2. **高并发首字排队**：`WholePromptScheduler` 为追求稳态解码效率将多路长 prompt 顺序批处理，使 `code/c8` 与 `code/c32` 的平均 TTFT 暂时升高至 `518.3 ms / 1137.5 ms`（将在 Step 2 中由 `QwenSpecScheduler` 混合预填充一并压低）。

---

## 实验三（Step 2）· 引入自适应 n-gram 投机解码与自有分页验证图（0 B 额外显存）

- **历史锚定 Tag / Commit**：`qwen3-step3-draft-graph` → `e8f2450`（同代码基线 `f240885`，**不传入** `--pyasc-causal-draft`，额外草稿显存 `0 B`）
- **终版直跑说明**：在终版 `qwen3-step6-final` 上仅传 `--speculative-config '{"method":"ngram"}'` 即可体验 `0 B` 额外显存的纯 n-gram 投机（同时自动享受后续 P0/P1/P2 优化）。

### 3.1 遇到的瓶颈

单步自回归解码每遍读取 15.3 GB 权重仅产出 1 个 token，NPU Cube 算力在低/中并发下严重闲置（Memory-Bound）。需要用**零额外显存**的投机提议机制将单步计算转为多 token 并行验证，并确保输出结果与纯 8B 100% 逐比特等价。

### 3.2 加入的优化技术（关键代码路径与原理）

1. **自适应宽窗 n-gram 提议调度**（`adapters/vllm_plugin/spec_scheduler.py`、`ngram.py`）：
   - 仅基于请求自身已提交 token 执行 1–4 gram 查找，杜绝跨请求污染；
   - 按活跃并发自适应窗口宽度：单路最高提议 **`K=63`** token、多路最高提议 **`K=31`** token，突破官方 `vllm-ascend` FIA TND 核 `K<=15` 限制，同时在预填充阶段采用混合调度把多并发 TTFT 压回 Step 0 以下。
2. **共享权重的自有分页验证图与中并发分块收紧**（`adapters/vllm_plugin/verification_graph.py`、`kernels/gemm/serving_tiles.py`）：
   - 验证图与纯 8B 共享同一份 panel 权重，零显存拷贝；
   - `f240885` 将 `uses_direct_prefill` 覆盖至 `128..8192` 行并收紧 `32 < rows <= 128` 验证行分块，提升中并发验证步 Cube 利用率（相比 `15c55d3`，`seed17/c8` 从 `448.74` 升至 `467.33`，`seed17/c16` 从 `769.08` 升至 `791.08`）。
3. **设备端标量寄存器前缀提交**（`bb963b1`，`kernels/verified_sampling.py`）：
   - `commit_greedy` 在设备端标量寄存器内完成前缀匹配、首失配纠错与 bonus token 提交，确保贪心语义上 `投机 == 纯 8B` 100% 逐比特一致。

### 3.3 复现命令

```bash
# 【终版直跑（推荐）】在终版代码上仅开启纯 n-gram 投机（额外显存 0 B）
cd "$repo_root/examples/pyasc-qwen3"
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}'

# 【历史版本检出（严格复现 Step 2 历史数值）】
# git checkout qwen3-step3-draft-graph
# python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
#     --speculative-config '{"method":"ngram"}'
```

### 3.4 实测性能提升（Step 2 纯 n-gram vs Step 1 纯 8B）

| 代表评测用例 | Step 1 纯 8B<br>`tok/s` (`TTFT / TPOT ms`) | **Step 2 纯 n-gram (`0 B`)**<br>`tok/s` (`TTFT / TPOT ms`) | 吞吐提升 | 额外观测（同机补测） |
|---|---:|---:|---:|---|
| `code/c1_in1024_out256` | 45.66 (`107.7 / 21.56`) | **158.25** (`103.7 / 5.94`) | **3.47×** | 平均接受 `4.50` / 宿主提议 `0.043 ms` |
| `code/c8_in1024_out256` | 293.80 (`518.3 / 25.28`) | **464.92** (`241.4 / 13.47`) | **1.58×** | TTFT 同步骤降 **-53.4%** |
| `code/c32_in1024_out256` | 749.38 (`1137.5 / 38.30`) | **955.87** (`667.2 / 27.72`) | **1.28×** | TTFT 同步骤降 **-41.3%** |
| `code/c8_in4096_out128` | 143.54 (`1281.2 / 45.88`) | **187.95** (`912.6 / 34.02`) | **1.31×** | TTFT 同步骤降 **-28.8%** |
| `seed17/c1_in1024_out256` | 45.88 (`108.1 / 21.45`) | **218.70** (`103.9 / 4.18`) | **4.77×** | 平均接受 `13.83` / 宿主提议 `0.046 ms` |
| `seed17/c32_in1024_out256` | 756.82 (`1137.7 / 37.88`) | **1071.03** (`833.3 / 21.75`) | **1.42×** | TTFT 同步骤降 **-26.8%** |

> *(单变量口径说明：`code/c1` 与 `seed17/c1` 为同卡 `f240885` 不加载 0.6B 草稿的纯 n-gram 专项实测值；其余 9 组中 0.6B 提议占比均为 `0.0%`（从未触发），与纯 n-gram 严格同构。)*

### 3.5 暴露的新瓶颈

在单路真实代码补全或开放生成场景中，当新生成片段无法从前文精确匹配 n-gram 时（如 `code/c1` 平均接受仅 `4.50` token，或随机提示启动初期），纯 n-gram 会退化为短提议甚至空提议，急需一个**轻量、纯底层 DSL 实现的语义级草稿模型**补位。

---

## 实验四（Step 3）· 接入纯底层 DSL 0.6B 草稿与 1024-token 预填充图

- **历史锚定 Tag / Commit**：`qwen3-step3-draft-graph` → `e8f2450`（同代码基线 `f240885`，传入 `--pyasc-causal-draft "$DRAFT_MODEL"`，与 Step 2 同基线做严格单变量对照）

### 4.1 遇到的瓶颈

1. **纯 n-gram 语义空白**：单路新代码段缺少历史重复片段时，n-gram 提议长度掉至 `0–4`；
2. **早期 0.6B 预填充派发开销过高**：在 `15c55d3` 初版接入 0.6B 草稿时，首次恢复 1024-token 上下文走 28 层 eager Python 逐层派发，耗时高达 **`226 ms`**，导致 `seed17/c1` 反而跌至 `133.73 tok/s`（TPOT `7.10 ms`，慢于纯 n-gram 的 `218.70 tok/s`！）。

### 4.2 加入的优化技术（关键代码路径与原理）

1. **按需加载的纯底层 DSL Qwen3-0.6B 草稿**（`304d3b3 → 55550f5 → 1c9edca`，`adapters/vllm_plugin/causal_draft.py`）：
   - 仅显式传入 `--pyasc-causal-draft` 时驻留显存（实测 **`1.732 GiB`**），全算子走 PyAsc 底层原语（禁用高阶算子独立对拍 `draft_check.py dsl` 达成 **`18/18`** 一致）；
   - **严格介入条件**：仅在独占单路贪心、输出 ≥ 8 token 且 n-gram 提议 ≤ 4 时介入，中高并发与多请求批次自动 100% 保持 n-gram，不干扰高并发吞吐。
2. **共享图池的 1024-token `prefill_graph`**（`f240885`，`adapters/vllm_plugin/causal_draft.py`）：
   - 启动时通过 `torch.npu.graph_pool_handle()` 共享图内存池，将 0.6B 的 1024-token 整块前向捕获为单张 `prefill_graph`，单次 1024-token 前缀恢复从 **`226 ms` 骤降至 `37 ms`（`6.1×` 提速）**，`seed17/c1` 从 `133.73` 飙升至 **`278.95 tok/s`（`2.09×`）**。

### 4.3 复现命令（与 Step 2 同版本严格单变量对照）

```bash
# 检出 Step 3（与 Step 2 同一代码版本），仅新增 --pyasc-causal-draft 参数
git checkout qwen3-step3-draft-graph
cd "$repo_root/examples/pyasc-qwen3"
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}' \
    --pyasc-causal-draft "$DRAFT_MODEL"
```

### 4.4 实测性能变化（Step 3 `f240885` +0.6B vs Step 2 纯 n-gram）

| 代表评测用例 | Step 2 纯 n-gram<br>`tok/s` (`TTFT / TPOT ms`) | **Step 3 `f240885` +0.6B**<br>`tok/s` (`TTFT / TPOT ms`) | 吞吐变化 | 微观诊断与归因 |
|---|---:|---:|---:|---|
| `seed17/c1_in1024_out256` | 218.70 (`103.9 / 4.18`) | **278.95** (`104.0 / 3.19`) | **+27.5%** | 相比无 1024 图的 `15c55d3`（`133.73`，TPOT `7.10`）跃升 **`2.09×`** |
| `code/c1_in1024_out256` | 158.25 (`103.7 / 5.94`) | **152.00** (`104.7 / 6.19`) | **-3.9%** | 平均接受长度已由 `4.50 → 5.38`（**+19.5%**），但 `propose_host_ms` 从 `0.043` 涨至 **`11.07 ms`**！ |
| `code/c8_in4096_out128` | 187.95 (`912.6 / 34.02`) | **187.95** (`912.6 / 34.02`) | `0.0%` | 0.6B 未介入（`small_rows=0`），仍落后官方 K15（`203.45`） |
| `seed17/c8_in4096_out128` | 215.99 (`1083.2 / 24.84`) | **215.99** (`1083.2 / 24.84`) | `0.0%` | 同上，仍落后官方 K15（`222.75`） |

### 4.5 暴露的两大真瓶颈（直接驱动 Step 4 与 Step 6）

1. **瓶颈① · 4096 长上下文验证步 KV 带宽重复浪费（→ 驱动 Step 4 / P0）**：验证 1 个请求的 `K+1` 个候选位置时，旧版 `split_decode` 逐行独立重扫整份 4096-token KV 缓存，KV HBM 带宽被放大 `4×–16×`，卡住 `c8_4096` 与高并发验证吞吐；
2. **瓶颈② · 0.6B 追赶停顿与同步主机气泡（→ 驱动 Step 6 / P2）**：在 `code/c1` 上，每当宽 n-gram 一次性推进 `>32` 个 token，0.6B 草稿的 `_restore_prefix` 落入未图化的 eager 路径（单次 `~260–295 ms` 尖刺 × 4 次），叠加每步临时 `pin_memory` 分配，抵消了 0.6B 带来的 `+19.5%` 接受率收益。

---

## 实验五（Step 4 · P0）· Flash-Verify 分页验证注意力：攻克 4096 长上下文瓶颈

- **历史锚定 Tag / Commit**：`qwen3-step4-flash-verify` → `5d6f4de`（与终验提交 `782ca13` 代码树逐字节一致；演进链 `2371e20 / e50fde8 → 5d6f4de / 782ca13`）
- **终版直跑说明**：在终版 `qwen3-step6-final` 上无需切换分支即可直接运行 `tests/test_flash_verify.py` 及下方 **`split_decode` vs `flash_verify` 单算子 `NPUGraph` 微基准**。

### 5.1 遇到的瓶颈

在 `c8_in4096_out128` 等长上下文验证步中，旧版 `split_decode` 按单行 Query 派发作业：同一请求的 16 个连续候选位置会各自把 4096-token（32 个 128-token NZ 页）KV 缓存从 HBM 重复读入 16 遍，并且需要将全长 `scores / probs` 落盘 GM，使注意力阶段迅速退化为严重 HBM 带宽瓶颈。

### 5.2 加入的优化技术（关键代码路径、原理与高精度排错实录）

1. **跨位置 KV 复用的 Flash-Verify 分页注意力内核**（`e50fde8`，`kernels/attention/flash_verify.py`、`adapters/vllm_plugin/verification_graph.py`）：
   - 将同一请求最多 **16 个验证位置（64 Query 行 / Cube tile）** 打包进同一个 Cube 计算瓦片（由 `pack_verify_groups` 生成紧凑 4-int 组描述符）；
   - **每读取一次 128-token NZ KV 页，同步完成组内全部验证位置的 QK 与 PV 累加**，将验证步 KV HBM 访存量压缩 **`4×–16×`**。
2. **1024-token 瓦片流式在线 Softmax + AIC/AIV 双缓冲流水**：
   - 仅用约 92 KB / 192 KB 片上 UB 完成页面级在线 Softmax（running max/sum 修正）与动态因果掩码，消除全长 `scores / probs` 回写 GM；
   - 取消每层额外的 `index_select / transpose` 数据搬运，纳入 `VerificationGraphs.warmup()` 预热。
3. **短窗单 tile 预归一 0-ULP 精度修复（真实调试案例，`782ca13`）**：
   - 初版 `e50fde8` 吞吐虽已大涨，但 GSM8K 严格终验从 `92/100` 掉 1 题至 `91/100`；
   - 根因：上下文长度 `L < kv_tile`（单 tile 路径）时未在片上做减最大值预归一，产生 1-ULP 舍入差；
   - `782ca13` 为单 tile 路径补齐预归一后，GSM8K 完整恢复 **`92/100`**，且全 11 组 `476/476` 保持 `B == Z == C` 逐比特自一致。

### 5.3 复现命令（含单算子 `split_decode` vs `flash_verify` 精度与 `NPUGraph` 微基准）

```bash
# 【终版直跑（推荐）】单算子精度/0-ULP 自一致单测（覆盖 128 页边界、16K 与 40K 长上下文）
cd "$repo_root/examples/pyasc-qwen3"
python -m pytest -q tests/test_core_api_boundary.py tests/test_flash_verify.py
```

**在终版代码上 20 秒直测 `split_decode` vs `flash_verify` 真实 NPU 设备耗时（`NPUGraph` 重放，跳过 15 GB 权重加载）**：

```bash
cat << 'EOF' > /tmp/bench_split_vs_flash_verify.py
import time, torch, torch_npu
import asc.runtime.config as config
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch
from adapters.vllm_plugin.verification_graph import pack_verify_groups
from kernels.attention.flash_verify import flash_decode, flash_verify
from kernels.attention.split_decode import split_decode

config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))

# 构造典型长上下文验证负载：8 并发 × 4096 历史长度 × 每请求 16 个验证位置（共 128 Query 行）
num_reqs, ctx_len, verify_k = 8, 4096, 16
bucket = num_reqs * verify_k
cols = (ctx_len + verify_k + 127) // 128
pages_total = num_reqs * cols + 16
rng = torch.Generator().manual_seed(2026)

key = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
value = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
table = torch.arange(num_reqs * cols, dtype=torch.int32).view(num_reqs, cols).npu()
q = torch.randn(bucket, 32, 128, generator=rng).bfloat16().npu()
owners = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(verify_k).npu()
exp_table = table[owners].contiguous()
slots = torch.zeros(bucket, dtype=torch.int32, device="npu")
pos = torch.cat([torch.arange(ctx_len, ctx_len + verify_k, dtype=torch.int32) for _ in range(num_reqs)]).npu()
stops = [verify_k * (i + 1) for i in range(num_reqs)]
gbuf = torch.tensor(pack_verify_groups(stops, bucket), dtype=torch.int32, device="npu")
gmeta, gdesc = gbuf[:4], gbuf[4:].view(-1, 4)

# 1. 精度与 0-ULP 校验
with torch_npu_launch_batch(synchronize=False):
    out_fv = flash_verify(q, key, value, table, slots, pos, gdesc, gmeta, tile_pages=8, scheduled=True)
    out_fd = flash_decode(q, key, value, exp_table, slots, pos, tile_pages=8, scheduled=True)
    out_sd = split_decode(q, key, value, exp_table, slots, pos, splits=2, scheduled=True)
torch.npu.synchronize()
print(f"bit-exact(flash_verify == flash_decode): {torch.equal(out_fv.cpu(), out_fd.cpu())}")
print(f"max_abs(flash_verify vs split_decode)  : {(out_fv.float() - out_sd.float()).abs().max().item():.6f}")

# 2. NPUGraph 36 层重放计时（消除 eager launcher 每步同步失真）
def bench_graph(fn, reps=36, warmup=5, iters=30):
    with torch_npu_launch_batch(synchronize=False):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g), torch_npu_graph_capture():
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) / (iters * reps) * 1e6
    return us, us * 36 / 1000.0

sd_us, sd_ms = bench_graph(lambda: split_decode(q, key, value, exp_table, slots, pos, splits=2, scheduled=True))
fv_us, fv_ms = bench_graph(lambda: flash_verify(q, key, value, table, slots, pos, gdesc, gmeta, tile_pages=8, scheduled=True))
print(f"split_decode (per-row KV scan) : {sd_us:7.1f} us/layer  ({sd_ms:5.2f} ms / 36L)")
print(f"flash_verify (16-pos KV reuse) : {fv_us:7.1f} us/layer  ({fv_ms:5.2f} ms / 36L)  -> speedup {sd_us / fv_us:.2f}x")
EOF
PYTHONPATH="$PWD:${PYTHONPATH:-}" python /tmp/bench_split_vs_flash_verify.py
```

**同卡 910B4 实测预期输出（`8 并发 × 4096 × 16 验证位置`）**：

```text
bit-exact(flash_verify == flash_decode): True
max_abs(flash_verify vs split_decode)  : 0.000488
split_decode (per-row KV scan) :  1478.9 us/layer  (53.24 ms / 36L)
flash_verify (16-pos KV reuse) :   250.6 us/layer  ( 9.02 ms / 36L)  -> speedup 5.90x
```

```bash
# 【历史版本检出】如需严格复现 Step 4 历史快照的端到端服务：
git checkout qwen3-step4-flash-verify
cd "$repo_root/examples/pyasc-qwen3"
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}' \
    --pyasc-causal-draft "$DRAFT_MODEL"
```

### 5.4 实测性能提升（Step 4 `782ca13` vs Step 3 `f240885`）

| 代表评测用例 | Step 3 `f240885`<br>`tok/s` (`TTFT / TPOT ms`) | **Step 4 `782ca13`**<br>`tok/s` (`TTFT / TPOT ms`) | 吞吐提升 | 阶段意义 |
|---|---:|---:|---:|---|
| `code/c8_in4096_out128` | 187.95 (`912.6 / 34.02`) | **207.74** (`878.3 / 30.34`) | **+10.5%** | **反超官方 K15**（`203.45`） |
| `seed17/c8_in4096_out128` | 215.99 (`1083.2 / 24.84`) | **226.25** (`1057.8 / 23.25`) | **+4.8%** | **反超官方 K15**（`222.75`） |
| `code/c32_in1024_out256` | 955.87 (`667.2 / 27.72`) | **1034.94** (`637.8 / 25.47`) | **+8.3%** | 高并发突破 `1000 tok/s` 大关 |
| `code/c8_in1024_out256` | 464.92 (`241.4 / 13.47`) | **487.20** (`238.1 / 12.94`) | **+4.8%** | 领先官方 K15 `+19.8%` |
| `seed17/c1_in1024_out256` | 278.95 (`104.0 / 3.19`) | **295.84** (`104.2 / 2.98`) | **+6.1%** | 逼近官方 K15（`314.61`） |

### 5.5 暴露的新瓶颈

此时全部 11 组已有 **10/11 领先官方 K15**，但仍存两大短板：
1. **上下文长度仍停在 `4,608`**，尚未覆盖 Qwen3-8B 原生 `40,960` 窗口（→ **Step 5 / P1**）；
2. **`code/c1` 停留在 `153.63 tok/s`（仍低于 Step 2 纯 n-gram 的 `158.25`）且 `seed17/c1` 距 K15 还差 `6%`**，0.6B 追赶停顿与主机气泡尚未根除（→ **Step 6 / P2**）。

---

## 实验六（Step 5 · P1）· 原生 40,960 长上下文扩展与显存分配器防抖动

- **演进提交**：`5810c32 → 624eeed`（已完整合入终版 `qwen3-step6-final` / `d395c7b`；如需单拆 P1 亦可 `git checkout 624eeed`）

### 6.1 遇到的瓶颈

1. **大长度索引越界与块切分不足**：直接放大 `--max-model-len 40960` 时，ragged prefill 内核在 `>8192` 行/KV 长度下存在 `uint16` stride 溢出风险；
2. **40K 预填充显存分配器抖动（实测首字飙升至 `71.27 s`）**：启用 `expandable_segments:True` 后，`>8K` 分块预填充连续申请/释放超大临时张量，触发底层显存分配器反复同步重试（allocator thrashing），令 40K TTFT 恶化 `6×` 以上。

### 6.2 加入的优化技术（关键代码路径与原理）

1. **原生 40K 默认配置与边界守卫**（`5810c32`，`adapters/vllm_plugin/serve.py`、`ragged_graph.py`、`spec_scheduler.py`）：
   - `serve.py` 默认 `--max-model-len` 升级至 **`40960`**；单卡 32 GiB（`--gpu-memory-utilization 0.80`）在常驻 8B 权重 + 0.6B 草稿（`1.732 GiB`）后，仍保留 **`7.78 GiB = 56,576` tokens** KV 缓存（`40,960` 的 `1.38×` 余量）；
   - `ragged_graph.py` 增加 `uint16` stride 守卫（`padded > 8192 or kvrows > 8192`）；`spec_scheduler.py` 纯预填充块大小设为 `4096`。
2. **根除 `>8K` 分块预填充分配器抖动**（`624eeed`，`kernels/attention/cube_prefill.py`、`adapters/vllm_plugin/prefill_graph.py`）：
   - 在 `cube_prefill.py` 仅针对 `kstride > 8192` 且非图捕获态增加一次轻量流同步（`current_stream().synchronize()`），保证大块临时显存及时归还池内，同时收紧 `prefill_graph.py` 的 `prefix > 3072` 策略；
   - **实测效果**：40K 稳态 TTFT 从 **`71.27 s` 骤降至 `11.62 s`（`6.15×` 提速）**，且对 `<=8K` 负载零开销。

### 6.3 复现命令与 16K / 32K / 40K 专项实测

```bash
# 【终版直跑（推荐）】终版默认已启用原生 40,960 上下文，无需修改 --max-model-len
cd "$repo_root/examples/pyasc-qwen3"
python -m pytest -q tests/test_flash_verify.py -k 40k
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}' \
    --pyasc-causal-draft "$DRAFT_MODEL"
```

同卡 910B4 16K / 32K / 40K 大海捞针与长代码续写实测（终版 `3e4f7b5` 冻结复验，纯 8B 与混合输出 **`6/6` 逐字符完全一致**）：

| 测试项 | 输入 / 输出 | 大海捞针精确召回 | 纯 8B TTFT / 解码吞吐 | 混合 TTFT / 解码吞吐 | 纯 8B vs 混合输出 |
|---|---:|:---:|---:|---:|:---:|
| `needle_16k` | 16,384 / 32 | **命中**（`PYASC-16K-49182`） | 2.83 s / 40.45 tok/s | 7.28 s\* / 76.22 tok/s | **完全一致** |
| `needle_32k` | 32,768 / 32 | **命中**（`PYASC-32K-83721`） | 8.45 s / 35.13 tok/s | 8.25 s / 60.08 tok/s | **完全一致** |
| `needle_40k` | 40,000 / 32 | **命中**（`PYASC-40K-65209`） | 11.57 s / 33.17 tok/s | 11.64 s / 45.90 tok/s | **完全一致** |
| `code_16k_out128` | 16,384 / 128 | — | 2.78 s / 39.79 tok/s | **2.74 s** / 73.65 tok/s | **完全一致** |
| `code_32k_out128` | 32,768 / 128 | — | 8.38 s / 34.27 tok/s | **8.25 s** / 43.04 tok/s | **完全一致** |
| `code_40k_out128` | 40,000 / 128 | — | 11.57 s / 32.31 tok/s | **11.62 s** / 1041.24 tok/s | **完全一致** |

\* `needle_16k` 为混合服务冷态首个 16K 请求（含一次性 4096-row ragged prefill 图捕获开销）；后续稳态 16K / 32K / 40K TTFT 稳定在 **`2.74 s / 8.25 s / 11.62 s`**。

### 6.4 暴露的新瓶颈

开启 `40,960` 上下文后，每条请求的块表（`block_table`）增宽至 320 页；`vllm_ascend` 原生 `_prepare_inputs` 每步临时拷贝整张块表并反复调用 `.pin_memory()`，主机气泡进一步放大，亟需在 Step 6 中系统消除。

---

## 实验七（Step 6 · P2）· 压缩主机气泡、图内融合与 0.6B 草稿追赶图

- **历史锚定 Tag / Commit**：`qwen3-step6-final`（`5e6d075`），Step 6 性能基准为 `3e4f7b5`。

### 7.1 遇到的瓶颈

1. **`_prepare_inputs` 宿主机碎片开销**：单卡同步投机每步触发 **7 次临时 `.pin_memory()` 分配/释放**（40K 下单次拷贝达 41 KB）、Triton `_compute_slot_mapping_kernel` 启动以及多次 eager NPU 算子；
2. **0.6B 宽跳步追赶停顿**：宽 n-gram 一次命中 `>32` token 后，0.6B `_restore_prefix` 落入未捕获的 eager 路径（`~260–295 ms` 尖刺），令 `code/c1` 宿主机提议均摊达 **`11.07 ms`**；
3. **高并发 `c32` 现场图捕获停顿**：启动时 `PrefillGraphs.warmup` 未覆盖 `256 decode + 1x1024` 混合桶，导致 `seed17/c32` 压测中途触发约 **`0.85 s`** 现场捕获卡顿。

### 7.2 加入的优化技术（关键代码路径与原理）

1. **`FastSyncInputPrep` 消除宿主机气泡**（`09e5dbf`，`adapters/vllm_plugin/fast_inputs.py`、`tests/test_fast_inputs.py`）：
   - 在单卡同步投机路径上用预分配 pinned 暂存区 + 单次批量 H2D 拷贝替换 7 次临时 `.pin_memory()` 与 Triton `slot_mapping` 内核；
   - 清理未使用的全局 `_cos_sin_cache` 并复用设备端 `query_start_loc`（`ee03bfc`，`worker.py`、`window_metadata.py`）。
2. **验证图零拷贝复用 + `bucket <= 64` 图内融合 `lm_head + greedy`**（`ee03bfc` + `09e5dbf`，`verification_graph.py`、`verified_sampler.py`）：
   - 验证图直接零拷贝别名（alias）runner 常驻设备缓冲；
   - 在 `bucket <= 64` 时将 `lm_head` 与贪心采样融合进分页验证图（消除步末派发同步）；在 `bucket >= 96` 时保持图外切片，避免 `c16/c32` 在 padding 行上浪费 `lm_head` 计算。
3. **0.6B 草稿全面图化：Flash-Verify + 多槽 Pinned 环 + 32-token `chunk_graph` 追赶图**（`ee03bfc → 09e5dbf → 3e4f7b5`，`causal_draft.py`）：
   - 0.6B 草稿同步接入 Flash-Verify 注意力；
   - 将单槽 pinned 拷贝改为 6 槽 / 16 槽 pinned 异步输入环（排查并根除异步覆写竞态，`draft_check.py dsl` 由 `6/18` 回归恢复至 **`18/18`**）；
   - 新增 **32-token `chunk_graph` 追赶图** 与单次打包 D2H `.tolist()`，彻底消灭 `~260–295 ms` eager 追赶尖刺，`code/c1` 宿主机提议耗时从 **`11.07 ms` 骤降至 `5.28 ms`**！
4. **启动预热 `256-decode + 1x1024` 混合 Prefill 桶**（`3e4f7b5`，`prefill_graph.py`）：
   - 消除 `c32` 压测中途 `~0.85 s` 现场图捕获停顿。

### 7.3 复现命令（终版全量验收与服务启动）

```bash
git checkout qwen3-step6-final
cd "$repo_root/examples/pyasc-qwen3"

# 1. 全套单测、核心 60 文件 0 高阶 API 边界扫描、FastSyncInputPrep 单元测试与独立前向对拍
python -m pytest -q tests/test_core_api_boundary.py tests/test_fast_inputs.py
python -m pytest -q tests
PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/verify_forward.py "$MODEL" --steps 12

# 2. 启动终版混合投机服务（默认 40,960 上下文 + 全量 P0/P1/P2 优化）
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}' \
    --pyasc-causal-draft "$DRAFT_MODEL"
```

### 7.4 实测性能提升（Step 6 `3e4f7b5` vs Step 4 `782ca13` & Step 2）

| 代表评测用例 | Step 4 `782ca13`<br>`tok/s` (`TTFT / TPOT ms`) | **Step 6 终版 `3e4f7b5`**<br>`tok/s` (`TTFT / TPOT ms`) | 相对 Step 4 提升 | 相对 Step 2 纯 n-gram | 微观归因 |
|---|---:|---:|---:|---:|---|
| `code/c1_in1024_out256` | 153.63 (`104.3 / 6.12`) | **183.79** (`103.7 / 5.05`) | **+19.63%** | **+16.1%** | 平均接受保持 `5.38`，`propose_host_ms` `11.07 → 5.28 ms` |
| `seed17/c1_in1024_out256` | 295.84 (`104.2 / 2.98`) | **323.61** (`104.0 / 2.69`) | **+9.39%** | **+48.0%** | **反超官方 K15（`314.61`）**，达成 **11/11 全胜** |
| `seed17/c32_in1024_out256` | 1113.05 (`802.4 / 20.54`) | **1143.83** (`789.0 / 19.91`) | **+2.77%** | +6.8% | `256-decode` 混合桶预热消除 `~0.85 s` 卡顿 |
| `code/c8_in1024_out256` | 487.20 (`238.1 / 12.94`) | **495.74** (`237.2 / 12.72`) | **+1.75%** | +6.6% | `FastSyncInputPrep` + 图内 `lm_head+greedy` |
| `code/c8_in4096_out128` | 207.74 (`878.3 / 30.34`) | **208.11** (`916.3 / 30.00`) | **+0.18%** | +10.7% | 原生 40K 下零回退、TPOT 进一步下降 |

### 7.5 从 Step 6 到 Wave1

Step 6 的 Hybrid 吞吐在 11 组中均高于 Step 4，提升 0.07% 至 19.63%。Pure 在多请求下仍有较长的首 token 等待，例如 8 并发、1024 输入的代码补全平均要等 517.98 ms。另一个问题是投机调度即使不产生候选，也会引入额外的同步开销。下一章用 Pure 的 TTFT 和空提议对照 Z 分别评估这两项变化。

---

## 实验八（Step 7）· Wave1 全栈优化与端到端对照

**`qwen3-step7-wave1`** 的 Layer-3 验收使用 `7b4e3bb`，本分支对应代码为 `6f313d3`。`3e4f7b5`、官方默认 A 和 K15 均采用冻结的历史实测。11 组逐请求复核输入哈希、事件、输出长度和零前缀缓存命中。

按 0.3 节分别启动 B 和 C，观察下列路径。若要测单个开关的影响，可在 `wave1` 下只覆盖该项，保持输入和其余设置不变。下表给出整套配置的变化，无法由端到端结果单独推算每项优化的贡献。

| 路径 | 主要变化 | 可观察的指标 |
|---|---|---|
| 公共算子 | `paged_auto` 直接读取 NZ 页，按有效上下文选择预填充内核。`opt` 选择投影分块，`det_splitk` 固定解码和验证的归约边界，P6 融合向量操作 | 首 token 延迟、长上下文解码速率、B/Z/C 一致性 |
| Pure | `balanced` 为解码留出预算，限制连续接纳提示的节奏 | 多并发 TTFT 和输出吞吐 |
| Hybrid | 原生 2:1 GQA Rocket 草稿、增量 n-gram、`bucket_pack` 分配候选、160 行验证桶、图内选词与提交、同步快路径 | C 的吞吐和 TTFT，Z 与 B 的 TPOT 差 |

### 8.1 Step 0 到 Step 7 的输出吞吐（tok/s）

场景按**语料 · 并发数 · 输入/输出 token 数**标识。`code` 为代码补全，`seed17` 为随机压测。Step 0–1 使用纯 8B，Step 2 使用纯 n-gram，Step 3 起使用混合投机。Step 5 的长上下文数据见 6.3 节，Step 6 已包含该项优化。最后一列按表中显示的吞吐计算。

| 场景 | Step 0<br>初始 | Step 1<br>纯 8B | Step 2<br>n-gram | Step 3<br>+0.6B | Step 4<br>分页验证 | Step 6<br>40K + P2 | **Step 7**<br>Wave1 (`6f313d3`) | 较 Step 6 | Step 7 / Step 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code · 1 · 1024/256 | 33.26 | 45.66 | 158.25 | 152.00 | 153.63 | 183.79 | **210.01** | +14.26% | 6.31× |
| code · 8 · 1024/256 | 217.17 | 293.80 | 464.92 | 464.92 | 487.20 | 495.74 | **538.76** | +8.68% | 2.48× |
| code · 32 · 1024/256 | 678.03 | 749.38 | 955.87 | 955.87 | 1034.94 | 1041.13 | **1143.54** | +9.84% | 1.69× |
| code · 8 · 4096/128 | 123.07 | 143.54 | 187.95 | 187.95 | 207.74 | 208.11 | **238.96** | +14.82% | 1.94× |
| seed17 · 1 · 1024/256 | 33.32 | 45.88 | 218.70 | 278.95 | 295.84 | 323.61 | **369.87** | +14.29% | 11.10× |
| seed17 · 4 · 1024/256 | 99.60 | 167.96 | 300.45 | 300.45 | 304.43 | 310.16 | **335.26** | +8.09% | 3.37× |
| seed17 · 8 · 1024/256 | 218.90 | 298.10 | 467.33 | 467.33 | 496.50 | 502.35 | **549.35** | +9.36% | 2.51× |
| seed17 · 16 · 1024/256 | 440.55 | 503.38 | 791.08 | 791.08 | 817.81 | 826.78 | **903.06** | +9.23% | 2.05× |
| seed17 · 32 · 1024/256 | 673.42 | 756.82 | 1071.03 | 1071.03 | 1113.05 | 1143.83 | **1260.68** | +10.22% | 1.87× |
| seed17 · 1 · 4096/128 | 34.35 | 39.50 | 187.94 | 187.94 | 195.18 | 195.32 | **235.29** | +20.46% | 6.85× |
| seed17 · 8 · 4096/128 | 109.85 | 144.49 | 215.99 | 215.99 | 226.25 | 227.15 | **261.94** | +15.32% | 2.38× |

与 Step 6 相比，Step 7 的 **11/11** 组 Hybrid 吞吐均有提升，增幅为 **8.09% 至 20.46%**。Pure 的 11 组中有 5 组吞吐提高，变化范围为 -2.41% 至 +4.52%。[README 的性能测试章节](../README.md#性能测试)汇总了与官方基线的逐组实测对比。

### 8.2 与 vLLM-Ascend 默认 A 和 K15 对照

官方对照环境为 CANN 9.2.1、vLLM 0.30.0、`vllm-ascend 0.30.0.post2`。在独立环境中分别运行以下两条命令。

```bash
# 官方开箱默认（ACLGraph + 异步调度 + chunked prefill + APC，无投机）
vllm serve "$MODEL" --host 127.0.0.1 --port 8000

# K15 使用 1–4 gram，最多提议 15 个 token
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram","num_speculative_tokens":15,"prompt_lookup_min":1,"prompt_lookup_max":4}'
```

#### Step 7 输出吞吐（tok/s）

| 场景 | 默认 A | K15 | Pure B | Hybrid C | B / A | C / A | C / K15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code · 1 · 1024/256 | 39.88 | 134.42 | 46.06 | 210.01 | 1.15× | 5.27× | 1.56× |
| code · 8 · 1024/256 | 261.73 | 406.64 | 290.17 | 538.76 | 1.11× | 2.06× | 1.32× |
| code · 32 · 1024/256 | 702.30 | 775.96 | 744.02 | 1143.54 | 1.06× | 1.63× | 1.47× |
| code · 8 · 4096/128 | 141.91 | 203.45 | 151.25 | 238.96 | 1.07× | 1.68× | 1.17× |
| seed17 · 1 · 1024/256 | 39.88 | 314.61 | 46.25 | 369.87 | 1.16× | 9.27× | 1.18× |
| seed17 · 4 · 1024/256 | 144.28 | 252.69 | 163.87 | 335.26 | 1.14× | 2.32× | 1.33× |
| seed17 · 8 · 1024/256 | 257.43 | 388.51 | 292.38 | 549.35 | 1.14× | 2.13× | 1.41× |
| seed17 · 16 · 1024/256 | 443.25 | 709.55 | 497.95 | 903.06 | 1.12× | 2.04× | 1.27× |
| seed17 · 32 · 1024/256 | 697.30 | 942.90 | 751.94 | 1260.68 | 1.08× | 1.81× | 1.34× |
| seed17 · 1 · 4096/128 | 35.03 | 142.76 | 40.16 | 235.29 | 1.15× | 6.72× | 1.65× |
| seed17 · 8 · 4096/128 | 141.02 | 222.75 | 152.06 | 261.94 | 1.08× | 1.86× | 1.18× |

Hybrid 的 11 组吞吐均高于 A（**1.63×–9.27×**）和 K15（**1.17×–1.65×**）。在代码补全的 4 组中，Hybrid 为 A 的 1.63×–5.27×，为 K15 的 1.17×–1.56×。随机输入可能触发重复 token 循环，单路最高加速比不代表真实代码负载。Pure 达到 A 的 1.06×–1.16×。

#### Step 7 平均 TTFT / TPOT（ms）

TTFT 从请求开始计至首个非空输出事件。TPOT 为首末非空输出事件的时间差除以（输出 token 数 − 1）。百分比只比较相同模式下的首 token 延迟。

| 场景 | 默认 A | K15 | Pure B | B 的 TTFT 较 Step 6 | Hybrid C | C 的 TTFT 较 Step 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code · 1 · 1024/256 | 114.50 / 24.72 | 107.68 / 7.04 | 87.45 / 21.45 | -18.10% | 86.46 / 4.44 | -16.65% |
| code · 8 · 1024/256 | 444.14 / 28.88 | 265.69 / 16.00 | 219.35 / 26.64 | -57.65% | 221.01 / 11.56 | -6.84% |
| code · 32 · 1024/256 | 842.52 / 42.20 | 670.51 / 34.99 | 565.57 / 40.47 | -50.28% | 598.89 / 22.86 | -6.59% |
| code · 8 · 4096/128 | 1150.28 / 47.35 | 1014.08 / 29.50 | 734.87 / 47.12 | -42.49% | 772.01 / 25.97 | -15.75% |
| seed17 · 1 · 1024/256 | 115.40 / 24.72 | 106.80 / 2.77 | 88.18 / 21.36 | -18.55% | 86.71 / 2.37 | -16.59% |
| seed17 · 4 · 1024/256 | 291.89 / 26.65 | 218.69 / 12.54 | 173.15 / 23.75 | -48.45% | 154.41 / 9.28 | -13.81% |
| seed17 · 8 · 1024/256 | 444.67 / 29.39 | 271.39 / 16.13 | 219.01 / 26.44 | -57.77% | 224.51 / 12.01 | -8.78% |
| seed17 · 16 · 1024/256 | 609.30 / 33.73 | 383.08 / 18.74 | 353.55 / 30.65 | -56.91% | 338.85 / 13.51 | -8.55% |
| seed17 · 32 · 1024/256 | 841.90 / 42.53 | 637.54 / 24.96 | 564.21 / 40.02 | -50.36% | 744.87 / 17.97 | -5.60% |
| seed17 · 1 · 4096/128 | 411.95 / 25.52 | 410.04 / 3.82 | 339.92 / 22.41 | -20.74% | 335.77 / 1.63 | -21.51% |
| seed17 · 8 · 4096/128 | 1152.41 / 47.69 | 1069.78 / 23.09 | 735.21 / 46.83 | -42.48% | 874.57 / 20.30 | -17.15% |

Pure 的 TTFT 在 11/11 组中下降 **18.10% 至 57.77%**。Hybrid 的 TTFT 在 11 组中都低于 Step 6 和 A，10 组低于 K15。随机压测 32 并发时，Hybrid 为 744.87 ms，比 K15 的 637.54 ms 高 16.84%。

#### 空提议对照与同步开销

对每组的平均 TPOT 做差，再对 11 组等权平均。Z 的投机计数增量均为 0。

| 指标 | Step 6 · `3e4f7b5` | Step 7 · `qwen3-step7-wave1` |
|---|---:|---:|
| Z − B 平均 TPOT 差（ms/token） | 4.462 | **0.725**（-83.76%） |
| Z − B 墙钟时间差合计（s） | 34.605 | 10.109 |

11 组差值均缩小。两组 8 并发、4096 输入的 Z 解码间隔已短于 B。该差值受调度和执行路径共同影响，不能直接视为设备空闲时间。

### 8.3 Step 7 精度与工程红线验收

| 验收项 | Layer-3 实测结果 |
|---|---|
| 目标模型内部一致性 | `B == Z == C`，**476/476** 条序列、**113,152/113,152** 个输出位置的 token ID 完全相同 |
| GSM8K 前 100 题 | Pure 与 Hybrid 各 **92/100**，原始文本（含空白和标点）完全相同 **100/100**。Pure 用时 27.97 s，Hybrid 用时 **24.85 s** |
| 长上下文 | 两路输入哈希、长度、输出 ID 和文本匹配 **6/6**，大海捞针各命中 **3/3** |
| 全量 pytest | `python -m pytest -q tests` 通过 **773/773** 项 |
| 核心 API 边界 | `tests/test_core_api_boundary.py` 对 `adapters/`、`kernels/`、`models/` 的 **78** 个 Python 文件做 AST 扫描，禁止的高阶 API 调用 **0** 处命中 |
| 8B 独立前向 | `verify_forward.py --steps 12` 与 Transformers BF16 eager 在相同历史上比较，top-1 一致 **13/13**，全词表 logits 最低余弦相似度 **0.999333** |
| 0.6B DSL 草稿 | `draft_check.py dsl` 在 133、1029、1031 三个输入长度各核对 6 个 ID，**18/18** 匹配 |

精确一致限于 Wave1 同一批输入的 B、Z、C。跨版本与 `3e4f7b5` 比较，469/476 条序列完全相同，7 条差异集中在 8 并发、4096 输入的两组。GSM8K 计时包含客户端初始化，截止到结果文件关闭。A 和 K15 的冻结记录未提供同口径的 GSM8K 数据。

正式矩阵与 GSM8K 测量期间没有请求失败。其后 Hybrid 附加的 logits 探针因投机解码不支持 `logit_bias` 收到 HTTP 400，分支退出码为 1，未写入 `done`。该探针在测量区间之外。

### 8.4 Step 7 长上下文复核

每侧每个用例各测一次。16K、32K、40K 代码续写的 TTFT 分别为 Hybrid **1.83 / 4.89 / 6.65 s**、Pure **1.88 / 4.97 / 6.71 s**。两侧 480 个输出位置的 ID 全部相同。

| 用例 | 输入 / 输出 | B TTFT (s) | C TTFT (s) | B 解码 (tok/s) | C 解码 (tok/s) | B / C 检索 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `needle_16k` | 16,384 / 32 | 2.28 | 1.90 | 41.09 | 98.24 | 命中 / 命中 |
| `needle_32k` | 32,768 / 32 | 4.96 | 4.90 | 36.44 | 59.26 | 命中 / 命中 |
| `needle_40k` | 40,000 / 32 | 6.72 | 6.65 | 35.31 | 51.94 | 命中 / 命中 |
| `code_16k_out128` | 16,384 / 128 | 1.88 | 1.83 | 40.28 | 82.98 | — |
| `code_32k_out128` | 32,768 / 128 | 4.97 | 4.89 | 35.47 | 51.28 | — |
| `code_40k_out128` | 40,000 / 128 | 6.71 | 6.65 | 34.20 | 1014.36 | — |

Pure 首次 16K 检索实测 2.279 s，比约 1.85 s 的参考值高 23.18%。40K 代码续写中 Hybrid 分四次返回 128 个 token，首末事件相隔 125.20 ms。计入 TTFT 后端到端吞吐为 **18.90 tok/s**。旧版长测缺少输入哈希和输出 ID，6.3 节仅作历史参考。
