# Qwen3-8B 单卡推理

## 概述

本样例基于 PyAsc 在单张 32 GiB Ascend 910B4 上实现 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 原始 BF16 权重文本推理，默认支持原生 **40,960** 上下文，启用混合投机草稿时可选配 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)。样例提供两种运行方式，底层共用同一套纯底层 PyAsc 算子（`adapters/`、`kernels/`、`models/` 全部 78 个 Python 文件静态 AST 扫描保持 **0 处高阶 API 回退**）：

- **独立推理**：通过 `tests/verify_forward.py` 等入口完成模型加载、预填充（prefill）与逐 token 解码（decode），支持与 Transformers eager 逐 step 核对 logits 精度。
- **vLLM-Ascend 服务**：通过 Out-of-Tree（OOT）插件接入 vLLM-Ascend，同一入口提供**纯 8B** 与**混合投机**两种 OpenAI 兼容 HTTP 服务，支持直读分页 NZ 预填充注意力、确定性固定页块 Split-K 解码与验证、变长 n-gram 与可选 0.6B DSL 草稿。

完整阶梯式性能优化与复现实验步骤见 [Ascend 910B4 上基于 PyAsc 的 Qwen3-8B 推理性能优化实验指导手册](docs/Qwen3-8B_Ascend910B4_PyAsc_实验指导手册.md)。

## 运行环境要求

| 类别 | 要求（附已验证版本） |
| --- | --- |
| 操作系统 / 架构 | Linux AArch64 |
| AI 处理器 | Ascend 910B4（32 GiB HBM）；实测宿主机驱动 HDK 25.5.1 |
| CANN 版本 | 实测 CANN 9.1（官方 `vllm-ascend` 基线对照实测 CANN 9.2.1） |
| Python 版本 | 3.10 – 3.12（`pyproject.toml` 声明 `>=3.10`，全量实测基于 Python 3.12） |
| 构建依赖 | LLVM/MLIR（19.1.7 或 22.1.8）、本仓库源码构建的 PyAsc（见[快速入门](../../docs/quick_start.md#envready)） |
| PyAsc 独立前向、单测与 OOT 服务依赖 | PyTorch 2.10.0、torch_npu 2.10.0.post4、vLLM 0.23.0、vLLM-Ascend 0.23.0（前向对拍需 Transformers、单测需 pytest、AIME 评测需 EvalScope） |
| 官方 `vllm-ascend` 基线对照（独立镜像） | PyTorch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.30.0、vLLM-Ascend 0.30.0.post2 |

注意：

- 本样例仅支持 NPU 上板运行，PyAsc 构建与 CANN 环境配置见[快速入门](../../docs/quick_start.md#envready)。
- 上表软件版本为本样例完成全量单测、精度与性能复现的**已验证组合**，并非唯一固定约束。使用其他版本的 Python（`>=3.10`）或 CANN（如 9.1 / 9.2.x）时，需同步匹配对应版本的 `torch_npu`、`vllm` 与 `vllm-ascend` 并按需重测。
- PyAsc OOT 插件与官方基线对照依赖不同版本的 CANN 与 `vllm-ascend`，建议使用独立虚拟环境或容器隔离（共享同一宿主机驱动）。

## 目录结构

```text
examples/pyasc-qwen3/
├── README.md
├── docs/Qwen3-8B_Ascend910B4_PyAsc_实验指导手册.md  # 阶梯式性能优化实验指导手册（对比 vLLM-Ascend）
├── pyproject.toml                  # 安装包与 vllm.general_plugins 入口
├── kernels/                        # 独立前向、服务目标模型与可选 0.6B 草稿共用的 PyAsc 底层算子
│   ├── activation/                 # 融合 SwiGLU 激活（40-AIV 双缓冲常驻内核）
│   ├── attention/                  # 直读分页 NZ 预填充注意力、确定性固定页块 Split-K Flash-Verify 与解码注意力
│   ├── gemm/                       # Panel 权重排布、冷权重分块 Prefill/Decode/Verify Cube GEMM 与复用词表头
│   ├── norm_rope/                  # 融合残差 RMSNorm（FP32 sqrt+div 0-ULP）、Q/K Norm + RoPE + 同页合并 KV 写入
│   ├── embedding.py                # 词嵌入查表
│   ├── sampling.py                 # 设备端贪心采样（支持有效行裁切）
│   ├── topk_sampling.py            # Top-K / Top-P 设备端采样（K <= 32 快速路径）
│   ├── full_sampling.py            # 通用全词表随机采样与对数概率处理
│   ├── verified_sampling.py        # 投机解码设备端前缀验证、纠错与 bonus 提交
│   └── vector_reduce.py            # 底层向量归约原语
├── models/
│   └── qwen3_8b/                   # 独立权重加载、模型配置、Prefill 与 Decode 前向
├── adapters/
│   └── vllm_plugin/                # vLLM OOT 模型注册、平衡调度器、分页验证图、变长 n-gram 与 DSL 0.6B 草稿
└── tests/                          # 算子单测、核心 API 边界扫描、前向/服务验证与基准压测脚本
```

## 样例规格

| 参数 | Qwen3-8B（目标模型） | Qwen3-0.6B（可选草稿模型） |
| --- | --- | --- |
| 权重与激活数据类型 | BF16（`bfloat16`） | BF16（`bfloat16`） |
| 层数（`num_hidden_layers`） | 36 | 28 |
| 隐藏维度（`hidden_size`） | 4096 | 1024 |
| FFN 中间维度（`intermediate_size`） | 12288（SiLU / SwiGLU） | 3072（SiLU / SwiGLU） |
| 注意力头数（Q / KV，GQA 比例） | 32 / 8（4:1 GQA） | 16 / 8（原生 2:1 GQA） |
| 单头维度（`head_dim`） | 128 | 128 |
| 词表大小（`vocab_size`） | 151936（非绑定 `lm_head`） | 151936 |
| RMSNorm `eps` | `1e-6` | `1e-6` |
| 默认服务上下文与并发 | 最大上下文 40,960、批预算 4608 token、并发 32、显存比例 0.80、关闭 APC | 常驻显存约 1.62 GiB，仅在单路 1024-token 贪心 n-gram 短命中时介入 |
| KV 缓存页规格 | 128-token NZ 分页 | 独立草稿缓存（所有输出均由 8B 验证） |

## 样例实现

### 整体流程

```text
文本输入 / OpenAI HTTP 请求
    │  vLLM 分词、队列调度与 128-token KV 块管理（独立前向由 models/ 直接加载）
    ▼
词嵌入查表（kernels/embedding.py）
    │
    ▼
36 层解码器（纯底层 PyAsc 算子，可选 28 层 0.6B DSL 草稿）
    ├── 融合残差 RMSNorm（FP32 sqrt + div，0-ULP 对齐）
    ├── QKV 投影（冷权重分块 Cube GEMM，C.panel / C.nd）
    ├── 融合 Q/K Norm + RoPE + 同页合并 KV 写入
    ├── 注意力：直读分页 NZ 预填充（paged_auto）/ 确定性固定页块 Split-K 解码与验证（det_splitk）
    ├── O 投影（直读注意力 ND 输出）+ 残差 RMSNorm
    └── Gate/Up 投影 → 融合 SwiGLU（40-AIV 双缓冲）→ Down 投影
    │
    ▼
最终 RMSNorm + LM Head（M >= 64 门控 L1 复用）→ 设备端采样 / 图内融合前缀验证与提交
```

- **PyAsc 负责**：嵌入查表、8B 与可选 0.6B 全层前向、分页注意力、普通贪心验证提交，以及贪心与内置 `top_k` / `top_p` 设备端采样。
- **vLLM 负责**：HTTP/OpenAI 协议、请求队列、KV 缓存块管理、请求状态，以及含 `logprobs`、惩罚项（`presence_penalty` / `frequency_penalty` / `repetition_penalty`）或受限参数（`min_tokens`、`logit_bias`、`bad_words`、`allowed_token_ids`、结构化输出）的常规采样路径。

### 关键步骤

- **共享底层 PyAsc 算子与原生 40K 长上下文（两种模式共用）**：
  - **直读分页 NZ 预填充注意力（`paged_auto`）**：直接读取 128-token NZ KV 页（0 KV gather），按有效上下文长度在双头复用 `paged_v2`（`<=2048`）与四头共享 L1 KV + 原地 score/P 槽复用 `paged_v3`（`>2048`，工作区 `17.5 MiB`）之间自动分派，配合每 4 层流同步防止长上下文显存重试。
  - **冷权重分块 Cube GEMM 与向量融合**：基于 36 层独立冷权重实测分派 `C.panel`/`C.nd K256`（覆盖 `M=64..4608` 全桶，O 投影直读注意力 ND 输出免独立打包）；融合同页连续 KV 写回、40-AIV 双缓冲常驻 SwiGLU、双行残差 RMSNorm（FP32 `sqrt+div`）与 `M>=64` 门控 L1 复用词表头。
  - **确定性固定页块 Split-K 解码与验证（`det_splitk`）**：单请求解码（`<=4096` 自动走轻量单块图 `flash_decode`）与分组验证统一采用 32 页（4,096 token）固定逻辑页分块归并，消除 `PIPE_ALL` 屏障并确保 16K/32K/40K 下纯 8B 与混合投机 0-ULP 逐比特一致。
- **混合投机模式额外开启的优化**：
  - **桶感知变长提议与同步气泡压缩**：使用 `QwenSpecScheduler`、O(1) 增量后缀索引与按验证桶收益动态分配长度的 `bucket_pack` 策略，配合新增的 160 行验证桶（及 `M=160` 单遍冷权重验证 GEMM）；图内融合有效行 `lm_head + greedy + commit`（覆盖至 256 行桶），稳态步经单次合并 H2D、单次紧凑 D2H（`8 × 请求数` 字节）与验证图重叠更新，平均同步开销 `Z − B` 压降至 **`0.725 ms/token`**；验证图与混合图串行复用工作区节省约 `1.35 GiB` 显存。
  - **按需原生 2:1 GQA 0.6B DSL 草稿**：显式传入 `--pyasc-causal-draft` 时加载原生 16 查询头 / 8 KV 头的纯底层 DSL 0.6B 模型（`O`/`Down` `N_TILE=64` 提升 20 核利用率，单图两轮 `_block()` 第二轮仅重算 5 行），仅在独占单路贪心请求且 n-gram 短命中时介入，所有输出均经 8B 模型验证。
- **纯 8B 模式开启的优化**：使用 `WholePromptScheduler` 平衡调度（为解码行保留预算、软上限 1024 token 并保留整条长提示接纳，显著压缩高并发首字延迟）与异步预填充/解码混合批 ACLGraph。

### 核心接口

| 接口 | 用途 |
| --- | --- |
| `asc.jit` / `asc.ConstExpr` | 声明 AIC/AIV/MIX 内核并传递编译期分块与布局常量 |
| `asc.TPipe` / `asc.TBuf` / `asc.TQue` | 管理 AIV 片上 Unified Buffer（UB）内存分配与流水队列 |
| `asc.GlobalTensor` / `asc.GlobalAddress` | 映射全局内存（GM）输入输出、KV 页表与工作区偏移 |
| `asc.LocalTensor` / `asc.TPosition` | 显式定位 L1（`A1`/`B1`）、L0A/L0B（`A2`/`B2`）、L0C（`CO1`）与 UB 片上张量 |
| `asc.data_copy` / `asc.load_data` / `asc.mmad` / `asc.fixpipe` | 执行 GM ↔ L1/UB 搬运（含 ND2NZ）、L1 → L0 加载、Cube 矩阵乘累加与 L0C 写回 |
| `asc.set_flag` / `asc.wait_flag` / `asc.pipe_barrier` / `asc.cross_core_*` | 显式控制核内流水同步（`MTE1`/`MTE2`/`MTE3`/`M`/`V`/`FIX`/`S`）与 AIC/AIV 跨核同步 |
| `torch_npu_graph_capture` / `torch_npu_launch_batch` | 捕获/回放图并批量下发解码与投机验证内核，压低主机侧调度开销 |

> **Tensor API（`te`）演进说明**：本样例当前全部使用 PyAsc 底层基础接口（`basic` / `core` / `fwk`）实现。截至当前仓库版本，实验性 Tensor API 扩展（[experimental/te/README.md](../../experimental/te/README.md)）仅声明支持 Ascend 950PR/950DT（需搭配 `asc-devkit` 与 CANN 9.3.0），尚未确立 Ascend 910B 端到端支持；待 `te` 支持 Ascend 910B 后，再单开 PR 逐步评估与迁移。

### 分块、多核、流水线逻辑

- **多核切分**：Ascend 910B4 单卡包含 20 个 AIC（Cube 核）与 40 个 AIV（Vector 核）。预填充与验证/解码 GEMM、MIX 注意力算子按输出分块、请求组或 Split-K 页块切分至 Cube 核及配对 AIV 子核；0.6B 草稿的 `O`/`Down`（`N=1024`）使用 `N_TILE=64` 提升 20 核利用率；SwiGLU 等纯向量算子采用 40-AIV 常驻切分。
- **片上分块**：矩阵乘按 `GM → L1（A1/B1）→ L0A/L0B（A2/B2）→ L0C（CO1）` 逐级分块（冷权重预填充 GEMM 基于 `C.panel` / `C.nd K256` 覆盖 `M=64..4608`）；注意力预填充按 128-token NZ KV 页流式读取，`paged_v2` / `paged_v3` 将单 AIV 在线 Softmax 状态控制在 192 KB UB 容量内，消除全长 `scores / probs` 回写 GM；解码与验证统一按 32 页（4,096 token）固定逻辑页块切分以保证确定性归并顺序。
- **双缓冲与流水线同步**：Cube 核通过 L1/L0 双缓冲槽与 `MTE2_MTE1`、`MTE1_M`、`M_MTE1`、`FIX_M` 事件重叠权重加载、矩阵乘与 L0C 写回；MIX 注意力通过双工作区槽与跨核事件重叠 `QK/Softmax` 与上一块 `PV`；Flash-Verify 消除 `PIPE_ALL` 粗粒度屏障，减少流水气泡。

## 编译执行

### 端到端部署与测试流程

以下命令汇总了从环境安装、权重准备、服务启动到接口验证与性能测试的完整流程（以推荐吞吐的**混合投机模式**为例；后续相对路径均以 `examples/pyasc-qwen3` 为基准）：

```bash
# 1. 加载 CANN/ATB 环境（若镜像已预加载可跳过），从仓库任意目录安装 PyAsc 与本样例插件
source /usr/local/Ascend/cann/set_env.sh
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/pyasc-qwen3"
python -m pip install --no-deps -e .

# 2. 指定本地 BF16 权重目录（未下载时可通过 Hugging Face CLI 获取）
export MODEL="${MODEL:-$(hf download Qwen/Qwen3-8B --quiet)}"
# 可选：启用混合投机 0.6B 草稿时下载（不启用可省略）
export DRAFT_MODEL="${DRAFT_MODEL:-$(hf download Qwen/Qwen3-0.6B --quiet)}"

# 3.（终端 A）启动 vLLM-Ascend OOT 服务（混合投机模式，默认原生 40,960 上下文）
python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram"}' --pyasc-causal-draft "$DRAFT_MODEL"

# 4.（终端 B）服务就绪后验证接口一致性并执行 7 组标准随机压测（首次遇到新形状会触发编译与图捕获）
cd /path/to/pyasc/examples/pyasc-qwen3
export MODEL="/path/to/Qwen3-8B"
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"法国的首都是哪里？\"}],\"temperature\":0,\"max_tokens\":32}"
python tests/verify_service.py --base-url http://127.0.0.1:8000 --model "$MODEL" \
    --long-tokenizer "$MODEL" --wide-windows
python tests/bench_serve.py --model "$MODEL" --tokenizer "$MODEL" \
    --base-url http://127.0.0.1:8000 --result-dir results/pyasc
```

### 其他运行方式

- **纯 8B 服务 / 仅 n-gram 投机**：插件通过 `vllm.general_plugins` 中的 `pyasc_qwen3` 入口注册 `Qwen3ForCausalLM`，替换第 3 步的启动命令即可切换模式：

  ```bash
  # 仅自适应 n-gram 投机（不加载 0.6B 草稿，额外草稿显存 0 B；请确保未设置 PYASC_CAUSAL_DRAFT）
  python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000 \
      --speculative-config '{"method":"ngram"}'

  # 纯 8B 服务（无投机）
  python -m adapters.vllm_plugin.serve "$MODEL" --host 127.0.0.1 --port 8000
  ```

- **服务预设开关与单项覆盖**：入口默认启用完整优化预设（`--pyasc-preset wave1`）；如需对照未开启该预设的行为，可在启动命令追加 `--pyasc-preset baseline` 或设置 `PYASC_PRESET=baseline`。所有单项环境变量（如 `PYASC_PREFILL_ATTN`、`PYASC_PREFILL_GEMM`、`PYASC_FLASH_VERIFY`、`PYASC_SPEC_POLICY`、`PYASC_SPEC_FAST_LOOP`、`PYASC_DRAFT_ROCKET`）与 `--additional-config` 字段均优先于预设生效。

- **独立推理与精度验证**：在样例目录运行核心算子边界检查、全量单测和独立前向对拍：

  ```bash
  python -m pytest -q tests/test_core_api_boundary.py
  PYTHONPATH="$PWD:${PYTHONPATH:-}" python -m pytest -q tests
  PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/verify_forward.py "$MODEL" --steps 12
  ```

  - **全量单元测试与边界守卫**：`pytest -q tests` 在真实 910B4 上通过全部 **773 项**测试（0 失败、0 跳过），覆盖直读分页 NZ 预填充注意力、确定性固定页块 Split-K、冷权重分块 GEMM、向量融合算子、160 行验证桶、平衡调度器、变长投机打包与同步快路径；其中 `tests/test_core_api_boundary.py` 通过静态 AST 规则扫描 `adapters/`、`kernels/`、`models/` 全部 **78 个 Python 文件**，禁止出现 `torch_npu.npu_*`、AcLNn、ATB、`asc.adv.*`、Transformers 模型前向或 PyTorch 高阶矩阵/注意力计算调用，实测 **0 处命中**。
  - **独立前向对拍**：`tests/verify_forward.py` 在相同历史上逐 step 对比 BF16 Transformers eager 参考实现与 PyAsc 独立前向的 logits；在 910B4 上实测 **13/13 步（step 0–12）top-1 完全一致**，全词表 logits 最低余弦相似度 **`0.999333`**。
  - **RMSNorm / QK-norm 精度对齐**：`fused_add_rmsnorm` 与 `fused_qknorm_rope_kv` 使用纯底层 FP32 `asc.sqrt + asc.div`（0-ULP IEEE-754 精确，替代硬件 `asc.rsqrt` 近似）并在归一化前对齐 BF16 残差舍入语义。
  - **0.6B DSL 草稿独立验证**：原生 2:1 GQA 纯底层 DSL 0.6B 草稿对输入长度 133 / 1029 / 1031 的独立参考对拍保持 **18/18** 精确一致。
  - **任务级精度、投机自一致性与长上下文一致性**：
    - **GSM8K 首 100 题（5-shot 贪心）**：PyAsc 纯 8B 得分 **`92/100`**，PyAsc 混合投机得分 **`92/100`**，纯 8B 与混合的原始输出文本逐字完全一致 **`100/100`**（混合总用时 `24.85 s`），与官方 `vllm-ascend 0.30.0.post2` 默认基线 **`92/100`** 任务级等价。
    - **投机自一致性**：在全部 11 组共 476 条请求（113,152 个输出 token 位置）上，PyAsc 混合模式、PyAsc 纯 8B 与同目标空提议保持 **`100.00%`**（`476/476`、`113,152/113,152`）逐比特一致。
    - **16K / 32K / 40K 长上下文一致性**：在 16,384 / 32,768 / 40,000 token 大海捞针与代码续写共 6 组长文本测试中，PyAsc 纯 8B 与混合投机保持 **`6/6`（480/480 token）逐比特完全一致**，3 组大海捞针关键密钥全部精确命中（**`3/3`**）。

  > **注：** 跨不同算子栈或归约顺序变化时，BF16 累加舍入差异可能影响高并发批中极少数近边际候选 token 的选择，因此不对跨算子栈（PyAsc vs 官方 `vllm-ascend`）声明逐 token 完全无损；在相同 PyAsc 目标模型内部，投机与非投机路径保持 100% 逐比特自一致，标准任务精度与官方完全对齐。

## 性能测试

全部测试依次独占单张 **Ascend 910B4（32 GiB，HDK 25.5.1）**，使用同一份 Qwen3-8B BF16 权重，采用贪心解码（`temperature=0`）、固定输出长度（`ignore_eos`）、每组 2 次独立预热与 `4 × 并发数` 条正式请求，通过独立请求盐值确保官方与 PyAsc 前缀缓存命中增量均为 **`0`**。

评测包含两个输入语料完全独立的基准集合（共 476 条请求）：

- **`代码补全场景`（4 组，主基准）**：196 条真实 Python 源码补全请求（取自本仓库源文件切片），不含随机输入引发的退化死循环，作为核心性能对比基准。
- **`标准随机压测`（7 组，RandomDataset）**：280 条 vLLM `RandomDataset（seed=17）` 请求，对应 `vllm bench serve --dataset-name random` 标准压测口径。

各对比组配置如下：

- **官方默认（`vllm-ascend 0.30.0.post2`，无额外优化）**：官方镜像开箱即用默认参数（`vllm serve "$MODEL"`，不启用投机解码，默认开启 ACLGraph、异步调度、chunked prefill 与 APC）。
- **PyAsc 混合（默认完整优化）**：直读分页 NZ 预填充注意力 + 冷权重分块 GEMM + 固定 32 页 Split-K Flash-Verify + 向量融合 + 160 行验证桶 + 变长 `bucket_pack` 自适应 n-gram + 同步快路径 + 原生 2:1 GQA 0.6B DSL 草稿（默认原生 `40,960` 上下文）。
- **PyAsc 纯 8B（无投机）**：同一套底层 PyAsc 算子 + 平衡调度器 `WholePromptScheduler` + 异步混合批 ACLGraph（不启用投机解码，额外草稿显存 `0 B`，默认原生 `40,960` 上下文）。
- **官方同等投机优化（`vllm-ascend 0.30.0.post2` K15，查找 1–4）**：在官方镜像上开启同等查找范围（`prompt_lookup_min=1, prompt_lookup_max=4`）的 n-gram 投机解码（受官方 FIA TND 核限制最大 `num_speculative_tokens=15`）。

> **注：** 首次运行新形状时会触发一次性的内核编译或图捕获开销，后续请求复用缓存；下表指标均取自预热后的正式测量请求。

在独立官方环境中启动基线对照服务（结束前一个服务后再切换另一个）：

```bash
# 官方默认（无额外优化）
vllm serve "$MODEL" --host 127.0.0.1 --port 8000

# 官方同等投机优化（n-gram K15，查找 1–4）
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --speculative-config '{"method":"ngram","num_speculative_tokens":15,"prompt_lookup_min":1,"prompt_lookup_max":4}'
```

客户端可使用样例自带脚本复现 `标准随机压测`（7 组）并核对门槛：

```bash
python tests/bench_serve.py --model "$MODEL" --tokenizer "$MODEL" \
    --base-url http://127.0.0.1:8000 --result-dir results/pyasc
python tests/check_benchmarks.py results/official results/pyasc
```

### 对比官方默认配置（无额外优化）

下表以**官方默认 `vllm-ascend 0.30.0.post2`（不开启投机等额外优化）**为主对照基线，展示 PyAsc 开启全部优化（**混合投机**）及无投机模式（**纯 8B**）的端到端表现。指标定义如下：

- **输出吞吐（tok/s）**：所有成功请求的输出 token 总数除以整组测量墙钟时长。
- **吞吐比值**：相同负载下 PyAsc 输出吞吐除以官方默认输出吞吐。
- **平均 TTFT / TPOT（ms）**：从发出请求到收到首 token 的平均延迟（Time to First Token）及后续每 token 平均解码间隔（Time Per Output Token）。

#### 代码补全场景（4 组，主基准）

| 并发数 | 输入 / 输出 | PyAsc 混合（tok/s） | PyAsc 纯 8B（tok/s） | 官方默认（tok/s） | 混合 / 默认 | 纯 8B / 默认 | PyAsc 混合平均 TTFT / TPOT（ms） | 官方默认平均 TTFT / TPOT（ms） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 / 256 | **210.01** | 46.06 | 39.88 | **5.27×** | 1.15× | 86.5 / 4.44 | 114.5 / 24.72 |
| 8 | 1024 / 256 | **538.76** | 290.17 | 261.73 | **2.06×** | 1.11× | 221.0 / 11.56 | 444.1 / 28.88 |
| 32 | 1024 / 256 | **1143.54** | 744.02 | 702.30 | **1.63×** | 1.06× | 598.9 / 22.86 | 842.5 / 42.20 |
| 8 | 4096 / 128 | **238.96** | 151.25 | 141.91 | **1.68×** | 1.07× | 772.0 / 25.97 | 1150.3 / 47.35 |

在主基准 `代码补全场景`（4 组）上，PyAsc 混合模式相比官方默认实现 **`1.63×–5.27×`** 吞吐加速，且全部 4 组的平均 TTFT 与 TPOT 均大幅低于官方默认；不启用投机的 PyAsc 纯 8B 在全部 4 组上亦全面领先官方默认（吞吐 `+5.9%` 至 `+15.5%`，平均 TTFT 较官方默认缩短 **`23.6%–50.6%`**，如 `c8 1024/256` 仅 `219.4 ms` vs 官方 `444.1 ms`、`c32 1024/256` 仅 `565.6 ms` vs 官方 `842.5 ms`）。

#### 标准随机压测（7 组，RandomDataset）

| 并发数 | 输入 / 输出 | PyAsc 混合（tok/s） | PyAsc 纯 8B（tok/s） | 官方默认（tok/s） | 混合 / 默认 | 纯 8B / 默认 | PyAsc 混合平均 TTFT / TPOT（ms） | 官方默认平均 TTFT / TPOT（ms） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 / 256\* | **369.87** | 46.25 | 39.88 | **9.27×** | 1.16× | 86.7 / 2.37 | 115.4 / 24.72 |
| 1 | 4096 / 128 | **235.29** | 40.16 | 35.03 | **6.72×** | 1.15× | 335.8 / 1.63 | 411.9 / 25.52 |
| 4 | 1024 / 256 | **335.26** | 163.87 | 144.28 | **2.32×** | 1.14× | 154.4 / 9.28 | 291.9 / 26.65 |
| 8 | 1024 / 256 | **549.35** | 292.38 | 257.43 | **2.13×** | 1.14× | 224.5 / 12.01 | 444.7 / 29.39 |
| 16 | 1024 / 256 | **903.06** | 497.95 | 443.25 | **2.04×** | 1.12× | 338.8 / 13.51 | 609.3 / 33.73 |
| 32 | 1024 / 256 | **1260.68** | 751.94 | 697.30 | **1.81×** | 1.08× | 744.9 / 17.97 | 841.9 / 42.53 |
| 8 | 4096 / 128 | **261.94** | 152.06 | 141.02 | **1.86×** | 1.08× | 874.6 / 20.30 | 1152.4 / 47.69 |

\* `标准随机压测` 并发 1、1024/256 输入会触发 2–3 种 token 退化重复循环，导致投机接受率极高。在全部 11 组负载上，PyAsc 混合模式实现 **`1.63×–9.27×`** 加速，PyAsc 纯 8B 实现 **11/11 全胜官方默认**（吞吐 `1.06×–1.16×`，TTFT 降低 `17.5%–50.8%`）。

### 补充对照：官方开启同等投机优化（vLLM-Ascend K15，查找 1–4）

为进一步对比双方均启用投机解码优化的表现，下表补充官方 `vllm-ascend 0.30.0.post2` 开启同等查找范围（1–4）n-gram 投机解码（`K15`）的实测结果。

| 评测场景 | 并发 · 输入/输出 | PyAsc 混合（tok/s） | 官方 K15（tok/s） | 吞吐比值（PyAsc / K15） | PyAsc 混合平均 TTFT / TPOT（ms） | 官方 K15 平均 TTFT / TPOT（ms） | PyAsc 0.6B 提议占比 |
|---|---|---:|---:|---:|---:|---:|---:|
| 代码补全场景 | `1 · 1024/256` | **210.01** | 134.42 | **1.56×** (+56.2%) | 86.5 / 4.44 | 107.7 / 7.04 | 23.6% |
| 代码补全场景 | `8 · 1024/256` | **538.76** | 406.64 | **1.32×** (+32.5%) | 221.0 / 11.56 | 265.7 / 16.00 | 0.0% |
| 代码补全场景 | `32 · 1024/256` | **1143.54** | 775.96 | **1.47×** (+47.4%) | 598.9 / 22.86 | 670.5 / 34.99 | 0.0% |
| 代码补全场景 | `8 · 4096/128` | **238.96** | 203.45 | **1.17×** (+17.5%) | 772.0 / 25.97 | 1014.1 / 29.50 | 0.0% |
| 标准随机压测 | `1 · 1024/256`\* | **369.87** | 314.61 | **1.18×** (+17.6%) | 86.7 / 2.37 | 106.8 / 2.77 | 25.2% |
| 标准随机压测 | `1 · 4096/128` | **235.29** | 142.76 | **1.65×** (+64.8%) | 335.8 / 1.63 | 410.0 / 3.82 | 0.0% |
| 标准随机压测 | `4 · 1024/256` | **335.26** | 252.69 | **1.33×** (+32.7%) | 154.4 / 9.28 | 218.7 / 12.54 | 0.0% |
| 标准随机压测 | `8 · 1024/256` | **549.35** | 388.51 | **1.41×** (+41.4%) | 224.5 / 12.01 | 271.4 / 16.13 | 0.0% |
| 标准随机压测 | `16 · 1024/256` | **903.06** | 709.55 | **1.27×** (+27.3%) | 338.8 / 13.51 | 383.1 / 18.74 | 0.0% |
| 标准随机压测 | `32 · 1024/256` | **1260.68** | 942.90 | **1.34×** (+33.7%) | 744.9 / 17.97 | 637.5 / 24.96 | 0.0% |
| 标准随机压测 | `8 · 4096/128` | **261.94** | 222.75 | **1.18×** (+17.6%) | 874.6 / 20.30 | 1069.8 / 23.09 | 0.0% |

- **官方同优化支持边界**：官方 `vllm-ascend 0.30.0.post2` 的 n-gram 受 FIA TND 核限制最大窗口为 `K=15`；官方启用独立 `draft_model`（Qwen3-0.6B）在默认图捕获模式下存在启动报错（[vllm-ascend #23201](https://github.com/vllm-project/vllm-ascend/issues/23201)），回退至 eager 模式在 `代码补全场景 bs=1 · 1024/256` 实测仅 `12.87 tok/s`。
- **对比结论**：在 `代码补全场景`（4 组）与 `标准随机压测`（7 组）全部 11 组负载上，PyAsc 混合模式实现 **11/11 全面领先官方 K15**（**`+17.5%` 至 `+64.8%`**）与 **11/11 全面领先官方默认**（**`1.63×–9.27×`**）：其中 `代码补全场景 bs=1` 达 `210.01 tok/s`（`+56.2%` vs K15）、`bs=32` 达 `1143.54 tok/s`（`+47.4%` vs K15）、长上下文 `8 · 4096/128` 达 `238.96 tok/s`（`+17.5%` vs K15）；`标准随机压测 bs=32` 达 `1260.68 tok/s`（`+33.7%` vs K15）、`8 · 4096/128` 达 `261.94 tok/s`（`+17.6%` vs K15）。
- **0.6B 草稿行为与显存**：显式启用 `--pyasc-causal-draft` 时，0.6B 草稿常驻显存约 `1.62 GiB`（共享验证工作区后不压缩主模型 KV 容量），仅在单路 1024-token 贪心场景介入（`代码补全场景` 占 `23.6%`、`标准随机压测` 占 `25.2%`），其余 9 组均为 100% n-gram 提议。

### 长上下文实测（原生 40,960 上下文：16K / 32K / 40K）

默认启动即支持 Qwen3-8B 原生 **40,960** 上下文，下表为单卡 910B4 上 16K / 32K / 40K 大海捞针与代码续写的实测结果（全部 6 组 PyAsc 纯 8B 与混合模式输出 **`6/6` 逐字符完全一致**）：

| 测试项 | 输入 / 输出 | 大海捞针命中 | 纯 8B TTFT / 解码吞吐 | 混合 TTFT / 解码吞吐 | 纯 8B vs 混合输出 |
|---|---:|:---:|---:|---:|:---:|
| `needle_16k` | 16,384 / 32 | **命中**（`PYASC-16K-49182`） | 2.28 s / 41.09 tok/s | **1.90 s** / 98.24 tok/s | **完全一致** |
| `needle_32k` | 32,768 / 32 | **命中**（`PYASC-32K-83721`） | 4.96 s / 36.44 tok/s | **4.90 s** / 59.26 tok/s | **完全一致** |
| `needle_40k` | 40,000 / 32 | **命中**（`PYASC-40K-65209`） | 6.72 s / 35.31 tok/s | **6.65 s** / 51.94 tok/s | **完全一致** |
| `code_16k_out128` | 16,384 / 128 | — | 1.88 s / 40.28 tok/s | **1.83 s** / 82.98 tok/s | **完全一致** |
| `code_32k_out128` | 32,768 / 128 | — | 4.97 s / 35.47 tok/s | **4.89 s** / 51.28 tok/s | **完全一致** |
| `code_40k_out128` | 40,000 / 128 | — | 6.71 s / 34.20 tok/s | **6.65 s** / 1014.36 tok/s\* | **完全一致** |

\* `code_40k_out128` 在混合模式下通过 n-gram 命中代码后缀分 4 步突发输出 128 token（首末输出事件间隔 `125.2 ms`），计入首 token 等待后的端到端输出吞吐为 `18.90 tok/s`（纯 8B 为 `12.27 tok/s`）。

## 其他工具

- **服务一致性检查**：`python tests/verify_service.py --base-url http://127.0.0.1:8000 --model "$MODEL" --long-tokenizer "$MODEL" --wide-windows` 验证冷启动、重放、多并发及跨 128-token KV 页边界的 64-token 贪心输出。
- **核心算子边界扫描**：`python -m pytest -q tests/test_core_api_boundary.py` 静态扫描核心目录全部 Python 源码，确保 0 处高阶 API 回退。
- **基准脚本与门槛核验**：`tests/bench_serve.py` 运行 `标准随机压测`（7 组）的 `vllm bench serve` 测量，`tests/check_benchmarks.py` 对比基线与插件结果目录并校验吞吐与延迟门槛。
- **单算子与子模块基准**：`tests/perf/` 提供预填充注意力、冷权重 GEMM、Flash-Verify Split-K、0.6B 草稿与同步调度诊断脚本，均支持在单卡 910B4 上独立运行对照。
- **AIME 推理评测**：`tests/eval_aime.py` 与 `tests/summarize_aime.py` 通过 EvalScope 运行并汇总 AIME 2024/2025 推理评测。
