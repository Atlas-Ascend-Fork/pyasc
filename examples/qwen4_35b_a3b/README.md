# Qwen4-35B-A3B 单卡推理

## 概述

本样例基于 PyAsc 在单张 Ascend 950PR（128 GiB）上实现 Qwen4-35B-A3B 原始 BF16 权重推理，支持文本、图像和视频输入。样例提供两种运行方式，底层共用同一套 PyAsc 算子：

- **独立推理**：通过 `tools/generate.py` 完成模型加载、多模态前向与贪心解码，支持与 Transformers eager 逐 token 核对精度。
- **vLLM-Ascend 服务**：通过 Out-of-Tree（OOT）插件注册主模型与 MTP 草稿模型，提供 OpenAI 兼容 HTTP 服务，支持分块预填充、分页 KV 缓存、最高 256K 上下文、多并发解码和原生 MTP 推测解码。

## 运行环境要求

| 类别 | 要求 |
| --- | --- |
| AI 处理器 | Ascend 950PR（128 GiB） |
| CANN 版本 | 9.2.2 及以上（需支持 Ascend 950PR） |
| Python 版本 | 3.11 / 3.12 |
| 基础依赖 | 本仓库构建的 PyAsc、PyAV 19.0.2 |
| 独立推理依赖 | PyTorch 2.12.0、torch_npu 2.12.0.post3、Transformers（源码安装，见下文）、torchvision 0.27.0 |
| vLLM 服务依赖 | PyTorch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.34.0、vLLM-Ascend 0.34.0rc1（A5）、Transformers 5.19.0、triton-ascend 3.6.0.post2 |

注意：

- 本样例仅支持 NPU 上板运行，PyAsc 构建与 CANN 环境配置见[快速入门](../../docs/quick_start.md#envready)。
- 使用不同版本的 CANN 或 Python 时，需同步匹配对应版本的 `torch_npu` 与 `vllm-ascend`。
- 独立推理与 vLLM 服务依赖不同版本的 PyTorch 和 Transformers，建议分别创建虚拟环境；vLLM 环境请保留 `triton-ascend==3.6.0.post2`，避免被 PyPI 的 `triton` 覆盖。

## 目录结构

```text
examples/qwen4_35b_a3b/
├── README.md
├── pyproject.toml              # 安装配置与 vllm.general_plugins 入口
├── src/qwen4_35b_a3b/
│   ├── model/                  # 独立推理加载、输入处理与生成循环
│   ├── kernels/                # 独立推理与 vLLM 插件共用的 PyAsc 算子
│   │   ├── attention/          # QSA、RoPE 与分页 KV 缓存
│   │   ├── deltanet/           # Gated DeltaNet、递归状态与分页因果卷积
│   │   ├── layers/             # 词嵌入、归一化、Hyper-Connections、PLE（Per-Layer Embedding）与 MTP 融合
│   │   ├── linear/             # 线性投影与分块矩阵乘
│   │   ├── moe/                # 专家路由、分组矩阵乘与输出合并
│   │   ├── runtime/            # NPU 流算子下发与 NPUGraph 重放
│   │   ├── sampling/           # 贪心、随机采样与 logits 约束过滤
│   │   └── vision/             # 视觉编码与多模态嵌入合并
│   └── vllm_plugin/            # vLLM 主模型与 MTP 草稿模型注册、前向与分页缓存管理
├── tests/                      # 算子、组件与 vLLM 工作进程单元测试
└── tools/                      # 独立推理、精度核对、性能测试与采集脚本
```

## 样例实现

### 整体流程

```text
文本 / 图片 / 视频输入
    │  主机解码媒体并分词；多模态经 PyAsc 视觉编码器提取特征
    ▼
词嵌入 + 多模态嵌入合并 → Hyper-Connections 4 路残差扩展（[T, 4, 2048]）
    │
    ▼
40 层混合解码器（每层：注意力子块 + MoE 子块，子块前后执行 4 路混合与残差注入）
    ├── 30 层 Gated DeltaNet：因果卷积 → 门控归一化 → 分块扫描（预填充）/ 分页递归（解码）
    ├── 10 层 QSA：RoPE 与分页 KV 写入 → 索引打分选 Top-2048 → 稀疏注意力计算
    └── 40 层 MoE：路由 Top-8 分发 → 分组 Gate/Up + SwiGLU → 分组 Down + 共享专家合并
    │
    ▼
最终 4 路合并 + LM Head → PyAsc 采样 / 约束过滤
    │
    └──（可选 MTP）1 层草稿模型生成 K 个候选 token → 主模型并行验证并在设备端回滚状态
```

独立推理与 vLLM-Ascend 服务共用 `kernels/` 中的 PyAsc 算子。输入经词嵌入（多模态请求先经视觉编码器提取特征）进入 40 层解码器，逐层完成注意力与 MoE 计算后输出 logits 并采样；开启 MTP 时，1 层草稿模型负责一次预测多个候选 token，再交给主模型并行验证。

### 关键步骤

1. **输入处理与 Hyper-Connections 残差连接**

   主机侧完成文本分词与图片/视频解码后，NPU 侧通过视觉编码算子（`vision/`）提取视觉特征，与词嵌入合并进入解码器；第 1 层同时结合 PLE（Per-Layer Embedding，`ple_gate.py`）补充词表特征。

   Qwen4 在每个子块前后采用 4 路并行的 Hyper-Connections 残差结构（总宽度 `4 × 2048 = 8192`），需先归一化并计算门控权重，再混合更新 4 路状态。为减少大尺寸中间张量在 Global Memory 上的读写，样例将升维投影与 4 路混合融合到同一个 MIX 算子中执行（`hyper_connection.py`）。

2. **混合注意力：Gated DeltaNet 与 QSA 稀疏注意力**

   - **30 层 Gated DeltaNet（线性注意力，16 QK 头 / 32 V 头 / 头维 128）**：输入先经过分页因果卷积（`sequence_cube.py`）与门控归一化（`delta_gate.py`），再更新固定大小的递归状态，计算量不随历史长度线性增长。预填充阶段按 64 个 token 分块计算（`chunk_bf16.py`），通过双缓冲将 FP32 递归状态常驻 Unified Buffer，避免每个分块反复写回 Global Memory；解码阶段直接在分页缓存上逐 token 更新状态（`recurrent.py`）。
   - **10 层 QSA（稀疏注意力，16 Q 头 / 2 KV 头 / 头维 256）**：支持最高 256K 上下文。当历史长度超过 2048 个 token 时，索引器先对压缩后的 Key 打分，选出相关性最高的 2048 个历史 token（`index_score.py`），再仅对选中分块执行分页注意力计算（`sparse_cube.py`、`paged_decode.py`），大幅降低长上下文下的计算与访存开销。

3. **MoE 混合专家（256 选 8 + 共享专家）**

   每层包含 256 个路由专家（每个 token 激活 Top-8，中间维度 512）和 1 个共享专家。路由打分与共享专家前置投影合并为一次矩阵乘，随后按批大小选择不同执行路径：
   - **小批解码（`B ≤ 16`）**：直接按激活专家任务在 Cube 核上并行计算，减少数据重排开销（`decode_experts.py`）。
   - **高并发解码与预填充（`B > 16`）**：先在 Vector 核上按专家编号对 token 重新分组打包，再由 Cube 核按专家批量执行 Gate/Up、SwiGLU 与 Down 投影，最后与共享专家结果合并输出（`grouped_experts.py`、`routed_combine.py`）。

4. **MTP 推测解码与 NPUGraph**

   - **MTP 推测解码**：1 层草稿模型复用主模型词嵌入与 `lm_head`，结合主模型隐藏状态一次预测 `K`（1–3）个候选 token（`mtp.py`）；主模型单次前向并行验证全部候选后，在设备端直接按实际接受长度回滚未接受部分的缓存状态（`speculative.py`、`paged_verify.py`），降低单步解码延迟。
   - **NPUGraph 重放**：解码阶段算子数量多、单算子耗时短。服务需使用单卡 BF16 与 `--enforce-eager`，插件会为常规解码（批大小 1–64）及等长 MTP 验证批次（总验证 token 数 ≤ 64、序列长度 ≤ 16384）捕获并重放 NPUGraph（`decode_graph.py`、`spec_graph.py`），其余混合批次自动回退到 eager 执行，显著减少主机侧算子下发开销。

### 分块、多核、流水线逻辑

- **多核切分**：Ascend 950PR 单卡包含 28 个 AIC（Cube 核）与 56 个 AIV（Vector 核）。矩阵乘与 MIX 算子固定启动 28 个核循环领取输出分块或专家任务；Vector 算子按 56 核切分，小规模输入按实际行数或头数启动，保持各核负载均衡。
- **片上分块**：矩阵乘按 `Global Memory → L1（A1/B1）→ L0A/L0B（A2/B2）→ L0C（CO1）` 逐级分块，将单核片上缓冲控制在硬件容量内（L1 ≤ 512 KiB、L0A/L0B ≤ 64 KiB、L0C ≤ 256 KiB、Unified Buffer ≤ 256 KiB）。长序列算子按固定块长切分（如 DeltaNet 64 token、QSA Top-2048）以适配片上空间与 Cube 16 对齐要求。
- **双缓冲与同步**：核心 Cube 与 Vector 算子均采用双缓冲（Double Buffer），通过 `set_flag` / `wait_flag` 重叠数据搬运、计算与结果写回；MIX 融合算子通过 `cross_core_set_flag` / `cross_core_wait_flag` 实现 AIC 与 AIV 之间的核间同步，使矩阵乘与矢量后处理并行执行。

## 编译执行

### 端到端部署与测试流程

完成[快速入门](../../docs/quick_start.md#envready)中的 CANN 与构建准备后，可按以下完整流程依次完成编译安装、准备权重（[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 原始 BF16 权重约 106 GiB，含 33 个 safetensors 分片）、启动 vLLM-Ascend 服务及性能测试：

```bash
# 1. 加载 CANN 环境，在 vLLM 服务环境中安装 PyAsc 与本样例
source /usr/local/Ascend/ascend-toolkit/set_env.sh
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/qwen4_35b_a3b"
python -m pip install --no-deps . && python -m pip install 'av==19.0.2'
export OMP_NUM_THREADS=1

# 2. 指定本地权重目录（未下载时可取消注释下方命令通过 Hugging Face CLI 获取）
export MODEL="/path/to/Qwen4-35B-A3B"
# export MODEL="$(hf download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb)"

# 3.（终端 A）启动 vLLM-Ascend 服务（常规并发：16K 上下文，最多 64 并发，支持多模态）
export VLLM_USE_RUST_FRONTEND=0
serve=(vllm serve "$MODEL" --served-model-name Qwen4-35B-A3B --dtype bfloat16 --tensor-parallel-size 1
       --enforce-eager --trust-remote-code --enable-chunked-prefill --no-enable-prefix-caching)
mm='{"image":{"count":1,"width":640,"height":384},"video":{"count":1,"width":640,"height":384,"num_frames":8}}'
"${serve[@]}" --max-model-len 16384 --max-num-seqs 64 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.94 --limit-mm-per-prompt "$mm"

# 4.（终端 B）服务就绪后验证接口并执行性能测试（首次遇到新输入形状会触发编译与图捕获，耗时略长）
cd /path/to/pyasc/examples/qwen4_35b_a3b
export MODEL="/path/to/Qwen4-35B-A3B"
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32
}'
python tools/bench_serve.py --base-url http://127.0.0.1:8000 --model Qwen4-35B-A3B \
    --tokenizer "$MODEL" --save-detailed --result-dir results/oot \
    --warmups 1 --waves 4 --shape 1x1024x256 --shape 1x4096x128
```

### 其他运行方式

- **MTP 推测解码与 256K 长上下文**：复用上述 `serve` 数组，替换第 3 步的启动参数即可：

  ```bash
  # MTP 推测解码（16K 上下文，最多 32 并发，K=1/2/3）
  "${serve[@]}" --max-model-len 16384 --max-num-seqs 32 --max-num-batched-tokens 8192 \
      --gpu-memory-utilization 0.95 --speculative-config '{"method":"mtp","num_speculative_tokens":2}'

  # 256K 长上下文（单并发）
  "${serve[@]}" --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.95
  ```

- **独立推理与精度验证**：在独立推理环境中按第 1 步安装 PyAsc 与本样例后，安装对应 Transformers 版本并运行 `tools/generate.py`（省略 `--verify` 直接生成；`--image` / `--video` 可按需传入本地路径）：

  ```bash
  # 安装包含 Qwen4MoeForConditionalGeneration 的 Transformers 源码提交
  revision=cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9
  python -m pip install "transformers @ git+https://github.com/huggingface/transformers.git@$revision" \
      'accelerate==1.16.0' tiktoken xgrammar pillow
  python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torchvision==0.27.0+cpu'

  python tools/generate.py "$MODEL" --prompt '法国的首都是哪里？' --max-new-tokens 16 --verify
  ```

## 性能测试

以下为单卡 Ascend 950PR（128 GiB）、CANN 9.2.2、vLLM 0.34.0 + vLLM-Ascend 0.34.0rc1 下的原始 BF16 服务实测数据（工具：`tools/bench_serve.py` / `vllm bench serve`）。指标说明：**输出吞吐量**为输出总 token 数除以含预填充的总耗时；**TTFT / TPOT** 均为 P50 延迟；**平均步长**为 `1 + 每轮平均接受草稿 token 数`。

### 常规并发

使用常规并发配置（16K 上下文、最多 64 并发），随机输入（种子 17）、贪心解码并固定输出长度：

| 并发数 | 输入 / 输出（token） | 输出吞吐量（tok/s） | TTFT P50（ms） | TPOT P50（ms） |
|---:|---:|---:|---:|---:|
| 1 | 1024 / 256 | 134.41 | 79.5 | 7.15 |
| 1 | 4096 / 128 | 108.66 | 229.3 | 7.48 |
| 1 | 8192 / 256 | 104.85 | 445.4 | 7.83 |
| 4 | 1024 / 256 | 329.44 | 246.2 | 11.42 |
| 8 | 1024 / 256 | 486.97 | 435.1 | 14.76 |
| 16 | 1024 / 128 | 584.91 | 753.8 | 21.58 |
| 32 | 1024 / 256 | 888.87 | 1154.7 | 31.18 |
| 64 | 128 / 512 | 1403.58 | 489.6 | 44.70 |
| 64 | 1024 / 256 | 1043.32 | 2211.6 | 47.93 |

### 256K 长上下文

使用 256K 单并发配置，各窗口冷启动与预热后输出逐一一致：

| 上下文规模 | 输入 + 输出（token） | 预热后总耗时 | TTFT | TPOT | 长文本检索 |
|---|---:|---:|---:|---:|---|
| 64K | 65504 + 32 | 6.36 s | 6.10 s | 8.33 ms | 通过（54,025 token，5.14 s） |
| 128K | 131040 + 32 | 13.89 s | 13.63 s | 8.48 ms | 通过（107,951 token，11.07 s） |
| 256K | 262112 + 32 | 30.98 s | 30.71 s | 8.86 ms | 通过（215,901 token，24.40 s） |

### 多模态与采样约束

沿用常规并发配置：图片为 384×384（217 输入 token）、视频为 224×224×8 帧（187 输入 token），输出 32 token（计时含媒体处理）；采样约束文本为 128/128 token，启用允许列表、logit 偏置、禁用词与重复惩罚（`temperature=0.7`）：

| 场景 | 并发数 | 输出吞吐量（tok/s） | TTFT P50（ms） | TPOT P50（ms） |
|---|---:|---:|---:|---:|
| 图片 | 1 / 4 | 114.00 / 255.81 | 65.8 / 160.8 | 7.03 / 10.85 |
| 视频 | 1 / 4 | 113.32 / 260.38 | 67.0 / 147.3 | 7.02 / 11.05 |
| 带采样约束文本 | 1 / 4 | 135.53 / 365.06 | 37.0 / 93.2 | 7.13 / 10.34 |

### MTP 推测解码

使用 MTP 配置（16K 上下文、最多 32 并发），真实提示词贪心解码（两轮均值）；23 项多场景回归中 `K=1/2/3` 与 `K=0` 输出 token ID 及 Top-2 logprobs 逐步一致：

| 负载（输入 / 输出 token） | 并发数 | K=0 吞吐（tok/s） | K=1 吞吐（tok/s） | K=2 吞吐（tok/s） | K=0 → K=2 TPOT（ms） | K=2 接受率 / 平均步长 |
|---|---:|---:|---:|---:|---:|---:|
| Python 代码（755 / 512） | 1 | 137.45 | 189.36 | 214.71 | 7.13 → 4.49 | 74.27% / 2.49 |
| Python 代码（755–765 / 512） | 4 | 350.85 | 459.69 | 491.58 | 10.96 → 7.52 | 72.57% / 2.45 |
| Python 代码（755–770 / 256） | 16 | 758.35 | 863.43 | 878.01 | 18.35 → 13.83 | 66.78% / 2.34 |
| 英文技术说明（837 / 512） | 1 | 138.57 | 183.72 | 208.10 | 7.06 → 4.63 | 72.49% / 2.45 |
| 英文技术说明（837 / 512） | 4 | 341.82 | 437.65 | 456.56 | 11.27 → 7.99 | 69.15% / 2.38 |
| 中文问答（480 / 256） | 1 | 136.73 | 173.31 | 175.79 | 7.09 → 5.42 | 50.39% / 2.01 |
| 中文问答（480 / 256） | 16 | 844.12 | 966.36 | 904.78 | 17.30 → 14.89（K=1: 14.06） | 52.15% / 2.04 |
| 长输入摘要（4024 / 256） | 1 | 120.50 | 155.51 | 172.10 | 7.43 → 4.82 | 77.23% / 2.54 |
| 长输入摘要（4024 / 256） | 4 | 260.06 | 298.41 | 310.84 | 12.41 → 8.15 | 81.41% / 2.63 |

代码与技术文档等高接受率场景推荐 `K=2`，低接受率或高并发场景可改用 `K=1`。

<details>
<summary>完整性能复现命令</summary>

```bash
URL="${URL:-http://127.0.0.1:8000}"
OUT="${OUT:-results/oot}"
bench=(python tools/bench_serve.py --base-url "$URL" --model Qwen4-35B-A3B \
       --tokenizer "$MODEL" --save-detailed --result-dir "$OUT")

# 常规并发文本
"${bench[@]}" --warmups 1 --waves 4 --shape 1x1024x256 --shape 1x4096x128
"${bench[@]}" --warmups 1 --waves 2 --shape 1x8192x256
"${bench[@]}" --warmups 4 --waves 2 --shape 4x1024x256
"${bench[@]}" --warmups 8 --waves 2 --shape 8x1024x256
"${bench[@]}" --warmups 16 --waves 2 --shape 16x1024x128
"${bench[@]}" --warmups 32 --waves 2 --shape 32x1024x256
"${bench[@]}" --warmups 64 --waves 1 --shape 64x128x512 --shape 64x1024x256

# 多模态与采样约束
"${bench[@]}" --warmups 4 --waves 4 --media image
"${bench[@]}" --warmups 4 --waves 4 --media video

constraints='{"allowed_token_ids":[17,18,19,20,21],"logit_bias":{"19":1},"bad_words":["33"],
              "top_k":4,"top_p":0.95,"repetition_penalty":1.1,"seed":1921}'
for concurrency in 1 4; do
    VLLM_USE_RUST_BENCH=1 vllm bench serve --backend openai --base-url "$URL" \
        --endpoint /v1/completions --model Qwen4-35B-A3B --tokenizer "$MODEL" --trust-remote-code \
        --dataset-name random --random-input-len 128 --random-output-len 128 --random-range-ratio 0 \
        --prompt-token-ids --ignore-eos --seed 17 --temperature 0.7 --max-concurrency "$concurrency" \
        --num-prompts "$((4 * concurrency))" --num-warmups 2 \
        --extra-body "$constraints"
done

# 查看 MTP 接受率与平均步长计数器
curl -fsS "$URL/metrics" | grep -E '^vllm:spec_decode_num_(accepted_tokens|draft_tokens|drafts)_total'
```

</details>
