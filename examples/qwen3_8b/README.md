# 在 Ascend 910B4 上用 PyAsc 运行 Qwen3-8B

本样例使用 Qwen/Qwen3-8B 的 BF16 权重，在单张 Ascend 910B4（32 GB）上运行推理。可以独立验证 prefill 和逐 token decode，也可以通过 vLLM-Ascend 插件提供兼容 OpenAI 的 HTTP 服务。

## 工程结构

```text
examples/qwen3_8b/
├── adapters/vllm_plugin/      # 将模型、调度器、注意力和采样器接入 vLLM
│   ├── qwen3_adapter.py       # 将 Qwen3 各层接入 PyAsc 算子
│   └── serve.py               # 启动插件服务
├── kernels/                   # PyAsc 算子，供独立前向和插件共用
│   ├── activation/            # 融合 SwiGLU
│   ├── attention/             # 分块因果注意力与分页 KV 读取
│   ├── embedding.py           # Token 嵌入查表
│   ├── gemm/                  # Prefill、decode 和词表投影
│   ├── norm_rope/             # 残差归一化、RoPE 与 KV 写入
│   └── sampling.py            # 贪心与随机采样
├── models/qwen3_8b/           # 权重加载与独立模型前向
│   ├── prefill_fwd.py         # Qwen3Forward.prefill 和 .decode 入口
│   └── weights.py             # 加载 BF16 权重并整理投影布局
├── pyproject.toml             # 声明 vllm.general_plugins 插件入口
└── tests/                     # 算子测试、前向对拍、HTTP 压测与 AIME 评测
    ├── bench_serve.py         # 对运行中的服务执行七组压测
    └── verify_forward.py      # 与 Transformers 对拍 logits
```

## 环境与安装

实测环境为 CANN 9.1、PyTorch 2.10、torch_npu 2.10.0.post4、vLLM 0.23.0+empty、vLLM-Ascend 0.23.0 和 Triton-Ascend 3.2.2。前向对拍使用 Transformers，算子测试使用 pytest，AIME 评测使用 EvalScope 1.15.1。

**从当前检出的仓库构建 PyAsc。** 样例使用同一份源码中的设备端 tiling 参数 `DeviceStruct`、批量提交 `torch_npu_launch_batch`、NPU 图捕获 `torch_npu_graph_capture`，以及 BF16 Matmul 输出和 Fixpipe 转换。请先按[源码构建说明](../../docs/quick_start.md)准备 LLVM、CANN 和构建依赖，使用运行样例的 Python 环境安装。

在 Linux 上激活上述环境，并加载本机安装的 CANN 和 ATB 环境脚本。如果镜像已经加载了这些环境，可直接进入样例。以下 Bash 命令可从本仓库的任意目录执行，后续命令均在样例目录运行。

```bash
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/qwen3_8b"
python -m pip install --no-deps -e .
python -c "from asc.runtime.device_struct import DeviceStruct; from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch"
```

将 `MODEL` 设为本机的权重目录，其中应包含 `config.json`、tokenizer 和 safetensors 分片。也可以让 Hugging Face CLI 下载并返回实际的缓存路径。服务端和压测客户端使用同一份权重与 tokenizer。

```bash
export MODEL="${MODEL:-$(hf download Qwen/Qwen3-8B)}"
```

## 验证独立前向

在空闲的 910B4 上执行。第二条命令依次加载 Transformers 参考模型和 PyAsc 前向，在相同的 token 历史上比较 logits。此前实测中，prefill 和后续 12 步 decode 的 top-1 均一致，最低 logits 余弦相似度为 0.999478。

```bash
OMP_NUM_THREADS=4 python -m pytest -q tests
OMP_NUM_THREADS=4 python tests/verify_forward.py "$MODEL" --steps 12
```

## 启动推理服务

```bash
python -m adapters.vllm_plugin.serve "$MODEL" --served-model-name Qwen3-8B \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 4608 \
    --max-num-seqs 32 --max-num-batched-tokens 4128 --gpu-memory-utilization 0.80 \
    --async-scheduling --scheduler-cls adapters.vllm_plugin.scheduler.QwenScheduler \
    --no-enable-prefix-caching --additional-config '{"ascend_compilation_config":{"fuse_qknorm_rope":false}}'
```

服务就绪后，在同机另一终端激活相同环境，进入样例目录，设置同一个 `MODEL`。下列命令检查贪心输出，同时覆盖并发请求、长短提示和图回放。

```bash
python tests/verify_service.py --base-url http://127.0.0.1:8000 \
    --model Qwen3-8B --long-tokenizer "$MODEL"
```

## 实现

在 prefill 阶段，模型处理整段提示词，逐层写入 36 层的 KV 缓存，由最后一个提示位置的 logits 选出首个输出 token。随后，常规 decode 每步输入刚生成的 token，读取历史 KV 并追加当前位置的 KV，再预测下一个 token。独立前向和服务插件共用 PyAsc 核心算子。服务模式下，vLLM-Ascend 调度请求、分配 KV 缓存页，插件按提示长度安排预填充分块。PyTorch 提供张量、辅助索引、随机数和权重加载。[独立前向](models/qwen3_8b) · [vLLM 插件](adapters/vllm_plugin)

| 部分 | PyAsc 计算与优化 |
|---|---|
| [投影](kernels/gemm) | 合并 QKV 和 gate/up 权重。Prefill 使用 Cube 矩阵乘，对齐的大块输入可直接传递 NZ 布局。小批量 decode 按输出通道分块，双缓冲加载权重并在 L0C 中用 FP32 累加。词表投影复用同一份分块权重。 |
| [注意力](kernels/attention) | 每个 KV 头服务 4 个 Q 头。Prefill 分块计算因果注意力和在线 softmax。Decode 根据页表读取 KV，长上下文按固定顺序合并分片结果。 |
| [归一化和 RoPE](kernels/norm_rope) | 一个内核融合残差加法与 RMSNorm，另一个融合 Q/K 归一化、RoPE 和分页 KV 写入。 |
| [嵌入](kernels/embedding.py)、[激活](kernels/activation/fused_swiglu.py)与采样 | PyAsc 执行词表查找、SwiGLU 和贪心 argmax。插件对常规 Top-K 为 1–32 的请求使用 PyAsc 筛选候选并进行 Top-P 抽样。其余采样配置及完整处理后 logprobs 交由 vLLM。 |

## 单卡 HTTP 性能

在同一张卡上分时启动原生 vLLM-Ascend 和 PyAsc 插件服务，用 `vllm bench serve` 对流式 `/v1/completions` 计时。两组使用相同 BF16 权重、固定长度随机输入、seed 17、temperature 0，忽略 EOS 并关闭前缀缓存。每组负载预热 2 次，正式请求数为并发上限的 4 倍，每个服务共完成 280 个请求。

每格依次为 **原生 vLLM-Ascend / PyAsc 插件**，加粗值为该项较优结果。输出吞吐只计生成的 token，总吞吐计入输入和输出。TTFT 为首 token 延迟，TPOT 为首 token 后的平均每 token 用时，E2EL 为请求端到端耗时，三项延迟均取 P50。

| 并发请求数 | 输入 / 输出 tokens | 输出吞吐 (tok/s) | 总吞吐 (tok/s) | TTFT (ms) | TPOT (ms) | E2EL (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 / 256 | 39.74 / **94.12** | 198.71 / **470.62** | 126.90 / **115.63** | 24.76 / **8.17** | 6.441 / **2.199** |
| 1 | 4096 / 128 | 34.63 / **73.13** | 1142.91 / **2413.42** | 445.17 / **405.53** | 25.59 / **9.45** | 3.696 / **1.609** |
| 4 | 1024 / 256 | 141.72 / **163.19** | 708.59 / **815.96** | 313.05 / **204.68** | 27.10 / **23.68** | 7.229 / **6.242** |
| 8 | 1024 / 256 | 253.42 / **292.55** | 1267.12 / **1462.76** | 488.99 / **209.57** | 29.82 / **26.45** | 8.098 / **6.952** |
| 16 | 1024 / 256 | 433.17 / **496.69** | 2165.87 / **2483.47** | 549.87 / **216.16** | 34.50 / **31.06** | 9.398 / **8.146** |
| 32 | 1024 / 256 | 673.99 / **742.08** | 3369.94 / **3710.41** | 674.09 / **229.30** | 44.71 / **40.84** | 12.036 / **10.691** |
| 8 | 4096 / 128 | 137.99 / **147.53** | 4553.57 / **4868.47** | 1031.18 / **550.61** | 49.52 / **49.51** | 7.340 / **6.863** |

输入 1024、输出 256 个 token 时，4、8、16、32 并发的输出吞吐较原生 vLLM-Ascend 提高了 **10.1%–15.4%**。输入 4096、输出 128 个 token 时，8 并发的首 token 延迟降低 **46.6%**，后续每 token 耗时基本持平（49.52 / 49.51 ms）。

### 两组单请求为何在解码阶段拉开差距

在 1024 输入 / 256 输出和 4096 输入 / 128 输出两组负载下，PyAsc 插件的输出吞吐分别为原生 vLLM-Ascend 的 **2.37 倍**和 **2.11 倍**。两组首 token 延迟均缩短约 9%，差距主要出现在首 token 之后。平均每个后续 token 的耗时（P50）分别从 **24.76 降到 8.17 ms**（降低 67%）和从 **25.59 降到 9.45 ms**（降低 63%）。

- **一次前向计算多个候选位置。** 单请求、贪心解码时，插件用本请求最近 1–4 个 token 查找历史上相同片段的后继 token。找到候选后，把当前 token 和候选送入同一张因果 NPU 图，在一次前向中计算多个位置的隐藏状态。连续命中时逐步扩大验证长度，在这两组配置下最多向前验证 31 个 token，并限制在同一 KV 页内。这让多个位置可以分摊读取 36 层权重的成本。[候选生成与验证](adapters/vllm_plugin/lookahead.py)
- **只复用采样器实际选中的序列。** 下一步仍由采样器选 token。请求、token、位置和物理 KV 槽位都匹配时，插件直接取已算好的隐藏状态，省去这一 token 的整模前向。第一个失配位置及其后的结果立即失效。验证图达到 7 行时，还会批量计算词表投影。取回时逐行核对隐藏状态，匹配后复用 logits。[词表投影与复用](adapters/vllm_plugin/oot_ops.py) · [失配及页边界测试](tests/test_lookahead.py)

在 prefill 阶段，对 1024 和 4096 等固定形状，插件在预热后回放整次前向的 NPU 图，减少逐算子提交开销。[Prefill 图实现](adapters/vllm_plugin/prefill_graph.py)

表中倍数是固定长度、贪心生成条件下的端到端实测，包含上述机制和底层算子的共同效果。自然对话中，输出重复程度会影响候选命中率。温度采样和多请求同时解码走常规路径。Transformers 在本样例中用于核对前向数值。

### 复现性能表

1. 按上文启动插件服务。在客户端终端执行下列命令。设置 `RESULT_ROOT` 可指定持久化目录，`mktemp` 为每轮压测创建独立目录。

   ```bash
   RESULT_ROOT="${RESULT_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/qwen3_8b}"
   mkdir -p "$RESULT_ROOT"
   RUN_DIR="$(mktemp -d "$RESULT_ROOT/bench.XXXXXXXX")"
   python tests/bench_serve.py --model Qwen3-8B --tokenizer "$MODEL" \
       --base-url http://127.0.0.1:8000 --result-dir "$RUN_DIR/pyasc"
   ```

2. 停止插件服务，在同一卡和端口启动原生 vLLM-Ascend。两组都关闭测试环境中不可用的 `qkv_rmsnorm_rope` 融合 pass。

   ```bash
   PYASC_OPS=0 vllm serve "$MODEL" --served-model-name Qwen3-8B \
       --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 4608 \
       --max-num-seqs 32 --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
       --additional-config '{"ascend_compilation_config":{"fuse_qknorm_rope":false}}'
   ```

3. 在步骤 1 的客户端终端复用 `RUN_DIR`，压测原生服务并比较两组结果。比较脚本还会检查请求数、token 数及七组负载的 35 项性能门槛。

   ```bash
   python tests/bench_serve.py --model Qwen3-8B --tokenizer "$MODEL" \
       --base-url http://127.0.0.1:8000 --result-dir "$RUN_DIR/vllm"
   python tests/check_benchmarks.py "$RUN_DIR/vllm" "$RUN_DIR/pyasc"
   ```

## AIME 精度评测

在单卡 910B4 上，AIME 2024 得分为 **24/30（80.00%）**，AIME 2025 为 **21/30（70.00%）**。评测开启 thinking，并发 4，seed 17，temperature 0.6，top_k 20，top_p 0.95。

复现时重新启动上文的**插件服务**，将四个参数改为 `--max-model-len 40960 --max-num-batched-tokens 1056 --max-num-seqs 8 --gpu-memory-utilization 0.88`。在已安装 EvalScope 的客户端环境运行：

```bash
RESULT_ROOT="${RESULT_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/qwen3_8b}"
mkdir -p "$RESULT_ROOT"
AIME_DIR="$(mktemp -d "$RESULT_ROOT/aime.XXXXXXXX")"
python tests/eval_aime.py --model Qwen3-8B --base-url http://127.0.0.1:8000/v1 \
    --max-tokens 38912 --result-dir "$AIME_DIR"
```

EvalScope 将报告写入 `AIME_DIR` 下的时间戳子目录。将 `RUN_TIMESTAMP` 设为此次报告的目录名，再运行 `python tests/summarize_aime.py "$AIME_DIR/$RUN_TIMESTAMP" --output "$AIME_DIR/summary.json"`。中断后可用同一个 `AIME_DIR` 重跑评测命令，并加上 `--resume-from "$AIME_DIR/$RUN_TIMESTAMP"` 复用已保存的预测。
