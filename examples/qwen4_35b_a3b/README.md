# 在 Ascend 950PR 上使用 PyAsc 运行 Qwen4-35B-A3B

本样例在单张 128 GiB Ascend 950PR 上运行 BF16 文本、图像和视频推理，模型权重可从 [Hugging Face](https://huggingface.co/Qwen/Qwen4-35B-A3B) 获取。独立前向可对照 Transformers 验证预填充（prefill）和逐 token 解码（decode）。Out-of-Tree（OOT）插件将同一套 PyAsc 算子接入 vLLM-Ascend 的调度器和分页 KV 缓存，通过 `vllm serve` 提供兼容 OpenAI API 的服务。

## 目录结构

```text
examples/qwen4_35b_a3b/
├── README.md
├── pyproject.toml          # 安装包与 vllm.general_plugins 入口
├── src/qwen4_35b_a3b/
│   ├── model/              # 独立权重加载、模型前向、生成循环和多模态输入
│   ├── kernels/            # 两种入口共用的 PyAsc 算子
│   │   ├── attention/      # QSA、索引、RoPE 和分页 KV 缓存
│   │   ├── deltanet/       # Gated DeltaNet 的分块预填充、递归状态更新和卷积
│   │   ├── layers/         # 嵌入、归一化和 Hyper-Connections
│   │   ├── linear/         # 线性投影、专家矩阵乘法和 split-K
│   │   ├── moe/            # 专家路由、激活与结果合并
│   │   ├── runtime/        # NPU 流与解码阶段的 NPU 图回放
│   │   ├── sampling/       # 贪心解码、随机采样和 logits 处理
│   │   └── vision/         # 视觉编码与多模态嵌入合并
│   └── vllm_plugin/        # vLLM 模型注册、聊天模板和缓存管理
├── tools/                  # 文本生成、独立服务、精度验证、基准测试和性能分析
└── tests/                  # 算子、模型组件和缓存状态测试
```

## 环境与安装

独立推理和 vLLM 服务分别使用以下环境，均为 Python 3.12、CANN 9.2.2。独立前向使用包含 `Qwen4MoeForConditionalGeneration` 的 Transformers 源码版。服务使用 vLLM-Ascend 发行包指定的 Transformers 5.19.0。

| 用途 | PyTorch / torch_npu | 其他主要依赖 |
|---|---|---|
| 独立 PyAsc 推理、Transformers 对照 | 2.12.0 / 2.12.0.post3 | Transformers 5.26.0.dev0（提交见下文）、torchvision 0.27.0、PyAV 19.0.2 |
| `vllm serve`、`vllm bench serve` | 2.10.0 / 2.10.0.post7 | vLLM 0.34.0、vLLM-Ascend 0.34.0rc1（A5）、Transformers 5.19.0 |

分别在要使用的环境中安装 PyAsc 和样例包。若尚未初始化 CANN 环境，请先 `source` 加载本机 CANN 安装目录下的 `set_env.sh`。准备好 LLVM/MLIR 19.1.7 后，从 PyAsc 仓库内任意目录执行以下命令，构建前提详见 [PyAsc 构建说明](../../docs/quick_start.md)。后续相对路径均以样例目录为基准。

```bash
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/qwen4_35b_a3b"
python -m pip install --no-deps .
python -m pip install 'av==19.0.2'
export OMP_NUM_THREADS=1
```

已有权重时，将 `MODEL` 设为本机模型目录的绝对路径，其中应包含配置、分词器和 33 个 safetensors 分片（约 106 GiB）。若尚未设置 `MODEL`，下面的命令用 Hugging Face CLI 下载指定版本，并将缓存中的实际路径赋给 `MODEL`，CLI 用法见 [Hugging Face CLI 下载说明](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download)。

```bash
export MODEL="${MODEL:-$(hf download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb --quiet)}"
```

## 独立推理与精度验证

在独立推理环境中安装模型依赖，其中图像使用 torchvision，视频通过 PyAV 解码和采样。运行多模态示例前，将 `IMAGE` 和 `VIDEO` 分别设为本机可读的图像和视频文件路径。

```bash
python -m pip install 'transformers @ git+https://github.com/huggingface/transformers.git@cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9' 'accelerate==1.16.0' tiktoken xgrammar pillow pytest
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torchvision==0.27.0+cpu'
python -m pytest -q tests
python tools/generate.py "$MODEL" --prompt '法国的首都是哪里？' --max-new-tokens 16
python tools/generate.py "$MODEL" --image "$IMAGE" --prompt '描述图片。' --verify
python tools/generate.py "$MODEL" --video "$VIDEO" --prompt '视频中发生了什么？' --verify
python tools/generate.py "$MODEL" --image "$IMAGE" --video "$VIDEO" --prompt '两者有何相同之处？'
```

`--verify` 对每一步贪心输出核对 token ID 和全词表 logits 的余弦相似度。一次请求在主机和 NPU 上的分工如下：

- **主机**：媒体解码、缩放和分词。
- **NPU**：视觉编码、多模态嵌入合并和语言模型前向。

> **注：** QSA 使用 PyAsc 计算注意力分数、带掩码的 softmax 和注意力输出，支持可广播的 BF16 和 FP32 加性掩码。服务启用设备端像素归一化时，插件也会调用相应的 PyAsc 内核。

需要对照服务输出时，先在空闲的 NPU 上生成参考文件，再释放设备并启动服务。

```bash
python tools/verify_oot.py record --model "$MODEL" --image "$IMAGE" --video "$VIDEO" \
    --check-operators --reference reference.json
```

`--check-operators` 在独立前向执行期间检查经过 PyTorch 分发的算子：只放行张量分配、视图和数据传输，遇到原生 NPU 数学运算或 NPU 张量间的类型转换时终止，并报告算子名。图像和视频一起传入时，工具分别记录纯文本、单图、单视频、图像与视频混合四种输入的提示词和输出 token ID。

精度验证以 Transformers eager 模式为基准。Transformers 的默认实现可能给出不同的贪心输出：在同一个 243 token 的图像与视频混合输入上，PyAsc 的前四个输出 token 与 eager 逐一相同，而默认实现从第三个 token 起选了不同的候选词。

## 使用 vLLM OOT 插件提供服务

激活 vLLM-Ascend 环境，将 `MODEL` 指向同一份权重。vLLM 自动加载 `vllm.general_plugins` 中的 `pyasc_qwen4` 插件，注册模型配置中声明的 `Qwen4MoeForConditionalGeneration` 架构。下例使用单卡 BF16 推理，启用 eager 模式（`--enforce-eager`）和分块预填充（`--enable-chunked-prefill`）。

```bash
export VLLM_USE_RUST_FRONTEND=0
vllm serve "$MODEL" --served-model-name Qwen4-35B-A3B \
    --dtype bfloat16 --tensor-parallel-size 1 --enforce-eager --trust-remote-code \
    --max-model-len 4352 --max-num-seqs 8 --max-num-batched-tokens 8192 \
    --enable-chunked-prefill --no-enable-prefix-caching --gpu-memory-utilization 0.885 \
    --limit-mm-per-prompt '{"image":{"count":1,"width":640,"height":384},"video":{"count":1,"width":640,"height":384,"num_frames":8}}'
```

上述宽、高和帧数只用于启动时的多模态模拟输入，实际图像和视频按模型配置处理。服务的特性与职责划分如下：

- **采样与约束**：支持贪心解码和随机采样，采样参数有 `temperature`、`top_k`、`top_p`、`min_p`，以及 `repetition_penalty`、`frequency_penalty`、`presence_penalty`。常规解码的 `allowed_token_ids`、`logit_bias`、`bad_words` 和 `min_tokens` 对停止 token 的限制在 NPU 上处理。配置思考过程的起止标记后，`thinking_token_budget` 可强制生成结束标记。
- **PyAsc 负责**：视觉编码、嵌入合并、语言模型预填充与解码，以及上述内置采样处理。
- **vLLM 负责**：请求调度、KV 缓存块分配、请求状态和 `logprobs`。自定义 logits 处理器和推测解码沿用引擎的采样路径；使用 CANN profiler 分析整个服务时，设备轨迹也会包含这些引擎操作。

采样参数的定义见 [vLLM 采样参数](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)。

在另一终端激活同一环境，进入样例目录。验证多模态请求时，该终端需要能读取参考文件及其引用的原始媒体。以下命令在并发数为 1 时逐个比较服务与独立前向生成的 token ID。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32}'
python tools/verify_oot.py check --model Qwen4-35B-A3B --reference reference.json --concurrency 1
```

> **注：** 批大小改变时，BF16 归约的舍入结果可能变化，从而影响分数接近的候选 token 的选择。

## 性能测试

两个服务使用同一张 128 GiB Ascend 950PR、同一份 BF16 权重和安装章节列出的对应环境，其余条件如下：

- **Transformers 服务**：调用 `model.generate`，使用默认的注意力和 MoE 专家实现，将生成长度相同的请求组成批次，最多等待 4 ms。
- **共同上限**：最大上下文长度 4352 token，最多同时处理 8 个请求；客户端并发数高于 8 时，请求在服务端排队。
- **每批 token 数**：vLLM 每次调度最多处理 8192 个 token，Transformers 每批最多接收 8192 个填充后的输入 token。

在该 950PR 环境中，Transformers 日志显示因果一维卷积和 Gated DeltaNet 的分块与递归更新使用了 PyTorch 参考实现，PyAsc 使用样例中的卷积和 DeltaNet 内核。表内延迟均取自预热后的请求。

> **注：** 首次遇到新形状时会产生一次性的编译或建图开销，编译结果会缓存复用。内核编译结果已缓存时，一次从单请求预热切换到并发 4 的测量中，首批请求的最长首 token 延迟为 0.82 秒，随后三批为 0.50–0.52 秒。

单请求精度验证覆盖四种输入，每种生成 8 个 token。与使用默认实现的 Transformers 服务相比，文本、单张图像和单个视频的 token ID 逐个一致，图像与视频混合输入在第 3 个输出 token 出现差异。

先按上节命令启动 vLLM 服务并运行基准测试，再释放设备，切换到独立推理环境，从样例目录启动 Transformers 服务。两次测试均从 vLLM 环境运行同一客户端。

```bash
python tools/serve_standalone.py "$MODEL" --backend transformers --port 8001 \
    --max-batch-size 8 --max-batch-tokens 8192 --max-model-len 4352
```

将下面的 `URL` 和 `OUT` 分别设为待测服务地址和新的结果目录。脚本调用 `vllm bench serve`，各参数含义见 [vLLM 基准测试参数](https://docs.vllm.ai/en/stable/cli/bench/serve/)。测试条件固定如下：

- **解码**：贪心解码（`temperature=0`），固定输出长度，随机种子 17。
- **请求内容**：文本请求直接传入 token ID。
- **预热**：每组预热请求数等于并发数，最多 8 个。
- **测量**：并发数为 1 时测 4 个请求，其余并发数的测量请求数等于并发数。

```bash
URL=http://127.0.0.1:8000  # Transformers 使用 8001
OUT=results/oot            # Transformers 使用 results/transformers
bench=(python tools/bench_serve.py --base-url "$URL" --model Qwen4-35B-A3B \
       --tokenizer "$MODEL" --save-detailed --result-dir "$OUT")
"${bench[@]}" --warmups 1 --waves 4 --shape 1x1024x256 --shape 1x4096x128
"${bench[@]}" --warmups 4 --waves 1 --shape 4x1024x256
"${bench[@]}" --warmups 8 --waves 1 --shape 8x1024x128 --shape 8x1024x256 \
    --shape 8x4096x128 --shape 16x1024x256 --shape 32x1024x256
"${bench[@]}" --warmups 4 --waves 4 --media image
"${bench[@]}" --warmups 4 --waves 4 --media video
```

### 文本

三项指标的定义如下：

- **输出 token 吞吐量**（`output_throughput`）：所有成功请求的输出 token 总数除以测量时长。
- **首 token 延迟**（Time to First Token，TTFT）：从客户端发出请求开始，计至收到首个 token，包含排队和预填充时间；表中给出中位数（P50）。
- **吞吐量比值**：相同负载下 PyAsc OOT 的输出 token 吞吐量除以 Transformers 的输出 token 吞吐量，反映两者框架、调度和算子对端到端性能的共同影响。

| 并发数 | 输入 token 数 | 输出 token 数 | PyAsc OOT 输出吞吐量（tok/s） | Transformers 输出吞吐量（tok/s） | 吞吐量比值 | PyAsc OOT TTFT P50（ms） | Transformers TTFT P50（ms） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 256 | 100.40 | 5.64 | 17.80× | 144.9 | 3,250.0 |
| 1 | 4096 | 128 | 68.60 | 3.80 | 18.05× | 535.6 | 12,886.6 |
| 4 | 1024 | 256 | 220.95 | 18.20 | 12.14× | 521.8 | 11,504.8 |
| 8 | 1024 | 128 | 251.58 | 15.86 | 15.86× | 1,029.2 | 19,780.1 |
| 8 | 1024 | 256 | 286.29 | 18.67 | 15.33× | 1,014.7 | 19,908.6 |
| 8 | 4096 | 128 | 125.75 | 5.45 | 23.07× | 4,014.6 | 96,773.1 |
| 16 | 1024 | 256 | 288.42 | 30.57 | 9.43× | 4,566.2 | 56,137.1 |
| 32 | 1024 | 256 | 291.30 | 30.67 | 9.50× | 11,660.8 | 123,055.7 |

### 图片和视频

使用 `random-mm` 数据集和 `/v1/chat/completions` 流式接口，测量范围覆盖媒体解码、预处理、视觉编码和文本生成，两个服务沿用各自的媒体缓存设置。

- **请求内容**：一段 48 token 的随机文本，加一张 384×384 图片或一段 224×224、8 帧的视频，统一生成 32 token。
- **实际输入长度**：计入聊天模板、视觉 token 和视频时间戳后，图片请求为 217 token，视频请求为 187 token，两个服务的记录一致。
- **请求数**：每组预热 4 个请求；并发数为 1 时测 4 个正式请求，为 4 时测 16 个。

| 媒体 | 并发数 | PyAsc OOT 输出吞吐量（tok/s） | Transformers 输出吞吐量（tok/s） | 吞吐量比值 | PyAsc OOT TTFT P50（ms） | Transformers TTFT P50（ms） |
|---:|---:|---:|---:|---:|---:|---:|
| 图片 | 1 | 84.65 | 6.24 | 13.57× | 90.6 | 995.7 |
| 图片 | 4 | 173.95 | 16.10 | 10.80× | 248.6 | 3,167.2 |
| 视频 | 1 | 85.45 | 5.19 | 16.46× | 86.9 | 1,055.3 |
| 视频 | 4 | 181.09 | 16.03 | 11.30× | 211.9 | 2,623.1 |

### 带采样约束的文本

以下请求使用 128 个输入 token 并生成 128 个输出 token，同时设置 token 白名单、logit 偏置、禁用词和重复惩罚。并发数为 1 和 4 时各预热 2 个请求，分别测量 4 和 16 个请求。此项只测 vLLM OOT 服务，因为 Transformers 对照服务仅支持贪心解码。

| 并发数 | PyAsc OOT 输出吞吐量（tok/s） | TTFT P50（ms） |
|---:|---:|---:|
| 1 | 101.95 | 51.3 |
| 4 | 244.88 | 140.1 |

```bash
for concurrency in 1 4; do
    VLLM_USE_RUST_BENCH=1 vllm bench serve --backend openai --base-url "${URL:-http://127.0.0.1:8000}" \
        --endpoint /v1/completions --model Qwen4-35B-A3B --tokenizer "$MODEL" --trust-remote-code \
        --dataset-name random --random-input-len 128 --random-output-len 128 --random-range-ratio 0 \
        --prompt-token-ids --ignore-eos --seed 17 --temperature 0.7 --max-concurrency "$concurrency" \
        --num-prompts "$((4 * concurrency))" --num-warmups 2 \
        --extra-body '{"allowed_token_ids":[17,18,19,20,21],"logit_bias":{"19":1},"bad_words":["33"],"top_k":4,"top_p":0.95,"repetition_penalty":1.1,"seed":1921}'
done
```

## 其他工具

- **独立服务**：`tools/serve_standalone.py` 也支持 `--backend pyasc`。两种后端均使用贪心解码，聊天接口接受单条用户消息，媒体通过 Base64 编码的 data URL 传入。
- **离线测速**：`tools/bench_offline.py` 测量离线推理吞吐量。
- **性能分析**：`python tools/profile_inference.py "$MODEL" --stage decode --result-dir results/decode` 采集 CANN 性能数据与各算子耗时，`--stage` 也支持 `vision`、`prefill` 和 `request`。
