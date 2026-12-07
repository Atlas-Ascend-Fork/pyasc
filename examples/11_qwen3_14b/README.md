# 11 - Qwen3-14B 单卡推理

## 概述

本样例使用 PyAsc 在昇腾 NPU 上运行 Qwen3-14B。模型先读取提示词并将各层的 Key 和 Value 写入分页缓存（prefill），再逐步读写缓存，每步选择概率最高的 token 作为下一步输入（greedy decode）。命令行入口用于单请求生成，Python 接口支持批量推理。

## 运行环境要求

| 类别 | 配置 |
| --- | --- |
| 上板环境 | Linux aarch64，Ascend 910B；本样例已在 Ascend 910B3、CANN 9.0.0 上运行 |
| 推理依赖 | 从本仓库构建的 PyAsc、PyTorch、torch_npu、safetensors |
| 模型权重 | 本地 Hugging Face 格式的 Qwen3-14B 目录，包含 `config.json` 和 safetensors 权重 |
| 文本输入 | 使用 `--prompt` 时需安装 transformers，并在模型目录中提供 tokenizer 文件 |

PyAsc 构建和 CANN 环境配置见[快速入门](../../docs/quick_start.md#envready)。

## 目录结构

```text
11_qwen3_14b/
├── qwen3_14b.py             # 单请求生成和 Torch smoke 入口
└── qwen3_pyasc/
    ├── model/               # 模型配置、权重加载、推理和请求调度
    ├── kernels/             # PyAsc 算子和跨算子融合实现
    │   ├── gemm/            # BF16、NZ 布局及 A8W8 矩阵乘
    │   ├── attention/       # GQA、分页注意力及批量 decode
    │   ├── norm_rope/       # 归一化、RoPE 及相关融合算子
    │   └── mlp/             # SwiGLU 和融合 MLP
    ├── runtime/             # 缓冲区、执行计划、录制重放和 C++ 批量提交
    └── adapters/            # 算子调用、Torch 参考实现和 vLLM 模型插件
```

模型配置和权重加载分别在 [config.py](qwen3_pyasc/model/config.py) 和 [weights.py](qwen3_pyasc/model/weights.py)。批量推理从 [paged_model.py](qwen3_pyasc/model/paged_model.py) 进入，[scheduling.py](qwen3_pyasc/model/scheduling.py) 管理请求分窗和 KV 页。首次录制执行计划时，[qwen_batch.py](qwen3_pyasc/runtime/qwen_batch.py) 编译同目录的 C++ 扩展。

在样例目录下，可通过 `from qwen3_pyasc.model.paged_model import PagedQwen3Runner` 导入批量推理入口。

## 样例规格

| 参数 | Qwen3-14B 配置 |
| --- | --- |
| 模型结构 | 40 层，隐藏维度 5120，MLP 中间维度 17408 |
| 分组查询注意力（GQA） | 40 个查询头，8 个 KV 头，每个头 128 维 |
| 权重和 KV 缓存 | BF16，每个 KV 页容纳 128 个 token |
| 上下文长度 | 命令行默认 4096 个 token；HF 数值模式可设为 4224，用于 4096 个输入加 128 个输出 |

## 样例实现

Prefill 和 decode 共用 [PagedQwen3Runner._forward_window](qwen3_pyasc/model/paged_model.py)：它从当前窗口的 token ID 查得 embedding，依次执行各层，并将指定位置的 logits 写回对应请求。默认 BF16 的单层前向见 [canonical_layer](qwen3_pyasc/model/hf_bf16.py)，包含输入归一化、自注意力、残差加法与归一化、门控 MLP 和输出残差。相应的逐元素算子见 [hf_bf16_ops.py](qwen3_pyasc/kernels/hf_bf16_ops.py)。

1. **加载权重。** NPU 命令行默认采用 HF 数值模式，将 BF16 投影权重打包为 NZ 布局，并合并 gate 和 up 投影。可通过 `--numerics native` 选择 native 数值模式，或通过 `--weight-layout io` 选择 IO 权重布局。
2. **预填充。** 每个请求按提示长度分配 KV 页。模型对提示执行 40 层计算，将每一层的 K/V 写入对应物理页，并根据最后一个位置的 logits 选出首个输出 token。
3. **逐步解码。** 每个请求每步输入一个 token，将新的 K/V 追加到本请求的缓存。HF 模式可为 1、4、8、16、32 个请求录制并重放 decode 计划；32 个请求在同一窗口执行。

批量生成可调用 `qwen3_pyasc.model.generation.generate_greedy(runner, pool, prompts, max_new_tokens)`。传入 `KVPagePool` 和每个请求的 token ID 列表，迭代器按到达顺序返回一批 `(请求下标, token ID)`。每个请求固定生成指定数量的 token。提前停止读取时调用迭代器的 `close()` 归还租用的 KV 页。

需要自行调度时使用 `PagedQwen3Runner.prefill()` 和 `decode()`。当请求元数据位于 CPU 时，`decode(..., host_inputs=True)` 接收四个连续的 int32 张量，依次为 token ID（`[B, 8]`，第 0 列存放本步输入）、序列长度（`[B]`，含本步 token）、物理页表（每个请求一行）和写入槽位（`[B]`）。返回值依次为 logits、greedy token ID 和本步输入的 embedding。使用结束后调用 `runner.close()` 释放执行计划。

## 编译执行

批量生成接口在有足够显存的长提示上可利用同一请求已生成 token 的重复后缀。每个提议先经过 40 层模型的因果前向与 greedy 比较。首次失配时发布已验证的前缀和真实选中的 token，并恢复后续槽位的 K/V。

从 PyAsc 仓库根目录进入样例目录。使用两层随机权重，可先在 CPU 上运行 Torch 参考模型，检查 prefill 和单步 decode。

```bash
cd examples/11_qwen3_14b
python3 qwen3_14b.py --smoke --backend Torch
```

在 NPU 0 上加载真实权重。将 `QWEN3_MODEL_DIR` 设为本地模型目录；以下命令输入三个 token ID，生成两个新 token，并打印 `generated token IDs`。

```bash
QWEN3_MODEL_DIR=/path/to/Qwen3-14B
python3 qwen3_14b.py --backend NPU --device 0 \
    --checkpoint "$QWEN3_MODEL_DIR" --prompt-ids 1,2,3 --max-new-tokens 2
```

也可以用 `--prompt` 输入原始文本。样例使用模型目录中的 tokenizer 编码，并将新生成的 token 解码为文本输出。

```bash
python3 qwen3_14b.py --backend NPU --device 0 \
    --checkpoint "$QWEN3_MODEL_DIR" --prompt "杭州的西湖位于" --max-new-tokens 16
```

## vLLM-Ascend 服务

在安装了 PyAsc、vLLM 0.18.0 和 vLLM-Ascend 0.18.0 的环境中，从本样例目录安装插件。vLLM 负责请求调度、KV 页分配、采样和流式响应。选择 `PyAscQwen3ForCausalLM` 后，模型使用样例的 BF16 embedding、40 层 decoder 和词表投影，直接读写 vLLM 为每层分配的 KV 页。

```bash
python -m pip install --no-deps --no-build-isolation .
python -m qwen3_pyasc.adapters.vllm.serve "$QWEN3_MODEL_DIR" \
    --served-model-name qwen3-14b --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --tensor-parallel-size 1 \
    --block-size 128 --max-model-len 4224 --max-num-seqs 32 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching
```

服务启动后，通过 OpenAI 兼容接口提交提示词或 token ID。以下请求返回流式生成结果。

```bash
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-14b","prompt":[1,2,3],"max_tokens":4,"temperature":0,"stream":true,"return_token_ids":true}'
```
