# 在 Ascend 950PR 上用 PyAsc 运行 Qwen4-35B-A3B

本样例演示如何使用 PyAsc 在一张 Ascend 950PR 上运行 Qwen4-35B-A3B 的 BF16 文本推理。可以直接调用独立前向，也可以通过 Out-of-Tree（OOT）插件接入 vLLM。两种入口使用同一套官方权重。

## 工程结构

```text
examples/pyasc-qwen4/
├── checkpoint.py       # 分片加载 BF16 权重
├── standalone.py       # 独立 prefill、decode 与请求状态管理
├── generate.py         # 文本生成与 Transformers 数值对拍
├── deltanet.py         # 独立前向的 Gated DeltaNet
├── experts.py          # MoE 专家前向
├── pyasc_qwen4/        # 共享 PyAsc 算子、分页 QSA 与 vLLM 模型适配
├── pyproject.toml      # 注册 vllm.general_plugins 入口
└── verify_engine.py    # 验证混合请求、请求结束与前缀缓存复用
```

## 环境与安装

使用一张 128 GiB Ascend 950PR，安装 CANN 9.2.2、Python 3.12、PyTorch 2.12.0、torch_npu 2.12.0.post3 和本分支的 PyAsc。官方 BF16 权重约 106 GiB，共 33 个分片。[PyAsc 构建说明](../../docs/quick_start.md)

```bash
source /usr/local/Ascend/cann/set_env.sh
python -m pip install 'transformers @ git+https://github.com/huggingface/transformers.git@cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9' accelerate tiktoken xgrammar pillow pytest
export MODEL=/workspace/Qwen4-35B-A3B
```

将 MODEL 指向已有权重目录。首次下载可执行以下命令。

```bash
hf download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb --local-dir "$MODEL"
```

## 运行单卡生成

从仓库根目录执行以下命令。

```bash
cd examples/pyasc-qwen4
python generate.py "$MODEL" --prompt '法国的首都是哪里？请只回答城市名。' --max-new-tokens 16
```

这条提示的预期回答是“巴黎”。如需逐步比较 PyAsc 与 Transformers 的输出，在同一目录执行：

```bash
python generate.py "$MODEL" --verify --max-new-tokens 4
python -m pytest -q
```

### 单请求的前向与缓存

独立入口接受形状为 `[1, prompt_length]` 的 NPU int64 张量。`prefill` 一次处理整个提示词，返回最后位置的 logits 和请求状态；取词表维的 argmax 后，将一个新 token 连同状态传给 `decode`。请求结束时调用 `release` 释放缓存。

40 个解码层中，30 层 DeltaNet 保存卷积历史和递归状态，10 层 QSA 保存历史 K/V、压缩键及未满一组的尾部。MoE 为每个 token 从 256 个专家中选 8 个；当前 8 名内部或第 8、9 名之间出现同分时，该行使用原生 Top-K 保持专家顺序。

## 运行 vLLM 插件

使用 vLLM 0.34.0 和 vllm-ascend 0.34.0rc1 的 A5 构建。在引擎环境加载 CANN，并设置自定义算子路径。

```bash
ASCEND_WHEEL=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm_ascend").origin).parent)')
VENDOR="$ASCEND_WHEEL/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="$VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$VENDOR/op_impl/ai_core/tbe/op_tiling:$VENDOR/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

从仓库根目录安装插件，运行混合请求并保存输出。

```bash
cd examples/pyasc-qwen4
python -m pip install --no-deps .
PYASC_QWEN4_BACKEND=pyasc python verify_engine.py "$MODEL" --save-tokens pyasc.json
```

要与 Transformers 比较，请在独立前向的 Python 环境进入样例目录，使用同一份权重和上一步生成的文件。

```bash
python verify_engine.py "$MODEL" --check-transformers pyasc.json
```
