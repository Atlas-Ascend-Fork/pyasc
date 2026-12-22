# 在 Ascend 910B3 上用 PyAsc 运行 Qwen3-14B

本样例使用 PyAsc 基础计算 API，在单张 Ascend 910B3 上运行 Qwen3-14B 的非量化 BF16 权重。支持独立生成文本和 token ID、使用外部 KV 页池，以及通过 vLLM-Ascend 提供兼容 OpenAI 的流式 HTTP 服务。

## 模型实现与工程结构

```text
examples/11_qwen3_14b/
├── qwen3_14b/
│   ├── __main__.py           # 文本和 token ID 命令行
│   ├── config.py             # 模型维度、上下文与 KV 页规格
│   ├── model/
│   │   ├── forward.py        # Model 及 40 层 BF16 前向
│   │   ├── weights.py        # 校验分片并打包权重
│   │   ├── generation.py     # Session、Batch 和生成流程
│   │   ├── pages.py          # 页表、物理槽和页租还
│   │   └── paged_runner.py   # 外部 KV 与手动 prefill、decode
│   ├── kernels/              # 投影、注意力、归一化、嵌入与采样算子
│   └── vllm_plugin/          # 服务启动、模型适配、调度与流式输出
├── pyproject.toml            # 声明 vllm.general_plugins 入口
└── tests/                    # 正确性验证和性能评测
```

独立推理由 [Session 或 Batch](qwen3_14b/model/generation.py) 管理请求，在线服务由 [vLLM 适配层](qwen3_14b/vllm_plugin/model_adapter.py) 接收引擎分配的物理页。两者共用 [Model.forward](qwen3_14b/model/forward.py)。预填处理提示词并写入 KV，解码逐步读取历史 KV、追加当前位置并预测下一个 token。

| 模块 | 实现要点 |
|---|---|
| [权重](qwen3_14b/model/weights.py)与[投影](qwen3_14b/kernels/gemm) | 逐层合并 QKV 和 Gate/Up 权重，按输入规模选择分块和归约顺序。 |
| [Cube 矩阵乘](qwen3_14b/kernels/gemm/cube.py) | `packed_tile` 每块计算 128 行、256 个输出通道。L1 双缓冲预取 BF16 分块，MMAD 累加到 FP32，Fixpipe 写回 BF16。 |
| [Gate/Up 融合](qwen3_14b/kernels/gemm/fused_gate_up.py) | Cube 计算投影时，Vector 子核并行处理已就绪面板的 SwiGLU 激活。 |
| [归一化](qwen3_14b/kernels/rmsnorm.py)与 [RoPE](qwen3_14b/kernels/rope_kv.py) | 使用基础向量指令生成正余弦表，将 Q/K 归一化、旋转位置编码与 KV 写入合并。 |
| [预填](qwen3_14b/kernels/attention/prefill.py)与[分页注意力](qwen3_14b/kernels/attention/paged_attention.py) | 40 个查询头共享 8 个 KV 头。预填和批量候选验证共用 `query_key`，将 Q 保留在 L0A，交替预取每段 256 列的 K。 |
| [Top-K](qwen3_14b/kernels/topk.py) | 对分组排序结果进行归并，按交错存储顺序分别读取候选值和 token 索引。 |
| [图重放](qwen3_14b/model/decode_graph.py)与[候选验证](qwen3_14b/model/lookahead.py) | 重放前更新 token、位置和页表。满足条件的请求可利用历史后缀提出候选，使用同一前向验证命中的位置。 |

## 环境与安装

实测环境为 Linux aarch64、Ascend 910B3（64 GiB）、CANN 9.0.0 和 Python 3.11。基础依赖为 PyTorch 2.9.0、torch_npu 2.9.0 和 safetensors 0.8.0。文本输入和前向对拍使用 Transformers 4.57.6。HTTP 服务另需 vLLM 0.18.0 和 vLLM-Ascend 0.18.0。

在独立 Python 环境中安装所需依赖，加载 CANN 环境，按[源码构建说明](../../docs/quick_start.md)准备 PyAsc 构建依赖。以下命令从仓库内执行，后续命令均在样例目录运行。

```bash
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/11_qwen3_14b"
python -m pip install --no-deps --no-build-isolation .
python -c "from asc.runtime.device_struct import DeviceStruct; from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch"
export MODEL=/path/to/Qwen3-14B
```

将 `MODEL` 指向本地 Hugging Face 权重目录，包含 `config.json`、BF16 safetensors 分片和对应索引。使用文本输入时还需要同目录的 tokenizer 文件。

## 独立推理

```bash
python -m qwen3_14b "$MODEL" --prompt "杭州的西湖位于" --max-new-tokens 2
python -m qwen3_14b "$MODEL" --prompt-ids 1,2,3 --max-new-tokens 2
```

命令行使用 greedy 生成。文本按原文编码，输出包含 `ids` 和 `text` 的 JSON 对象。ID 可用逗号或空格分隔，输出 JSON 数组。独立的 [TopKSampler](qwen3_14b/kernels/sampling.py) 接受连续的 NPU FP32 logits，支持 `k=1` 或 `k=32`、温度和随机种子。

### 手动分页与外部 KV 页池

以下示例把两个 token 预填到物理页 1，再在该页追加一个 token。手动请求结束后，将两页交给生成器使用。提前结束时调用 `close()` 归还租用的页。

```python
import os
import torch
from qwen3_14b.model.forward import Model
from qwen3_14b.kernels.sampling import greedy
from qwen3_14b.model.paged_runner import PagedQwen3Runner, generate_greedy
from qwen3_14b.model.pages import KVPagePool

model = Model(os.environ["MODEL"], context=4224)
k = torch.empty((40, 2, 128, 8, 128), dtype=torch.bfloat16, device=model.device)
v = torch.empty_like(k)
runner = PagedQwen3Runner(model, k, v)
try:
    pack = model.integer
    table = pack([[1]])
    logits = runner.prefill(pack([101, 102]), pack([2]), pack([2]), pack([0]),
                            table, pack([128, 129]))
    token = torch.zeros((1, 8), dtype=torch.int32, device=model.device)
    token[:, 0].copy_(greedy(logits))
    logits, sampled_ids, next_hidden = runner.decode(token, pack([3]), table, pack([130]))

    pool = KVPagePool(2)
    stream = generate_greedy(runner, pool, [[101, 102], [201]], max_new_tokens=4)
    try:
        for ready in stream:
            print(ready)
    finally:
        stream.close()
finally:
    runner.close()
```

每个缓存为连续 BF16 张量，形状为 `[40, 页数, 128, 8, 128]`。物理槽号为 `页号 × 128 + 页内偏移`。共享前缀只读，写页独占。在同一 NPU 流上创建、执行并关闭 [PagedQwen3Runner](qwen3_14b/model/paged_runner.py)。`decode` 从 `[B, 8]` 第 0 列读取 token，序列长度包含本步输入。传入 `host_inputs=True` 时四个输入使用连续 CPU int32 张量。

## 启动流式推理服务

服务使用单卡 eager 模式、128-token 页和独占 KV，关闭引擎前缀缓存。最大上下文为 4224 个位置。启动模块设置模型架构、worker、调度器和流式中间件。

```bash
export VLLM_PLUGINS=ascend,ascend_model_loader,qwen3_14b_pyasc
python -m qwen3_14b.vllm_plugin.serve "$MODEL" \
    --served-model-name qwen3-14b --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 1 --max-model-len 4224 --max-num-seqs 32 \
    --max-num-batched-tokens 4096 --block-size 128 --num-gpu-blocks-override 336
```

在另一个终端发送流式请求。服务由 PyAsc 执行 greedy 选词，随机采样沿用 vLLM-Ascend 的 Temperature、Top-K 和 Top-P。固定长度测试使用 `ignore_eos=true`。

```bash
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-14b","prompt":[1,2,3],"max_tokens":4,"temperature":0,"stream":true,"return_token_ids":true}'
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-14b","prompt":"杭州的西湖位于","max_tokens":8,"temperature":0.7,"top_k":32,"top_p":0.9,"stream":true}'
```

## 正确性验证

在空闲卡上执行前两条命令。前向脚本默认使用提示 ID `1 2 3` 验证 4 步，在独立进程中加载 Transformers，逐步核对全词表 Top-1、余弦相似度和相对 L2，并检查 Top-1 和 Top-32 采样。可用 `--prompt-ids` 和 `--steps` 调整输入与步数。启动上节服务后，在另一个终端执行最后一条命令，验证逐 token SSE、并发采样和提前断开后的生成。

```bash
python -m unittest discover -s tests -v
python tests/verify_forward.py "$MODEL"
python tests/verify_service.py --base-url http://127.0.0.1:8000
```

基础 API 版本另用四组输入与输出长度（1→2、16→12、127→4、1024→256）完成了 274 步全词表对照。相对 Transformers 参考，逐步 Top-1 均一致，最低余弦相似度为 0.999414，最大相对 L2 为 0.034238。下述十四组性能负载含预热共 700 条生成流，完整 token 序列均与参考一致。

## 单卡性能与复现

在同一张卡上分时执行独立推理和流式 HTTP 评测。独立评测使用空闲卡，HTTP 评测需先启动上节服务。每次指定新的结果目录。追加 `--case 8 1024 256` 可单独测量一组。

```bash
python tests/benchmark.py offline --checkpoint "$MODEL" --result-dir ./results/offline
python tests/benchmark.py http --base-url http://127.0.0.1:8000 --result-dir ./results/http
```

每组使用固定随机输入（seed 20261130），greedy 生成指定数量的 token，两轮预热、三轮正式。输出吞吐为正式输出 token 总数除以三轮最晚请求完成时间之和。TTFT 从整批释放计至首个可读 token，TPOT 为首末 token 时间差除以输出数减一，HTTP E2EL 包含流结束。

流式 HTTP 和独立推理各完成 210 个正式请求，全部成功。420 个正式请求共生成 100,608 个 token，均与 Transformers 参考一致。延迟分位数按每组全部正式请求计算。最大间隔取该组所有正式请求中，同一请求相邻两个输出 token 的最大到达时间差，不含首 token 等待时间。

### 流式 HTTP

| 并发 | 输入 / 输出 tokens | 输出吞吐 (tok/s) | TTFT P50 (ms) | TPOT P50 (ms) | E2EL P50 (s) | 最大间隔 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 / 256 | 38.88 | 154.70 | 25.25 | 6.594 | 30.54 |
| 4 | 1024 / 256 | 163.45 | 551.28 | 22.40 | 6.264 | 412.94 |
| 8 | 1024 / 256 | 285.64 | 675.41 | 25.37 | 7.147 | 526.10 |
| 16 | 1024 / 256 | 469.73 | 1226.68 | 29.21 | 8.676 | 529.48 |
| 32 | 1024 / 256 | 695.48 | 2289.09 | 36.78 | 11.669 | 537.14 |
| 1 | 4096 / 128 | 73.15 | 579.90 | 9.27 | 1.757 | 36.29 |
| 8 | 4096 / 128 | 122.87 | 2662.52 | 43.90 | 8.240 | 604.29 |

### 独立推理

| 批大小 | 输入 / 输出 tokens | 输出吞吐 (tok/s) | TTFT P50 (ms) | TPOT P50 (ms) | E2EL P50 (s) | 最大间隔 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 / 256 | 41.88 | 149.18 | 23.39 | 6.114 | 25.12 |
| 4 | 1024 / 256 | 153.08 | 506.71 | 24.23 | 6.687 | 26.40 |
| 8 | 1024 / 256 | 270.20 | 772.34 | 26.65 | 7.567 | 532.46 |
| 16 | 1024 / 256 | 445.83 | 1304.06 | 30.76 | 9.150 | 535.01 |
| 32 | 1024 / 256 | 668.25 | 2377.41 | 38.40 | 12.168 | 537.44 |
| 1 | 4096 / 128 | 163.47 | 569.76 | 1.68 | 0.783 | 86.19 |
| 8 | 4096 / 128 | 123.88 | 2654.23 | 28.83 | 5.425 | 599.32 |

HTTP 1024→256 并发 32 时，TTFT、TPOT 和 E2EL 的 P95 分别为 4300.02 ms、42.61 ms 和 11.779 s。正式计时窗口内，HTTP 和独立推理的整卡显存采样峰值分别为 42,050 MiB 和 39,959 MiB。
