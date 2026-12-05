# 在 Ascend 950PR 上用 PyAsc 运行 Qwen4-35B-A3B 多模态推理

本样例支持**纯文本、图片加文本、视频加文本**三种输入，使用官方 BF16 权重在单张 128 GiB Ascend 950PR 上生成文本。每条请求可附一张图片或一段视频。多模态入口是 `generate.py`，同一张卡执行视觉编码、视觉特征投影、语言模型 prefill 和带缓存的逐 token decode。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 工程结构

```text
examples/pyasc-qwen4/
├── generate.py               # 命令行推理、逐层对拍和算子跟踪
├── checkpoint.py             # 读取官方权重分片，分块加载 n-gram 表
├── experts.py                # 在已加载模型上安装 PyAsc 前向
├── pyasc_qwen4/
│   ├── vision.py             # Patch 投影、27 层 ViT、空间合并与投影
│   ├── vision_kernels.py     # 视觉归一化、插值、旋转、激活与注意力
│   ├── multimodal.py         # 校验占位符、写入视觉特征、构建三轴位置
│   ├── text_position.py      # 生成并读取文本与视觉 token 共用的 RoPE 表
│   ├── deltanet.py           # 分块 prefill 与递归 decode
│   ├── qsa_attention.py      # 稀疏注意力的 QK、softmax 和 PV
│   └── moe.py                # 共享专家与路由专家前向
├── standalone.py             # 单请求纯文本 prefill/decode 接口
└── verify_engine.py          # vLLM-Ascend 文本插件的调度和缓存验证
```

## 环境与安装

单卡环境使用 Ubuntu 22.04、Python 3.12、CANN 9.2.2、PyTorch 2.12.0 和 torch_npu 2.12.0.post3。官方检查点有 33 个 safetensors 分片，共约 106 GiB。加载器通过 `pread` 分块读取 n-gram 表，每次向 NPU 搬运最多 16 MiB。[权重加载实现](checkpoint.py)

在已安装配套 PyTorch、torch_npu 和 LLVM/MLIR 19.1.7 的 Linux 环境中，从当前源码构建 PyAsc。下面使用 Ubuntu 上的 LLVM 路径，其他安装位置请相应调整。后续命令均在样例目录执行。[PyAsc 源码构建说明](../../docs/quick_start.md)

```bash
source /usr/local/Ascend/cann/set_env.sh
export LLVM_INSTALL_PREFIX=/usr/lib/llvm-19
repo_root="$(git rev-parse --show-toplevel)"
python -m pip install "$repo_root"
cd "$repo_root/examples/pyasc-qwen4"
python -m pip install 'transformers @ git+https://github.com/huggingface/transformers.git@cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9' accelerate tiktoken xgrammar pillow pytest
```

视觉处理器使用 torchvision，视频解码还使用 TorchCodec 和 FFmpeg 共享库。以下版本配套上述 PyTorch CPU wheel 与 torch_npu 组合。已有权重时，将 `MODEL` 指向含配置、处理器、tokenizer 和完整权重分片的本地目录即可。

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torchvision==0.27.0+cpu' 'torchcodec==0.17.0+cpu'
apt-get install ffmpeg
export MODEL=/workspace/Qwen4-35B-A3B
hf download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb --local-dir "$MODEL"
```

## 运行多模态推理

以下命令在临时目录生成两张蓝色图片和两段四秒视频。正序视频的前两秒为红色、后两秒为蓝色。反序视频使用相同的帧倒序编码。请在同一终端运行后续示例，以便复用 `MEDIA_DIR`。

```bash
MEDIA_DIR=$(mktemp -d)
python - "$MEDIA_DIR" <<'PY'
import sys
from pathlib import Path
from PIL import Image

media = Path(sys.argv[1])
Image.new("RGB", (256, 256), "blue").save(media / "frame.png")
Image.new("RGB", (64, 800), "blue").save(media / "tall.png")
PY
ffmpeg -nostdin -loglevel error -f lavfi -i color=red:size=256x256:rate=4:duration=2 \
    -f lavfi -i color=blue:size=256x256:rate=4:duration=2 \
    -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0' -c:v mpeg4 "$MEDIA_DIR/clip.mp4"
ffmpeg -nostdin -loglevel error -i "$MEDIA_DIR/clip.mp4" -vf reverse -c:v ffv1 "$MEDIA_DIR/reverse.mkv"
```

```bash
# 纯文本
python generate.py "$MODEL" --prompt 'What is the capital of France? Answer with the city only.'

# 图片问答，样例图片为蓝色
python generate.py "$MODEL" --image "$MEDIA_DIR/frame.png" \
    --prompt 'What color fills this image? Answer in one word.' --max-new-tokens 16

# 视频问答，样例视频由红色切换为蓝色
python generate.py "$MODEL" --video "$MEDIA_DIR/clip.mp4" \
    --prompt 'What color appears first, and what color appears last? Answer with the two colors in order.' --max-new-tokens 128
```

以上输入的贪心输出分别为 `Paris`、`Blue` 和 `Red, Blue`。将视频替换为 `$MEDIA_DIR/reverse.mkv`，使用相同问题，模型给出的首尾顺序为蓝、红。

## 实现

### 从像素到语言模型输入

1. **媒体预处理。** CPU 读取图片或解码、抽取视频帧。检查点的处理器应用聊天模板，根据媒体网格和视频时间戳展开占位符，输出 token ID、像素块和时间、高度、宽度网格 `grid_thw`。[输入准备](generate.py)
2. **Patch 投影与视觉编码。** 每个三通道时空 patch 覆盖 2 帧、16×16 像素。PyAsc 用 Cube 矩阵乘和偏置复用 Conv3d 权重，得到 1152 维向量，再按四个邻点插值并加上学习到的位置嵌入。27 层 ViT 各含 16 个 72 维注意力头，Q/K 施加二维 RoPE。每个时间片独立做双向注意力，超过 256 个查询时按查询行分块，每块仍可读取该时间片的全部 K/V。MLP 中间宽度为 4304，使用 tanh 近似 GELU。[视觉前向](pyasc_qwen4/vision.py) · [视觉算子](pyasc_qwen4/vision_kernels.py)
3. **空间合并与投影。** 对每个 patch 的 1152 个通道做 LayerNorm，按空间顺序将相邻 2×2 个 patch 合成 4608 维。两层带偏置投影依次执行 4608→4608、4608→2048，中间使用 erf 形式的 GELU。一个空间合并组对应一行 2048 维语言模型输入。[视觉合并器](pyasc_qwen4/vision.py)
4. **视觉 token 接入。** PyAsc 按处理器给出的顺序定位图片或视频占位符，校验数量后把视觉行写入文本嵌入。模型保留原始 token ID 供 n-gram 嵌入使用。PyAsc 为多模态序列构造时间、高度、宽度三轴位置，并按 11/11/10 的频率分配交错读取文本 RoPE 相位。首次 prefill 消费整段嵌入，随后每步 decode 传入新 token 并复用请求缓存。[视觉特征接入](pyasc_qwen4/multimodal.py) · [三轴相位查表](pyasc_qwen4/text_position.py)

### 文本解码器

| 部分 | 计算与数据布局 |
|---|---|
| 词嵌入 | 主词表按 token ID 读取 2048 维向量。PLE 根据前两个 token、EOS 和请求边界生成 16 个 n-gram 索引，每个索引从对应分片读取 128 维向量。 |
| 30 层 Gated DeltaNet | 四抽头深度卷积保留短时历史。Prefill 按 64 个 token 分块计算衰减前缀和、下三角求解和状态更新。Decode 用当前 token 和上一时刻的递归状态直接更新。 |
| 10 层 QSA | 索引器压缩 K，合并四个查询头的 FP32 分数，选取最多 512 个完整组并映射回 KV 位置。主注意力用 Cube 计算 QK 和 PV，用 Vector 计算行 softmax。 |
| MoE | 每个 token 从 256 个路由专家中选 8 个，并计算共享专家。PyAsc 按专家重排输入，运行 gate/up、SwiGLU、down 投影，再按专家顺序累加 BF16 输出。 |
| 宽投影 | 950PR 上，BF16 宽矩阵按输入行数选择 K 轴分片。例如 128 行时，4096→2048 按 1366 切 K，8192→256 和 8192→4 按 293 切 K。Cube 计算各片 FP32 部分和，Vector 按 K 顺序相加后舍入为 BF16。 |

**均方归约与门控。** 256 和 2048 通道的 FP32 平方和对加法顺序敏感。样例向 CANN 的主机端 tiler 提交形状和 dtype，用返回的分片大小与每核分组安排 PyAsc Vector 加法、归约和逆平方根。四路残差先把每个乘积舍入为 BF16，再在 FP32 中分别相加第 1、3 路和第 2、4 路，合并后乘以 ¼。PyAsc 也执行 SiLU、sigmoid、共享专家门控及 Top-8 路由权重归一化。[归约实现](pyasc_qwen4/mean_rows.py) · [门控实现](pyasc_qwen4/gates.py)

**位置与动态缓存。** PyAsc 从媒体网格生成每个 patch 的二维坐标、四个插值邻点及其权重，并计算各时间片的注意力边界。文本 RoPE 在加载时建立 1,048,576 个位置的表。视觉表预生成 49,152 个坐标，超过容量时，PyAsc 保留已有相位并按新的容量生成余下的 FP32 正余弦。缓存 decode 用 PyAsc 递增多模态位置、追加 KV，并写回卷积历史和 DeltaNet 递归状态。[视觉网格](pyasc_qwen4/vision_grid.py) · [视觉 RoPE](pyasc_qwen4/vision_position.py) · [缓存更新](pyasc_qwen4/cache_ops.py)

多模态入口使用 Transformers 调度贪心生成，PyTorch 提供张量分配、类型转换、填充、拼接和布局转换。上述实现对应 950PR 上的单请求 BF16 eager 和动态缓存。

## 单卡验证

在同一张 950PR 上，`--verify-forward-layers` 使用同一份权重依次执行 Transformers eager 和 PyAsc 样例前向，比较 40 层每个 token 的输出、每步贪心 token 以及完整词表 logits。七组验收输入覆盖纯文本、图片、长图、正反序视频和 128/129-token 投影边界，逐步 top-1 均一致，最低 logits 余弦为 0.999971。反序视频另验证到 EOS，共 86 步。算子与模型回归共 130 项通过。另对 52 组 FP32 归约形状检查逐元素结果，并两次扩展视觉 RoPE 表（49,152 → 65,536 → 131,072），新增区间的 FP32 正余弦均与参考值逐位一致。

```bash
python -m pytest -q
python generate.py "$MODEL" --image "$MEDIA_DIR/tall.png" \
    --prompt 'What color fills this image? Answer in one word.' --max-new-tokens 4 --verify-forward-layers
python generate.py "$MODEL" --video "$MEDIA_DIR/reverse.mkv" \
    --prompt 'What color appears first, and what color appears last? Answer with the two colors in order.' \
    --max-new-tokens 128 --verify-forward-layers
```

在 950PR 上运行以下命令，生成本次视频请求的算子记录。使用同一段视频即可观察视觉编码、文本 prefill 和带缓存的 decode。

```bash
python generate.py "$MODEL" --video "$MEDIA_DIR/clip.mp4" \
    --prompt 'What color appears first, and what color appears last? Answer with the two colors in order.' \
    --max-new-tokens 4 --trace-ops video-trace.json
```

用 `audit_inventory.py` 读取刚生成的 JSON，查看算子调用位置、输入输出形状、dtype 和次数。`pyasc` 记录成功提交的内核，`dispatch` 记录 PyTorch 调度，包括视图和数据搬运。

```bash
# 视觉编码与初始位置准备
python audit_inventory.py video-trace.json --phase prefill_setup --backend pyasc
# 首次文本前向
python audit_inventory.py video-trace.json --phase prefill --backend pyasc
# 带缓存的逐 token 解码，分别查看 PyAsc 内核和 PyTorch 调度
python audit_inventory.py video-trace.json --phase decode --backend pyasc
python audit_inventory.py video-trace.json --phase decode --backend dispatch
```

## 其他文本推理入口

`standalone.py` 提供纯文本的单请求接口。`prefill` 接受形状为 `[1, L]` 的无填充 int64 NPU token ID，返回最后位置的 logits 和请求状态。`decode` 接受形状为 `[1, 1]` 的下一个 token。多个请求可交错调用，完成后调用 `release` 释放状态。[独立前向](standalone.py)

样例另提供面向 vLLM 0.34.0 和 vLLM-Ascend 0.34.0rc1 A5 构建的单卡 BF16 eager 文本插件。vLLM 分配分页 KV、卷积和递归状态，插件按请求位置读取和写回。前缀检查点同时保留卷积历史与递归状态。准备好配套引擎环境后，在样例目录执行以下命令验证混合 prefill/decode 和前缀缓存复用。[插件注册](pyproject.toml) · [引擎验证入口](verify_engine.py)

```bash
ASCEND_WHEEL=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm_ascend").origin).parent)')
VENDOR="$ASCEND_WHEEL/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="$VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$VENDOR/op_impl/ai_core/tbe/op_tiling:$VENDOR/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install --no-deps .
PYASC_QWEN4_BACKEND=pyasc python verify_engine.py "$MODEL" --save-tokens pyasc.json
```
