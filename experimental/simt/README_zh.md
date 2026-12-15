# Experimental SIMT 声明注册表

[English](README.md) | **中文**

本模块为 Ascend C SIMT API 提供声明发现和元数据审计工具。

## 目录结构

- [scripts/gen_simt_registry.py](scripts/gen_simt_registry.py)：提取 SIMT 声明。
- [metadata/simt_api_registry.json](metadata/simt_api_registry.json)：历史 API 声明快照。
- [tests/test_declaration_registry.py](tests/test_declaration_registry.py)：解析器和来源追溯测试。

## 职责范围

注册表用于 API 发现、声明分析和元数据审计。

历史注册表不是运行时 Resolver 的输入，也不定义可执行的 MLIR 编译语义。

语义解析、IR 验证和 Lowering 属于编译器的独立职责。

## 使用方法

### 前置条件与工作目录

使用 Python 3，并安装包含 SIMT Header 的 Ascend C SDK。
仅从 Header 生成注册表时只需 Python 标准库，无需安装 PyAsc 或运行 Kernel。
测试还需要 `pytest`，可选的电子表格输入需要 `openpyxl`。

以下命令均应在 PyAsc 仓库根目录执行，并使用同一个 Python 环境。
请将两个安装路径替换为实际路径：

```bash
cd /path/to/pyasc
export ASCEND_HOME_PATH=/path/to/Ascend/cann-9.3.0
SIMT_API_DIR="$ASCEND_HOME_PATH/asc/include/simt_api"
test -d "$SIMT_API_DIR"
```

对于 CANN 9.3.0，应选择包含 `asc_simt.h`、`device_functions.h` 等 Header
以及 `cpp/` 子目录的目录。某些安装布局也通过
`$ASCEND_HOME_PATH/x86_64-linux/asc/include/simt_api` 暴露同一目录；
若布局不同，请将 `SIMT_API_DIR` 设置为实际目录。目录检查失败时不要继续。
这些 Shell 变量用于向下方命令提供输入位置；生成器本身不会通过环境变量发现 SDK。

### 生成并检查注册表

将新生成的结果与历史快照分开保存：

```bash
OUT_DIR="$(mktemp -d)"
python3 experimental/simt/scripts/gen_simt_registry.py \
  --simt-api-dir "$SIMT_API_DIR" \
  --output "$OUT_DIR/simt_api_registry.generated.json"
python3 -m json.tool "$OUT_DIR/simt_api_registry.generated.json" > /dev/null
printf 'Generated registry: %s\n' "$OUT_DIR/simt_api_registry.generated.json"
```

生成器会输出声明数量、去重后的名称数量和输出路径。
JSON 包含 `source`、`xlsx`、`provenance` 和 `entries`。
这些数量统计的是包含重载的声明记录，不代表可执行或已支持的 API 数量。

命令行参数如下：

| 参数 | 含义 |
| --- | --- |
| `--simt-api-dir` | 必填，SIMT Header 目录；递归扫描该目录。 |
| `--output` | 可选，输出 JSON 路径。省略时，脚本在仓库中相对于自身位置写入 `experimental/simt/metadata/simt_api_registry.generated.json`。 |
| `--xlsx` | 可选，与 Header 声明合并的电子表格输入。 |

默认生成文件名与已纳入版本管理的历史文件 `metadata/simt_api_registry.json` 不同。
不要将历史快照指定为 `--output`。生成器不会记录精确 SDK 版本或 Header 哈希；
审计生成结果时，应另行保留这些证据。当前 SDK 的输出不一定与历史快照一致。

### 可选的电子表格输入

仅在持有声明电子表格时使用以下命令。其活动工作表应包含一行表头。A 列不使用，B、C、D 列依次为
Header、API 声明和可选的架构说明。
请将电子表格路径替换为实际输入路径，并在选定的 Python 环境中安装额外依赖：

```bash
python3 -m pip install openpyxl
python3 experimental/simt/scripts/gen_simt_registry.py \
  --simt-api-dir "$SIMT_API_DIR" \
  --xlsx /path/to/declarations.xlsx \
  --output "$OUT_DIR/simt_api_registry.with-xlsx.json"
```

### 运行测试

测试检查解析器行为和历史快照的来源信息，不证明运行时或 NPU 支持情况。

```bash
python3 -m pip install pytest
python3 -m pytest -q experimental/simt/tests/test_declaration_registry.py
```
