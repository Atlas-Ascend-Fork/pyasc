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

## Descriptor 目录（PR2）

PR2 增加规范化声明目录和 Host 侧工具，不提供公开 SIMT Wrapper、运行时 Resolver、
IR Lowering、Native Kernel 或 Hybrid 执行能力。

### 文件与数据流

- [metadata/sdk-lock.json](metadata/sdk-lock.json)：审核过的历史 SDK 身份及声明证据锁。
- [metadata/simt-declarations.json](metadata/simt-declarations.json)：含源数据哈希的已审核校正。
- [metadata/simt-supplemental-declarations.json](metadata/simt-supplemental-declarations.json)：已审核补充声明。
- [scripts/build_simt_descriptors.py](scripts/build_simt_descriptors.py)：Descriptor Builder。
- [python/asc/language/simt/_descriptor_storage.py](python/asc/language/simt/_descriptor_storage.py)：目录格式的无损打包和还原。
- [python/asc/language/simt/generated/](python/asc/language/simt/generated/)：已纳入版本管理的目录。
- [python/test/unit/language/simt/](python/test/unit/language/simt/)：Host 侧目录及输入契约测试。

Builder 读取已纳入版本管理的历史 Registry，合并已审核补充声明，应用经过哈希校验的校正，
并输出打包后的 JSON 目录。它不会读取上方使用示例中新生成的 Registry。
当前 PR2 输入得到 1,504 条规范化声明记录、21 个目录文件和 1,495 个 Descriptor 候选。
这些是元数据数量，不代表已实现或经过 NPU 验证的 API 数量。

历史锁记录的 SDK 为 9.2.0 / build `20261009_000323778`，toolkit 为 9.3.0。
在 CANN 9.3.0 环境运行这些 Host 工具，不会替换该锁，也不证明每条历史签名都与已安装 SDK 一致。
安装版本不匹配时，精确版本 Header 见证测试会报告 SKIP；不能将其视为 PASS。

### 在隔离输出树中重新构建

在仓库根目录使用与上文相同的 Python 环境执行。
Builder 不接受命令行选项，输出路径相对于脚本自身位置确定。
因此使用以下隔离副本，避免修改已纳入版本管理的数据：

```bash
CATALOG_WORKDIR="$(mktemp -d)"
mkdir -p "$CATALOG_WORKDIR/experimental/simt/scripts" \
  "$CATALOG_WORKDIR/experimental/simt/metadata" \
  "$CATALOG_WORKDIR/experimental/simt/python/asc/language/simt"
cp experimental/simt/scripts/build_simt_descriptors.py "$CATALOG_WORKDIR/experimental/simt/scripts/"
cp experimental/simt/python/asc/language/simt/_descriptor_storage.py \
  "$CATALOG_WORKDIR/experimental/simt/python/asc/language/simt/"
cp experimental/simt/metadata/simt_api_registry.json \
  "$CATALOG_WORKDIR/experimental/simt/metadata/"
cp experimental/simt/metadata/sdk-lock.json experimental/simt/metadata/simt-declarations.json \
  experimental/simt/metadata/simt-supplemental-declarations.json "$CATALOG_WORKDIR/experimental/simt/metadata/"
python3 "$CATALOG_WORKDIR/experimental/simt/scripts/build_simt_descriptors.py"
diff -r experimental/simt/python/asc/language/simt/generated \
  "$CATALOG_WORKDIR/experimental/simt/python/asc/language/simt/generated"
```

`diff` 成功时没有输出。该重建不需要 SDK 编译或设备执行。
不要用新的 SDK 扫描结果覆盖历史 Registry 来使比较通过。

完整生成要求补充文件及每个已审核校正目标均存在。
缺少输入、JSON 损坏或源数据哈希漂移，会在目录文件写入前抛出错误。
Loader 接受显式为空且符合 schema 的补充列表，但这不免除完整生成的校正目标检查。
聚焦 Python 调用方可显式使用 `_write_descriptors(entries, partial=True)`，
在告警后省略不存在的校正组；已存在组的哈希仍必须匹配。
补充文件 Loader 的 `optional=True` 是仅供 Python 调用方显式允许缺文件的选项。
CLI 不会启用这两种选项。

### 运行 PR2 Host 测试

```bash
python3 -m pytest -q -rs \
  experimental/simt/tests/test_declaration_registry.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_builder.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_storage.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_input_contract.py \
  experimental/simt/python/test/unit/language/simt/test_sdk_metadata.py
```

重建测试会逐字节比较全部生成文件与已纳入版本管理的目录。
输入契约测试覆盖必需补充文件、损坏及空输入、校正组缺失、源数据漂移和显式 partial 模式。
这些测试不需要导入 PyAsc runtime。

## Registry 输入契约

生成器在写入输出前验证 Header 目录。默认拒绝不存在的路径、非目录路径、
没有符合条件 Header 的目录，以及未发现任何声明的扫描；这些输入错误不会覆盖已有输出文件。
请确认 SDK 目录中包含预期的 Header。

对于有意为空的声明发现审计，必须显式传入 `--allow-empty-headers`
（Python helper 对应 `allow_empty_headers=True`）。
该选项不能豁免不存在或非目录路径。仅含 XLSX 的审计同样需要已存在的 Header 目录，
并显式启用该选项。上方默认生成命令不会启用空输入模式。

目录名、文件名、Header 相对路径和最终记录均排序，
保证同一输入内容不会因为文件系统枚举顺序不同而产生不同 JSON 字节。

对于支持的 XLSX 声明，前导的平衡模板子句及已识别的函数修饰符会与返回类型分离。
规范化的 `signature` 和原始 `raw_signature` 保留来源文本。
类型模板参数沿用非类型模板参数的约定，以可选字符串字段 `default` 保存默认值，
并保留 `raw`。这些元数据不会实现 C++ 模板自动实例化，也不会扩大运行时 API 支持范围。

这些改动只影响新生成的审计输出。已纳入版本管理的历史 Registry 保持不变；
当前 Header 或 XLSX 生成结果不必与该历史快照逐字节相同。

同时运行输入契约测试和已有解析器测试：

```bash
python3 -m pytest -q -rs \
  experimental/simt/tests/test_declaration_registry.py \
  experimental/simt/tests/test_registry_input_contract.py
```
