# Experimental SIMT Declaration Registry

**English** | [中文](README_zh.md)

This module provides declaration discovery and metadata auditing tools for the Ascend C SIMT API.

## Structure

- [scripts/gen_simt_registry.py](scripts/gen_simt_registry.py): SIMT declaration extraction.
- [metadata/simt_api_registry.json](metadata/simt_api_registry.json): Historical API declaration snapshot.
- [tests/test_declaration_registry.py](tests/test_declaration_registry.py): Parser and provenance tests.

## Scope

The registry is used for API discovery, declaration analysis, and metadata auditing.

The historical registry is not runtime Resolver input and does not define executable MLIR compilation semantics.

Semantic resolution, IR verification, and lowering are separate compiler responsibilities.

## Usage

### Prerequisites and working directory

Use Python 3 and an installed Ascend C SDK containing the SIMT headers.
Header-only generation uses the Python standard library; it does not require
installing PyAsc or running a kernel. The tests additionally require `pytest`.
The optional spreadsheet input requires `openpyxl`.

Run all commands below from the PyAsc repository root, using the same Python
environment. Replace the two installation paths with your actual paths:

```bash
cd /path/to/pyasc
export ASCEND_HOME_PATH=/path/to/Ascend/cann-9.3.0
SIMT_API_DIR="$ASCEND_HOME_PATH/asc/include/simt_api"
test -d "$SIMT_API_DIR"
```

For CANN 9.3.0, select the directory containing headers such as `asc_simt.h`
and `device_functions.h`, together with the `cpp/` subdirectory.
Some installations expose the same directory under
`$ASCEND_HOME_PATH/x86_64-linux/asc/include/simt_api`; set `SIMT_API_DIR` to
the actual directory if your layout differs. Do not continue if the directory
check fails. These shell variables locate the input for the command below;
the generator itself does not discover the SDK from environment variables.

### Generate and inspect the registry

Keep the new result separate from the historical snapshot:

```bash
OUT_DIR="$(mktemp -d)"
python3 experimental/simt/scripts/gen_simt_registry.py \
  --simt-api-dir "$SIMT_API_DIR" \
  --output "$OUT_DIR/simt_api_registry.generated.json"
python3 -m json.tool "$OUT_DIR/simt_api_registry.generated.json" > /dev/null
printf 'Generated registry: %s\n' "$OUT_DIR/simt_api_registry.generated.json"
```

The generator prints the declaration count, unique-name count, and output path.
The JSON contains `source`, `xlsx`, `provenance`, and `entries`.
Counts describe declaration records, including overloads, rather than executable
or supported APIs.

The command-line arguments are:

| Argument | Meaning |
| --- | --- |
| `--simt-api-dir` | Required SIMT header directory; scanned recursively. |
| `--output` | Optional output JSON path. Without this argument, the script writes `experimental/simt/metadata/simt_api_registry.generated.json` relative to its own location in the repository. |
| `--xlsx` | Optional spreadsheet input merged with the header declarations. |

The default generated filename is different from the checked-in historical
`metadata/simt_api_registry.json`. Do not use that historical snapshot as
`--output`. The generator does not record an exact SDK version or header hashes;
retain that evidence separately when auditing a generated registry. Current SDK
output need not reproduce the historical snapshot.

### Optional spreadsheet input

Only use this command if you have a declaration spreadsheet. Its active sheet
must have a heading row. Column A is ignored; columns B, C, and D hold the
header, API declaration, and optional architecture note, respectively. Replace the spreadsheet path with your actual input.
Install the extra dependency in your selected Python environment:

```bash
python3 -m pip install openpyxl
python3 experimental/simt/scripts/gen_simt_registry.py \
  --simt-api-dir "$SIMT_API_DIR" \
  --xlsx /path/to/declarations.xlsx \
  --output "$OUT_DIR/simt_api_registry.with-xlsx.json"
```

### Run the tests

The tests check parser behavior and the historical snapshot's provenance;
they do not establish runtime or NPU support.

```bash
python3 -m pip install pytest
python3 -m pytest -q experimental/simt/tests/test_declaration_registry.py
```
