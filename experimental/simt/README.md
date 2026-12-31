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

## Descriptor catalog (PR2)

PR2 adds a normalized declaration catalog and Host-side tools. It does not add
public SIMT wrappers, a runtime Resolver, IR lowering, Native kernels, or Hybrid
execution.

### Files and data flow

- [metadata/sdk-lock.json](metadata/sdk-lock.json): reviewed historical SDK identity and declaration evidence lock.
- [metadata/simt-declarations.json](metadata/simt-declarations.json): reviewed corrections with source hashes.
- [metadata/simt-supplemental-declarations.json](metadata/simt-supplemental-declarations.json): reviewed supplemental declarations.
- [scripts/build_simt_descriptors.py](scripts/build_simt_descriptors.py): Descriptor Builder.
- [python/asc/language/simt/_descriptor_storage.py](python/asc/language/simt/_descriptor_storage.py): lossless packing and hydration of the catalog format.
- [python/asc/language/simt/generated/](python/asc/language/simt/generated/): checked-in catalogs.
- [python/test/unit/language/simt/](python/test/unit/language/simt/): Host-side catalog and input-contract tests.

The builder reads the checked-in historical Registry, merges reviewed supplemental
declarations, applies hash-checked corrections, and writes packed JSON catalogs.
It does not read the newly generated Registry from the Usage example above.
The current PR2 inputs yield 1,504 normalized declaration records, 21 catalog
files, and 1,495 Descriptor candidates. These are metadata counts, not counts of
implemented or NPU-validated APIs.

The historical lock records SDK 9.2.0 / build `20261009_000323778` with toolkit
9.3.0. Running these Host tools in a CANN 9.3.0 environment does not replace that
lock or prove that every historical signature matches the installed SDK.
The exact-build Header witness test reports SKIP when the installed SDK does not
match; keep that result distinct from PASS.

### Rebuild in an isolated output tree

Run from the repository root in the same Python environment as above.
The builder takes no command-line options and writes relative to its own script
location, so use the following isolated copy to avoid changing checked-in data:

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

A successful `diff` has no output. No SDK compilation or device execution is
required for this rebuild. Do not overwrite the historical Registry with a new
SDK scan to make the comparison pass.

Complete generation requires the supplemental file and every reviewed correction
target. Missing inputs, malformed JSON, or source-hash drift raise an error before
catalog files are written. An explicitly empty, schema-valid supplemental list
is accepted by the loader; it does not waive complete-generation correction checks.
Focused Python callers may explicitly use `_write_descriptors(entries, partial=True)`
to omit absent correction groups with a warning; hashes for groups that are present
remain mandatory. The supplemental loader's `optional=True` is an explicit
Python-only opt-in for a missing file. Neither opt-in is enabled by the CLI.

### Run PR2 Host tests

```bash
python3 -m pytest -q -rs \
  experimental/simt/tests/test_declaration_registry.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_builder.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_storage.py \
  experimental/simt/python/test/unit/language/simt/test_descriptor_input_contract.py \
  experimental/simt/python/test/unit/language/simt/test_sdk_metadata.py
```

The rebuild test compares all generated files byte for byte with the checked-in
catalogs. Input-contract tests cover required supplemental files, malformed and
empty input, correction-group omission, source drift, and explicit partial mode.
These tests do not require importing the PyAsc runtime.

## Registry input contracts

Generation validates the Header directory before writing output. Missing paths,
non-directory paths, directories with no eligible Headers, and scans yielding no
declarations are rejected by default; existing output files are preserved on
these input errors. Check that the SDK directory contains the intended Headers.

For an intentionally empty discovery audit, explicitly pass
`--allow-empty-headers` (or `allow_empty_headers=True` to the Python helper).
This does not permit missing or non-directory paths. An XLSX-only audit also
requires an existing Header directory and this explicit opt-in.
The default generation commands above do not opt in.

Directory names, filenames, relative Header paths, and final records are sorted
so that the same input content generates identical JSON bytes independently of
filesystem enumeration order.

For supported XLSX declarations, leading balanced template clauses and recognized
function modifiers are separated from the return type. The normalized
`signature` and original `raw_signature` preserve source text. Type template
parameters retain an optional string `default`, following the existing non-type
parameter convention; `raw` is preserved. This metadata does not implement
automatic C++ template instantiation or expand runtime API support.

These changes affect newly generated audit output. The checked-in historical
Registry is retained unchanged; current Header or XLSX output need not be
byte-identical to that historical snapshot.

Run the focused input-contract tests with the existing parser tests:

```bash
python3 -m pytest -q -rs \
  experimental/simt/tests/test_declaration_registry.py \
  experimental/simt/tests/test_registry_input_contract.py
```
