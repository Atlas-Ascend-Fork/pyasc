# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build normalized SIMT descriptor catalogs from the historical registry and reviewed SDK metadata."""

import hashlib
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path
from runpy import run_path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SIMT_DIR = PROJECT_ROOT / "experimental" / "simt" / "python" / "asc" / "language" / "simt"

GENERATED_DIR = SIMT_DIR / "generated"

REGISTRY_PATH = PROJECT_ROOT / "experimental/simt/metadata/simt_api_registry.json"

METADATA_CORRECTIONS_PATH = PROJECT_ROOT / "experimental/simt/metadata/simt-declarations.json"

SUPPLEMENTAL_DECLARATIONS_PATH = PROJECT_ROOT / "experimental/simt/metadata/simt-supplemental-declarations.json"

_pack_descriptors = run_path(str(SIMT_DIR / "_descriptor_storage.py"))["pack_descriptors"]

_CPP_TO_PY = {
    "bool": "bool",
    "char": "int8",
    "signed char": "int8",
    "int8_t": "int8",
    "unsigned char": "uint8",
    "uint8_t": "uint8",
    "short": "int16",
    "short int": "int16",
    "int16_t": "int16",
    "unsigned short": "uint16",
    "unsigned short int": "uint16",
    "uint16_t": "uint16",
    "int": "int32",
    "int32_t": "int32",
    "unsigned int": "uint32",
    "uint32_t": "uint32",
    "long int": "int64",
    "long": "int64",
    "long long int": "int64",
    "long long": "int64",
    "int64_t": "int64",
    "unsigned long int": "uint64",
    "unsigned long": "uint64",
    "unsigned long long int": "uint64",
    "unsigned long long": "uint64",
    "uint64_t": "uint64",
    "float": "float32",
    "double": "float64",
    "half": "float16",
    "half2": "float16x2",
    "bfloat16_t": "bfloat16",
    "bfloat16x2_t": "bfloat16x2",
    "hifloat8_t": "hifloat8",
    "hifloat8x2_t": "hifloat8x2",
    "float2": "float2",
    "float4": "float4",
    "double2": "double2",
    "int2": "int2",
    "int4": "int4",
    "uint2": "uint2",
    "uint4": "uint4",
    "long2": "long2",
    "long4": "long4",
    "ulong2": "ulong2",
    "ulong4": "ulong4",
    "longlong2": "longlong2",
    "longlong4": "longlong4",
    "ulonglong2": "ulonglong2",
    "ulonglong4": "ulonglong4",
    "char2": "char2",
    "char4": "char4",
    "uchar2": "uchar2",
    "uchar4": "uchar4",
    "short2": "short2",
    "short4": "short4",
    "ushort2": "ushort2",
    "ushort4": "ushort4",
    "thread_block": "thread_block",
    "thread_group": "thread_group",
    "coalesced_group": "coalesced_group",
}

_ROUND_SUFFIXES = ("_rd", "_rn", "_rna", "_ru", "_rz", "_ro", "_rh")

_MATH_SHORT = {
    "cos",
    "sin",
    "tan",
    "exp",
    "exp2",
    "exp10",
    "log",
    "log2",
    "log10",
    "sqrt",
    "rsqrt",
    "tanh",
    "floor",
    "ceil",
    "rint",
    "trunc",
    "rcp",
    "fabs",
    "fma",
    "fmax",
    "fmin",
}


def _public_module(header: str) -> str:
    if header.endswith(".h"):
        header = header[:-2]
    return header


def _owner_from_arch(arch: str) -> str:
    match = re.match(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s+类型",
        arch.strip(),
    )
    return match.group(1) if match else ""


def _member_kind_from_arch(arch: str) -> str:
    arch = arch.strip()

    if "命名空间函数" in arch:
        return "namespace"
    if "静态成员函数" in arch:
        return "static_member"
    if "成员函数" in arch:
        return "member"

    return ""


def _public_member_metadata(entry):
    """Map reviewed C++ implementation owners to one public frontend owner.

    Keep this deliberately narrow.  Historical registry records remain
    immutable, while reviewed current-SDK declarations provide the public
    cooperative_groups surface.  Return None for internal or evidence-only
    declarations that must not generate a public descriptor.
    """
    owner = entry.get("owner") or _owner_from_arch(entry.get("arch", ""))
    member_kind = entry.get("member_kind") or _member_kind_from_arch(entry.get("arch", ""))

    if entry.get("header") != "cooperative_groups.h":
        return owner, member_kind

    name = entry.get("name")

    if name in {"meta_group_rank", "meta_group_size"}:
        if owner == "_static_parent_thread_block_tile_base":
            return "thread_block_tile", "member"

        if owner == "thread_block_tile_impl":
            return None

    if name == "sync" and owner in {
            "thread_block_tile_base",
            "single_warp_thread_block_tile_base",
    }:
        return "thread_block_tile", "member"

    if name in {"num_threads", "size", "thread_rank"}:
        # The reviewed CANN 9.3 single-warp declarations are provenance for
        # the current ABI change.  Do not emit a second public descriptor:
        # the historical thread_block_tile descriptor keeps its stable catalog
        # position and is corrected to the current uint32 ABI below.
        if owner == "single_warp_thread_block_tile_base":
            return None

    return owner, member_kind


def _normalize_cpp_type(param: str) -> str:
    param = re.sub(
        r"^\s*template\s*<[^>]*>\s*",
        "",
        param,
    )
    value = re.sub(r"__\w+__\s+", "", param)
    value = re.sub(r"\s*=\s*.*$", "", value)
    value = re.sub(
        r"\b(?:const|volatile|static|inline|constexpr)\b",
        "",
        value,
    )
    value = value.replace("*", "").replace("&", "").strip()
    value = re.sub(r"\s+", " ", value)
    if value in _CPP_TO_PY:
        return value

    tokens = value.split()
    keywords = {
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "unsigned",
        "signed",
        "void",
        "half",
        "half2",
        "float2",
        "float4",
        "double2",
        "int2",
        "int4",
        "uint2",
        "uint4",
        "long2",
        "long4",
        "ulong2",
        "ulong4",
        "longlong2",
        "longlong4",
        "ulonglong2",
        "ulonglong4",
        "char2",
        "char4",
        "uchar2",
        "uchar4",
        "short2",
        "short4",
        "ushort2",
        "ushort4",
        "bfloat16_t",
        "bfloat16x2_t",
        "hifloat8_t",
        "hifloat8x2_t",
    }
    if tokens and tokens[-1] not in keywords:
        tokens = tokens[:-1]
    return " ".join(tokens)


def _param_py_type(param: str) -> str:
    return _CPP_TO_PY.get(_normalize_cpp_type(param), "unknown")


def _dtype_vector_width(dtype: str) -> int:
    if dtype in {"float16x2", "bfloat16x2", "hifloat8x2"}:
        return 2

    vector_widths = {
        "float2": 2,
        "float4": 4,
        "double2": 2,
        "int2": 2,
        "int4": 4,
        "uint2": 2,
        "uint4": 4,
        "long2": 2,
        "long4": 4,
        "ulong2": 2,
        "ulong4": 4,
        "longlong2": 2,
        "longlong4": 4,
        "ulonglong2": 2,
        "ulonglong4": 4,
        "char2": 2,
        "char4": 4,
        "uchar2": 2,
        "uchar4": 4,
        "short2": 2,
        "short4": 4,
        "ushort2": 2,
        "ushort4": 4,
    }

    return vector_widths.get(dtype, 1)


def _strip_rounding(name: str) -> Tuple[str, str, bool]:
    saturate = name.endswith("_sat")
    if saturate:
        name = name[:-len("_sat")]
    rounding = ""
    for suffix in _ROUND_SUFFIXES:
        if name.endswith(suffix):
            rounding = suffix[1:]
            name = name[:-len(suffix)]
            break
    return name, rounding, saturate


def _semantic_name(
    name: str,
    header: str,
    param_count: int,
) -> Tuple[str, int, str, bool]:
    name, rounding, saturate = _strip_rounding(name)

    if (param_count == 1 and name.startswith("__") and re.match(r"^__[A-Za-z0-9]+2[A-Za-z0-9]+$", name)
            and not any(token in name for token in ("high", "low", "halves", "floats", "make_"))):
        return "cast", 1, rounding, saturate

    width = 1
    if name.startswith("h2"):
        width = 2
        name = name[2:]
        if name in _MATH_SHORT:
            return name, width, rounding, saturate
    elif name.endswith("x2"):
        width = 2
        name = name[:-2]

    if name.startswith("__h"):
        name = name[2:]
    elif name.startswith("h") and len(name) > 1 and name[1:] in _MATH_SHORT:
        name = name[1:]

    if name.endswith("f") and name[:-1] in _MATH_SHORT:
        name = name[:-1]

    if name.startswith("asc_"):
        name = name[4:]

    if header.startswith("cpp/") and name[:1].isupper():
        name = name[0].lower() + name[1:]

    if name.startswith("__"):
        name = name[2:]

    return name, width, rounding, saturate


def _entry_meta(entry: Dict[str, str]) -> Dict[str, object]:
    name = entry["name"]
    header = entry["header"]
    py_name, width, rounding, saturate = _semantic_name(
        name,
        header,
        len(entry["params"]),
    )
    arg_dtypes = [_param_py_type(param) for param in entry["params"]]
    dst_dtype = _CPP_TO_PY.get(_normalize_cpp_type(entry["return_type"]), "")

    if py_name == "cast" and len(arg_dtypes) == 1:
        src_width = _dtype_vector_width(arg_dtypes[0])
        dst_width = _dtype_vector_width(dst_dtype)
        if src_width == dst_width and src_width > 1:
            width = src_width

    return {
        "module": _public_module(header),
        "python_name": py_name,
        "vector_width": width,
        "rounding": rounding,
        "saturate": saturate,
        "arg_dtypes": arg_dtypes,
        "dst_dtype": dst_dtype,
    }


def _strip_default_argument(param: str) -> str:
    """Remove only a top-level C++ default argument from a parameter declaration."""
    depth = 0
    pairs = {"<": ">", "(": ")", "[": "]", "{": "}"}
    closing = set(pairs.values())

    for index, ch in enumerate(param):
        if ch in pairs:
            depth += 1
        elif ch in closing:
            depth = max(depth - 1, 0)
        elif ch == "=" and depth == 0:
            return param[:index].rstrip()

    return param.strip()


def _declaration_definition_key(entry: Dict[str, str]) -> tuple:
    """Identity shared by a public declaration and its implementation definition.

    C++ default arguments belong to the declaration and do not create a different
    overload, so they are intentionally excluded from this identity.
    """
    return (
        entry.get("header", ""),
        entry.get("name", ""),
        entry.get("call", ""),
        entry.get("return_type", ""),
        tuple(_strip_default_argument(param) for param in entry.get("params", [])),
        json.dumps(entry.get("template_params", []), sort_keys=True, ensure_ascii=False),
    )


def _merge_declaration_definition_entries(entries: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Merge proven public-declaration / implementation-definition pairs.

    The public declaration is authoritative for defaults, availability metadata
    and signature text. The implementation record contributes only impl_header.
    Any unexpected metadata difference leaves the records untouched.
    """
    groups = defaultdict(list)
    for index, entry in enumerate(entries):
        groups[_declaration_definition_key(entry)].append((index, entry))

    replacements = {}
    skipped = set()

    allowed_differences = {"impl_header", "params", "signature", "arch"}

    for group in groups.values():
        if len(group) != 2:
            continue

        impl_records = [(index, entry) for index, entry in group if entry.get("impl_header", "")]
        declaration_records = [(index, entry) for index, entry in group if not entry.get("impl_header", "")]

        if len(impl_records) != 1 or len(declaration_records) != 1:
            continue

        impl_index, impl = impl_records[0]
        decl_index, declaration = declaration_records[0]

        keys = set(impl) | set(declaration)
        if any(impl.get(key) != declaration.get(key) for key in keys - allowed_differences):
            continue

        merged = dict(declaration)
        merged["impl_header"] = impl["impl_header"]

        first_index = min(impl_index, decl_index)
        second_index = max(impl_index, decl_index)
        replacements[first_index] = merged
        skipped.add(second_index)

    return [replacements.get(index, entry) for index, entry in enumerate(entries) if index not in skipped]


def _load_supplemental_entries(*, optional: bool = False) -> List[Dict[str, str]]:
    if type(optional) is not bool:
        raise TypeError("optional must be bool")
    if not SUPPLEMENTAL_DECLARATIONS_PATH.exists():
        if optional:
            return []
        raise FileNotFoundError(f"Missing required SIMT supplemental metadata: {SUPPLEMENTAL_DECLARATIONS_PATH}")

    data = json.loads(SUPPLEMENTAL_DECLARATIONS_PATH.read_text(encoding="utf-8"))

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported SIMT supplemental metadata schema")

    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError("SIMT supplemental metadata entries must be a list")

    required = {
        "header",
        "impl_header",
        "name",
        "call",
        "return_type",
        "params",
        "signature",
        "template_params",
        "owner",
        "member_kind",
    }

    identities = set()

    for entry in entries:
        if not isinstance(entry, dict) or not required <= set(entry):
            raise ValueError("Invalid SIMT supplemental declaration")

        identity = (
            entry["header"],
            entry["name"],
            entry["owner"],
            entry["signature"],
        )

        if identity in identities:
            raise ValueError("Duplicate SIMT supplemental declaration")

        identities.add(identity)

    return entries


def _load_entries() -> List[Dict[str, str]]:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(f"Missing registry: {REGISTRY_PATH}")

    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    historical = data["entries"]
    supplemental = _load_supplemental_entries()

    historical_identities = {(
        entry.get("header", ""),
        entry.get("name", ""),
        entry.get("owner", ""),
        entry.get("signature", ""),
    )
                             for entry in historical}

    for entry in supplemental:
        identity = (
            entry["header"],
            entry["name"],
            entry["owner"],
            entry["signature"],
        )

        if identity in historical_identities:
            raise ValueError("SIMT supplemental declaration already exists "
                             "in historical registry")

    return _merge_declaration_definition_entries(historical + supplemental)


def _direct_type_template_var(param_decl: str, template_params) -> str:
    type_params = {str(param.get("name", "")) for param in template_params if param.get("kind") == "type"}

    if not type_params:
        return ""

    text = param_decl.split("=", 1)[0].strip()

    # Remove the runtime parameter name.
    text = re.sub(
        r"\s+[A-Za-z_][A-Za-z0-9_]*\s*$",
        "",
        text,
    )

    # Remove C++ qualifiers/reference markers.
    text = re.sub(
        r"\b(?:const|volatile)\b",
        " ",
        text,
    )
    text = (text.replace("&&", " ").replace("&", " ").replace("*", " "))
    text = " ".join(text.split())

    # Only a direct T-like parameter is inferred here.
    # Composite types such as thread_block_tile<Size, ParentT>
    # are intentionally not treated as ParentT itself.
    if text in type_params:
        return text

    return ""


def _correct_bounded_descriptors(by_module, *, partial: bool = False):
    """Apply reviewed SDK metadata only; fail closed when source records drift.

    A finite arg_dtypes list constrains T through the existing exact dtype rule.
    params/template_params still describe the real template, not invented C++
    overloads. No general alias normalization or template-domain inference occurs.
    """
    if type(partial) is not bool:
        raise TypeError("partial must be bool")
    skipped = []
    canonical = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    evidence = json.loads(METADATA_CORRECTIONS_PATH.read_text(encoding="utf-8"))
    for correction in evidence["corrections"]:
        module, name = correction["module"], correction["python_name"]
        entries = by_module.get(module, [])
        originals = [entry for entry in entries if entry["python_name"] == name]
        if not originals:
            if not partial:
                raise ValueError(f"Missing reviewed SIMT correction target: {module}.{name}")
            skipped.append(f"{module}.{name}")
            continue
        digest = hashlib.sha256(canonical(originals).encode()).hexdigest()
        if digest != correction["expected_input_sha256"]:
            raise ValueError(f"Reviewed SIMT metadata input changed: {module}.{name}")
        normalized = {canonical(dict(entry, **correction["normalize"])) for entry in originals}
        if len(normalized) != 1:
            raise ValueError(f"SDK evidence does not reconcile all declaration fields: {module}.{name}")
        content, = normalized
        base = json.loads(content)
        replacements = [dict(base, arg_dtypes=dtypes) for dtypes in correction["arg_dtype_variants"]]
        output = []
        inserted = False
        for entry in entries:
            if entry["python_name"] != name:
                output.append(entry)
            elif not inserted:
                output.extend(replacements)
                inserted = True
        by_module[module] = output

    # The reviewed SDK places all six current atomic families behind the same
    # __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 guard in
    # device_atomic_functions.h, asc_fp16.h, and asc_bf16.h.  The SDK registry
    # does not carry that preprocessor
    # condition into each record, so preserve it as a reviewed correction
    # before packing descriptors.  This keeps canonical routing fail-closed
    # for 5102 and other targets instead of widening the dtype-only match.
    atomic_names = {
        "atomic_add",
        "atomic_sub",
        "atomic_exch",
        "atomic_max",
        "atomic_min",
        "atomic_cas",
    }
    for module in ("device_atomic_functions", "asc_fp16", "asc_bf16"):
        for entry in by_module.get(module, []):
            if entry["python_name"] in atomic_names:
                entry["arch"] = "架构条件：__NPU_ARCH__ == 3510 || 5102"

    if skipped:
        warnings.warn("Partial descriptor generation omitted correction targets: " + ", ".join(skipped), UserWarning,
                      stacklevel=2)
    return tuple(skipped)


def _correct_current_cooperative_group_queries(by_module):
    """Apply the reviewed CANN 9.3 single-warp tile result ABI in place.

    Keep the historical thread_block_tile descriptors at their original
    catalog positions.  CANN 9.3 changes num_threads/size/thread_rank from
    unsigned long long to unsigned int; the reviewed supplemental declarations
    provide the source evidence but are not emitted as duplicate descriptors.

    _write_descriptors() also uses this helper with explicit partial=True descriptor sets in
    focused generation tests.  Correct every reviewed query that is present
    without requiring all three queries in every invocation; current full-
    catalog coverage is verified separately.
    """
    historical_returns = {
        "thread_rank": "inline unsigned long long",
        "num_threads": "constexpr inline unsigned long long",
        "size": "constexpr inline unsigned long long",
    }

    for entry in by_module.get("cooperative_groups", []):
        name = entry["python_name"]

        if (name in historical_returns and entry.get("owner") == "thread_block_tile"
                and entry.get("member_kind") == "member"):
            if entry.get("return_type") != historical_returns[name]:
                raise AssertionError("Unexpected historical thread_block_tile return type "
                                     f"before CANN 9.3 correction: "
                                     f"{name}: {entry.get('return_type')}")

            if entry.get("dst_dtype") != "uint64":
                raise AssertionError("Unexpected historical thread_block_tile result dtype "
                                     f"before CANN 9.3 correction: "
                                     f"{name}: {entry.get('dst_dtype')}")

            entry["return_type"] = "unsigned int"
            entry["dst_dtype"] = "uint32"


def _write_descriptors(entries: List[Dict[str, str]], *, partial: bool = False) -> Dict[str, List[Dict[str, object]]]:
    """Generate a complete catalog by default; explicit partial input may omit
    reviewed groups, but never bypasses hash checks for groups that are present.
    All input validation/corrections finish before any output file is written.
    """
    # Keep direct writer calls consistent with the normal rebuild pipeline.
    # The merge is fail-closed and idempotent, so already-normalized input
    # remains unchanged.
    entries = _merge_declaration_definition_entries(entries)

    by_module = defaultdict(list)
    for entry in entries:
        public_member = _public_member_metadata(entry)
        if public_member is None:
            continue
        owner, member_kind = public_member

        meta = _entry_meta(entry)
        descriptor = {
            "module":
            meta["module"],
            "python_name":
            meta["python_name"],
            "cpp_name":
            entry["name"],
            "header":
            entry["header"],
            "call":
            entry["call"],
            "arch":
            entry.get("arch", ""),
            "owner":
            owner,
            "member_kind":
            member_kind,
            "template_params":
            entry.get("template_params", []),
            "arg_template_vars":
            [_direct_type_template_var(
                param,
                entry.get("template_params", []),
            ) for param in entry["params"]],
            "params":
            entry["params"],
            "arg_dtypes":
            meta["arg_dtypes"],
            "return_type":
            entry["return_type"],
            "dst_dtype":
            meta["dst_dtype"],
            "rounding":
            meta["rounding"],
            "saturate":
            meta["saturate"],
            "vector_width":
            meta["vector_width"],
        }
        by_module[meta["module"]].append(descriptor)

    _correct_bounded_descriptors(by_module, partial=partial)
    _correct_current_cooperative_group_queries(by_module)

    for module, descriptors in by_module.items():
        path = GENERATED_DIR / f"{module}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(_pack_descriptors(module, descriptors), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return by_module


def main() -> None:
    entries = _load_entries()
    by_module = _write_descriptors(entries)

    print(f"entries: {len(entries)}")
    print(f"modules: {len(by_module)}")
    print(f"descriptor candidates: {sum(len(values) for values in by_module.values())}")


if __name__ == "__main__":
    main()
