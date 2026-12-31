# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate a structured registry from the Ascend C SIMT API headers."""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

_START_PATTERN = re.compile(r"__SIMT_DEVICE_FUNCTIONS_DECL__\s+inline")
_SIGNATURE_PATTERN = re.compile(
    r"__SIMT_DEVICE_FUNCTIONS_DECL__\s+inline\s+(.+?)\s+([A-Za-z_]\w*)\s*\((.*)\)\s*(?:const\s*)?;?\s*$",
    re.S,
)
_GENERIC_SIGNATURE_PATTERN = re.compile(
    r"(?:__SIMT_DEVICE_FUNCTIONS_DECL__\s+inline\s+)?(.+?)\s+([A-Za-z_]\w*)\s*\((.*)\)\s*;?\s*$",
    re.S,
)

_SKIP_FILES = {
    "internal_functions_impl.h",
}


def _public_header(rel_path: str) -> str:
    base = rel_path.removesuffix("_impl.h") if rel_path.endswith("_impl.h") else rel_path
    return base if base.endswith(".h") else base + ".h"


def _namespace_for(rel_path: str) -> str:
    return "AscendC::Simt" if rel_path.startswith("cpp/") else ""


def _split_params(raw_params: str) -> List[str]:
    if not raw_params.strip():
        return []
    params: List[str] = []
    depth = 0
    current = []
    for ch in raw_params:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            params.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        params.append("".join(current).strip())
    return params


def _split_top_level_commas(text: str) -> List[str]:
    """Split a template parameter list without breaking nested templates."""
    parts = []
    start = 0
    angle = 0
    paren = 0
    bracket = 0

    for i, ch in enumerate(text):
        if ch == "<":
            angle += 1
        elif ch == ">":
            if angle > 0:
                angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")":
            if paren > 0:
                paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            if bracket > 0:
                bracket -= 1
        elif ch == "," and angle == 0 and paren == 0 and bracket == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1

    tail = text[start:].strip()
    if tail:
        parts.append(tail)

    return parts


def _extract_template_clause(signature: str) -> str:
    """Return the contents of the leading template<...> clause."""
    text = signature.lstrip()
    match = re.match(r"template\s*<", text)
    if match is None:
        return ""

    start = match.end()
    depth = 1

    for i in range(start, len(text)):
        ch = text[i]

        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return text[start:i]

    return ""


def _parse_template_params(signature: str) -> List[Dict[str, str]]:
    """Parse a leading C++ template declaration into structured metadata."""
    clause = _extract_template_clause(signature)
    if not clause:
        return []

    result = []

    for item in _split_top_level_commas(clause):
        raw = " ".join(item.split())

        # Separate the default value before classifying the parameter.
        pieces = raw.split("=", 1)
        declaration = pieces[0].strip()
        default = pieces[1].strip() if len(pieces) == 2 else ""

        type_pack_match = re.match(
            r"^(?:typename|class)\s*\.\.\.\s*([A-Za-z_][A-Za-z0-9_]*)$",
            declaration,
        )
        if type_pack_match:
            result.append({
                "kind": "type_pack",
                "name": type_pack_match.group(1),
                "raw": raw,
            })
            continue

        type_match = re.match(
            r"^(?:typename|class)\s+([A-Za-z_][A-Za-z0-9_]*)$",
            declaration,
        )
        if type_match:
            result.append({
                "kind": "type",
                "name": type_match.group(1),
                "raw": raw,
                **({"default": default} if default else {}),
            })
            continue

        non_type_match = re.match(
            r"^(.+?)\s+([A-Za-z_][A-Za-z0-9_]*)$",
            declaration,
        )
        if non_type_match:
            item = {
                "kind": "non_type",
                "type": " ".join(non_type_match.group(1).split()),
                "name": non_type_match.group(2),
                "raw": raw,
            }
            if default:
                item["default"] = default
            result.append(item)
            continue

        # Preserve unsupported forms instead of silently guessing.
        result.append({
            "kind": "unknown",
            "name": "",
            "raw": raw,
        })

    return result


_CLASS_PATTERN = re.compile(
    r"\b(class|struct)\s+([A-Za-z_]\w*)\b[^;{]*\{",
    re.S,
)


def _collect_class_spans(text: str):
    spans = []

    for match in _CLASS_PATTERN.finditer(text):
        class_kind = match.group(1)
        owner = match.group(2)
        open_brace = text.rfind("{", match.start(), match.end())
        if open_brace < 0:
            continue

        depth = 1
        pos = open_brace + 1

        while pos < len(text) and depth:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1

        if depth == 0:
            spans.append((open_brace, pos - 1, owner, class_kind))

    return spans


def _enclosing_class(class_spans, position: int) -> str:
    matches = [(start, owner) for start, end, owner, _ in class_spans if start < position < end]
    if not matches:
        return ""

    # Prefer the innermost enclosing class.
    return max(matches, key=lambda item: item[0])[1]


_ACCESS_SPECIFIER_PATTERN = re.compile(r"\b(public|private|protected)\s*:")


def _class_access_at(text: str, class_spans, owner: str, position: int) -> str:
    span = next(
        ((start, end, class_kind)
         for start, end, span_owner, class_kind in class_spans
         if span_owner == owner and start < position < end),
        None,
    )
    if span is None:
        return ""

    start, _, class_kind = span
    access = "private" if class_kind == "class" else "public"

    body = text[start + 1:position]
    depth = 0
    index = 0

    while index < len(body):
        char = body[index]

        if char == "{":
            depth += 1
            index += 1
            continue

        if char == "}":
            depth = max(0, depth - 1)
            index += 1
            continue

        if depth == 0:
            match = _ACCESS_SPECIFIER_PATTERN.match(body, index)
            if match:
                access = match.group(1)
                index = match.end()
                continue

        index += 1

    return access


def _is_friend_declaration(text: str, position: int) -> bool:
    statement_start = max(
        text.rfind(";", 0, position),
        text.rfind("{", 0, position),
        text.rfind("}", 0, position),
    )
    prefix = text[statement_start + 1:position]
    return re.search(r"\bfriend\s*$", prefix.strip()) is not None


def _preceding_template_clause(text: str, position: int) -> str:
    """Return a template clause immediately preceding a declaration."""
    end = position
    while end > 0 and text[end - 1].isspace():
        end -= 1

    if end == 0 or text[end - 1] != ">":
        return ""

    depth = 0
    for index in range(end - 1, -1, -1):
        if text[index] == ">":
            depth += 1
        elif text[index] == "<":
            depth -= 1
            if depth == 0:
                prefix = text[:index]
                match = re.search(r"\btemplate\s*$", prefix)
                if match:
                    return text[match.start():end]
                return ""
    return ""


def parse_simt_headers(simt_dir: Path, *, allow_empty_headers: bool = False) -> List[Dict[str, str]]:
    if type(allow_empty_headers) is not bool:
        raise TypeError("allow_empty_headers must be bool")
    if not simt_dir.exists():
        raise FileNotFoundError(f"Missing SIMT header directory: {simt_dir}")
    if not simt_dir.is_dir():
        raise NotADirectoryError(f"SIMT header path is not a directory: {simt_dir}")
    entries: List[Dict[str, str]] = []
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(simt_dir):
        dirnames.sort()
        for filename in sorted(filenames):
            if not filename.endswith((".h", ".hpp")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, filename), simt_dir).replace("\\", "/")
            if rel.startswith("cpp/dav_c310/") or filename in _SKIP_FILES:
                continue
            files.append(Path(dirpath) / filename)

    files.sort(key=lambda path: path.relative_to(simt_dir).as_posix())
    if not files and not allow_empty_headers:
        raise ValueError(f"No eligible SIMT headers found: {simt_dir}")

    for path in files:
        rel = os.path.relpath(path, simt_dir).replace("\\", "/")
        text = path.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
        text = re.sub(r"//[^\n]*", " ", text)
        class_spans = _collect_class_spans(text)

        for match in _START_PATTERN.finditer(text):
            end = match.end()
            while end < len(text) and text[end] not in "{;":
                end += 1
            if end >= len(text):
                continue
            signature = text[match.start():end]
            sig_match = _SIGNATURE_PATTERN.search(signature)
            if sig_match is None:
                continue

            return_type = " ".join(sig_match.group(1).split())
            name = sig_match.group(2)
            if name.startswith("__internal_") or name.endswith("Impl"):
                continue
            params = _split_params(sig_match.group(3))
            namespace = _namespace_for(rel)
            call = f"{namespace}::{name}" if namespace else name

            owner = ""
            member_kind = ""
            if _is_friend_declaration(text, match.start()):
                continue
            owner = _enclosing_class(class_spans, match.start())
            if owner:
                access = _class_access_at(
                    text,
                    class_spans,
                    owner,
                    match.start(),
                )
                if access != "public":
                    continue
                member_kind = "static_member" if return_type.startswith("static ") else "member"

            template_clause = _preceding_template_clause(text, match.start())
            entry = {
                "header": _public_header(rel),
                "impl_header": rel,
                "name": name,
                "call": call,
                "return_type": return_type,
                "params": params,
                "signature": " ".join(signature.split()),
                "template_params": _parse_template_params(template_clause + "\n" + signature),
            }
            if owner:
                entry["owner"] = owner
                entry["member_kind"] = member_kind
            entries.append(entry)
    return entries


def _xlsx_declaration_body(signature: str) -> str:
    """Remove only a balanced leading template and recognized modifier tokens."""
    text = signature.strip()
    match = re.match(r"template\s*<", text)
    if match is not None:
        depth = 1
        for index in range(match.end(), len(text)):
            depth += (text[index] == "<") - (text[index] == ">")
            if depth == 0:
                text = text[index + 1:].lstrip()
                break
        else:
            raise ValueError("Unterminated XLSX template declaration")
    modifier = re.compile(r"^(?:__SIMT_DEVICE_FUNCTIONS_DECL__|inline|static|constexpr)\b\s*")
    while (match := modifier.match(text)) is not None:
        text = text[match.end():]
    return text


def parse_xlsx_registry(xlsx_path: Path) -> List[Dict[str, str]]:
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    entries: List[Dict[str, str]] = []
    current_header = ""
    for row in ws.iter_rows(min_row=2, values_only=True):
        if len(row) < 3:
            continue
        if row[0] is None and row[1] is None and row[2] is None:
            continue
        if row[1]:
            current_header = str(row[1]).strip()
        api = str(row[2]).strip() if row[2] else ""
        note = str(row[3]).strip() if len(row) > 3 and row[3] else ""
        if not api:
            continue
        match = _GENERIC_SIGNATURE_PATTERN.search(_xlsx_declaration_body(api))
        if match is None:
            continue
        return_type = " ".join(match.group(1).split())
        name = match.group(2)
        params = _split_params(match.group(3))
        namespace = _namespace_for(current_header)
        call = f"{namespace}::{name}" if namespace else name
        entries.append({
            "header": current_header,
            "impl_header": "",
            "name": name,
            "call": call,
            "return_type": return_type,
            "params": params,
            "signature": " ".join(api.split()),
            "raw_signature": str(row[2]),
            "template_params": _parse_template_params(api),
            "arch": note,
        })
    return entries


def _entry_key(entry: Dict[str, str]) -> tuple:
    return (
        entry["header"],
        entry["name"],
        entry["return_type"],
        tuple(entry["params"]),
    )


def write_registry(simt_dir: Path, xlsx_path: Optional[Path], output: Path, *,
                   allow_empty_headers: bool = False) -> None:
    entries = parse_simt_headers(simt_dir, allow_empty_headers=allow_empty_headers)
    if xlsx_path is not None:
        table_entries = parse_xlsx_registry(xlsx_path)
        seen = {_entry_key(entry) for entry in entries}
        for entry in table_entries:
            key = _entry_key(entry)
            if key in seen:
                continue
            entries.append(entry)
            seen.add(key)
    if not entries and not allow_empty_headers:
        raise ValueError("No SIMT declarations found; empty audit input requires allow_empty_headers=True")
    entries.sort(key=lambda entry: (_entry_key(entry), json.dumps(entry, sort_keys=True, ensure_ascii=False)))
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "header-snapshot:simt_api",
        "xlsx": "excel-import:" + xlsx_path.name if xlsx_path is not None else "",
        "provenance": {
            "role": "generated declaration discovery input; not runtime resolver data",
            "sdk_identity": "not recorded by generator; determined by supplied headers",
            "paths": "header and impl_header are relative to the supplied SIMT headers",
        },
        "entries": entries,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    counts = Counter(entry["name"] for entry in entries)
    print(f"entries: {len(entries)}")
    print(f"unique names: {len(counts)}")
    print(f"output: {output}")
    for name, count in counts.most_common(10):
        print(f"  {name}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the SIMT API registry for pyasc.")
    parser.add_argument("--simt-api-dir", type=Path, required=True)
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "metadata/simt_api_registry.generated.json",
    )
    parser.add_argument("--allow-empty-headers", action="store_true",
                        help="Explicitly allow an empty declaration-discovery audit input")
    args = parser.parse_args()
    write_registry(args.simt_api_dir, args.xlsx, args.output, allow_empty_headers=args.allow_empty_headers)


if __name__ == "__main__":
    main()
