# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deprecated Ascend C Tensor API names, sourced from asc-devkit headers.

CANN 9.3.0 introduced the
``ASC_DEPRECATED(version, removal_date, replacement)`` macro for the Tensor API
and uses it to retire the 9.2.0 PascalCase member spellings in favour of the
snake_case ones::

    ASC_DEPRECATED(9.2.0, "2027/09/07", capacity)
    __aicore__ inline constexpr decltype(auto) Capacity() const;

The macro is defined in ``tensor_api/tensor/layout_type.h`` and
``tensor_api/tensor/tensor_interface.h``. Only ``include/tensor_api`` is
parsed. ``impl/tensor_api/legacy`` is excluded for a different reason than
"internal": it is *not* deprecated by construction - it marks each symbol,
about 38 of them, with the same ``ASC_DEPRECATED``. But it is the 9.2.0
``namespace AscendC::Te`` shim (``using namespace asc::te;`` plus PascalCase
free functions such as ``Coshape``/``Cosize``/``GetShape``), and te emits and
wraps only ``asc::te`` snake_case, so every name in it is one te can neither
call nor wrap. Scanning it would add names to the registry that no te caller
can reach. PascalCase calls are outside te's emission surface: te wraps and
emits only the snake_case API, and it no longer ships a PascalCase
style-rewrite layer.

Production uses only the snapshot lookup, to attach accurate deprecation
warnings to the legacy ``te.Engine`` alias in :mod:`asc.experimental.te.memory`.
The ``find_*``/``warn_*`` source-scanning helpers below are kept for the
generator's checks and the unit tests; te no longer scans generated Ascend C on
the emission path, so nothing here blocks a deprecated spelling at compile
time.

Runtime lookup uses the checked-in snapshot. Regenerating it with
``python experimental/te/scripts/gen_tensor_api_deprecated.py`` is how a header
change lands in Python; the unit tests check that the snapshot and headers
agree.
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from asc.common.deprecation import DeprecationInfo, warn_deprecated


class AscTensorApiDeprecationWarning(DeprecationWarning):
    """A deprecated Ascend C Tensor API symbol is used from Python."""


_ASC_DEPRECATED_RE = re.compile(
    r'ASC_DEPRECATED\s*\(\s*(?P<version>[^,]+?)\s*,\s*"(?P<date>[^"]+)"\s*,\s*(?P<repl>[^)]*?)\)', )
_ATTR_DEPRECATED_RE = re.compile(
    r'\[\[\s*deprecated\s*\(\s*(?P<msg>(?:"(?:[^"\\]|\\.)*"\s*)+)\s*\)\s*\]\]',
    re.DOTALL,
)
_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_STRING_LIT_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_USE_RE = re.compile(r"Please use\s+(.+?)(?:\s+instead|\.|$)", re.IGNORECASE | re.DOTALL)
_SINCE_RE = re.compile(r"deprecated since\s+([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)

# `__aicore__ inline constexpr decltype(auto) Capacity() const;` — the declared
# name is the first calling identifier that is not a type/deduction keyword.
_CALLABLE_RE = re.compile(r"([A-Za-z_]\w*)\s*\(")
_KEYWORDS = frozenset({
    "decltype",
    "sizeof",
    "alignof",
    "noexcept",
    "operator",
    "static_cast",
    "reinterpret_cast",
    "const_cast",
    "dynamic_cast",
    "declval",
    "enable_if_t",
    "is_same_v",
    "remove_cvref_t",
    "if",
    "for",
    "while",
    "return",
    "switch",
    "throw",
    "requires",
    "sizeof_t",
    "decltype_t",
})
# A mark applies to the declaration that follows it; stop at its terminator.
_DECL_TAIL_RE = re.compile(r"[^;{}]*[;{]", re.DOTALL)


@dataclass(frozen=True)
class DeprecatedTensorApi(DeprecationInfo):
    """One Tensor API name recorded from an ``ASC_DEPRECATED`` / ``[[deprecated]]`` mark."""

    header: str = ""
    fully: bool = False


def _strip_c_comments(text: str) -> str:
    return _C_COMMENT_RE.sub(lambda m: " " if m.group(0).startswith("/*") else "", text)


def _decode_concat_strings(raw: str) -> str:
    return "".join(bytes(part[1:-1], "utf-8").decode("unicode_escape") for part in _STRING_LIT_RE.findall(raw))


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _replacement_from_message(message: str) -> Optional[str]:
    match = _USE_RE.search(message)
    return _collapse_ws(match.group(1)) if match else None


def _version_from_message(message: str) -> Optional[str]:
    match = _SINCE_RE.search(message)
    return match.group(1) if match else None


def _declared_name(text: str, start: int) -> Optional[str]:
    """Return the name declared immediately after a deprecation mark at ``start``."""
    tail = _DECL_TAIL_RE.match(text, start)
    if tail is None:
        return None
    for match in _CALLABLE_RE.finditer(tail.group(0)):
        if match.group(1) not in _KEYWORDS:
            return match.group(1)
    return None


def _record(
    dest: Dict[str, DeprecatedTensorApi],
    name: str,
    header: str,
    *,
    version: Optional[str] = None,
    removal_date: Optional[str] = None,
    replacement: Optional[str] = None,
    message: Optional[str] = None,
) -> None:
    version = version.strip() if version else None
    removal_date = removal_date.strip() if removal_date else None
    replacement = _collapse_ws(replacement) if replacement else None
    message = _collapse_ws(message) if message else None
    previous = dest.get(name)
    if previous is None:
        dest[name] = DeprecatedTensorApi(name, version, removal_date, replacement, message, header)
        return
    dest[name] = replace(
        previous,
        version=previous.version or version,
        removal_date=previous.removal_date or removal_date,
        replacement=previous.replacement or replacement,
        message=previous.message or message,
    )


def parse_tensor_api_deprecated_text(text: str, header: str = "") -> Dict[str, DeprecatedTensorApi]:
    """Parse deprecated Tensor API names from one header's text."""
    found: Dict[str, DeprecatedTensorApi] = {}
    stripped = _strip_c_comments(text)
    # The macro definition itself names a parameter, not a deprecated symbol.
    # Drop only its logical line: the body continues with backslashes.
    stripped = re.sub(r"#\s*define\s+ASC_DEPRECATED\b[^\n]*(?:\\\n[^\n]*)*", " ", stripped)
    for match in _ASC_DEPRECATED_RE.finditer(stripped):
        name = _declared_name(stripped, match.end())
        if name is None or name == "ASC_DEPRECATED":
            continue
        _record(
            found,
            name,
            header,
            version=match.group("version"),
            removal_date=match.group("date"),
            replacement=match.group("repl"),
        )
    for match in _ATTR_DEPRECATED_RE.finditer(stripped):
        name = _declared_name(stripped, match.end())
        if name is None:
            continue
        message = _decode_concat_strings(match.group("msg"))
        _record(
            found,
            name,
            header,
            version=_version_from_message(message),
            replacement=_replacement_from_message(message),
            message=message,
        )
    return found


def iter_tensor_api_headers(include_root: str | os.PathLike[str]) -> Iterable[Path]:
    """Yield public Tensor API headers under ``include/tensor_api``."""
    root = Path(include_root)
    if root.name != "tensor_api":
        candidate = root / "tensor_api"
        if candidate.is_dir():
            root = candidate
        elif (root / "include" / "tensor_api").is_dir():
            root = root / "include" / "tensor_api"
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.h")):
        yield path


def parse_tensor_api_deprecated_headers(include_root: str | os.PathLike[str]) -> Dict[str, DeprecatedTensorApi]:
    """Parse every public Tensor API header into one name -> mark mapping."""
    deprecated: Dict[str, DeprecatedTensorApi] = {}
    root = Path(include_root)
    for path in iter_tensor_api_headers(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            relative = str(path.relative_to(root))
        except ValueError:
            relative = path.name
        for name, info in parse_tensor_api_deprecated_text(text, relative).items():
            existing = deprecated.get(name)
            if existing is None:
                deprecated[name] = info
                continue
            deprecated[name] = replace(
                existing,
                version=existing.version or info.version,
                removal_date=existing.removal_date or info.removal_date,
                replacement=existing.replacement or info.replacement,
                message=existing.message or info.message,
            )
    return deprecated


def find_tensor_api_include_root() -> Optional[str]:
    """Locate ``include/tensor_api`` from the environment or well-known checkouts."""
    for env_name in ("ASC_DEVKIT_PATH", "ASCEND_DEVKIT_PATH"):
        value = os.environ.get(env_name)
        if not value:
            continue
        for candidate in (os.path.join(value, "include", "tensor_api"), os.path.join(value, "tensor_api")):
            if os.path.isdir(candidate):
                return candidate
    for candidate in (
            "/root/asc-devkit/include/tensor_api",
            os.path.join(os.path.expanduser("~"), "asc-devkit", "include", "tensor_api"),
    ):
        if os.path.isdir(candidate):
            return candidate
    home = os.environ.get("ASCEND_HOME_PATH")
    if home:
        for candidate in (
                os.path.join(home, "aarch64-linux", "asc", "include", "tensor_api"),
                os.path.join(home, "x86_64-linux", "asc", "include", "tensor_api"),
                os.path.join(home, "asc", "include", "tensor_api"),
        ):
            if os.path.isdir(candidate):
                return candidate
    return None


def catalog_payload(mapping: Dict[str, DeprecatedTensorApi]) -> Dict[str, tuple]:
    """Render a mapping into the generated catalog's plain-data shape."""
    return {
        name: (info.version, info.removal_date, info.replacement, info.message)
        for name, info in sorted(mapping.items())
    }


@functools.lru_cache(maxsize=1)
def get_deprecated_tensor_apis() -> Dict[str, DeprecatedTensorApi]:
    """Deprecated Tensor API names from the checked-in snapshot."""
    from ._tensor_api_deprecated_catalog import TENSOR_API_DEPRECATED

    catalog: Dict[str, DeprecatedTensorApi] = {}
    for name, payload in TENSOR_API_DEPRECATED.items():
        version, removal_date, replacement, message = payload
        catalog[name] = DeprecatedTensorApi(name, version, removal_date, replacement, message)
    return catalog


def _call_re(name: str) -> str:
    """Match a call to ``name``, with or without explicit template arguments.

    The retired members are variadic templates - ``Get<Is...>()``,
    ``Shape<Is...>()`` and friends - so the canonical call spells its arguments
    out and a plain ``name(`` pattern misses exactly the calls users write.
    The template-argument group stops at any bracket or paren so it cannot run
    away across a call, and it is optional so the non-template members of the
    same registry still match.
    """
    return r"(?<![A-Za-z0-9_])(?:\w+\.|\w+->|::)?%s(?:\s*<[^<>()]*>)?\s*\(" % re.escape(name)


def find_deprecated_tensor_api_calls(source: str) -> List[DeprecatedTensorApi]:
    """Deprecated Tensor API members called from Ascend C ``source``.

    Matches both member calls (``tensor.Shape()``) and free calls
    (``MakeTensor(``) that the legacy ``namespace AscendC::Te`` shim
    re-exports. The scan is deliberately name-based: a deprecated Tensor API
    name is unambiguous, so no attempt is made to resolve the receiver's type.
    Not wired into the emission path; it exists for the generator's checks and
    the unit tests.
    """
    deprecated = get_deprecated_tensor_apis()
    stripped = _strip_c_comments(source)
    found: Dict[str, DeprecatedTensorApi] = {}
    for name, info in deprecated.items():
        if re.search(_call_re(name), stripped):
            found[name] = info
    return [found[name] for name in sorted(found)]


def warn_deprecated_tensor_apis_in_source(source: str, *, stacklevel: int = 2) -> None:
    """Warn for every deprecated Tensor API member called from Ascend C ``source``."""
    for info in find_deprecated_tensor_api_calls(source):
        warn_deprecated(info, stacklevel=stacklevel, category=AscTensorApiDeprecationWarning)
