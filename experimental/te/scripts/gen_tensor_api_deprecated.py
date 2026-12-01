#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regenerate the checked-in deprecated Tensor API catalog from asc-devkit headers.

The public ``include/tensor_api`` headers are the source of truth. The snapshot
is checked in so the extension can warn without a local asc-devkit checkout.
"""

from __future__ import annotations

import argparse
import pprint
import sys
from pathlib import Path

_TE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _TE_ROOT.parent.parent
_PYTHON_ROOT = _TE_ROOT / "python"
_DEFAULT_OUT = _PYTHON_ROOT / "asc" / "experimental" / "te" / "_tensor_api_deprecated_catalog.py"

_HEADER = '''# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generated deprecated Tensor API (``asc::te``) catalog. Do not edit.

Regenerate with ``python experimental/te/scripts/gen_tensor_api_deprecated.py`` after an
asc-devkit header change. Each value is ``(version, removal_date, replacement,
message)``, taken from the ``ASC_DEPRECATED`` mark on the declaration.
"""

from __future__ import annotations

from typing import Optional

# yapf: disable
TENSOR_API_DEPRECATED: dict[str, tuple[Optional[str], Optional[str], Optional[str], Optional[str]]] = {
'''


def render_catalog(payload: dict[str, tuple]) -> str:
    body = pprint.pformat(payload, width=100, sort_dicts=True)
    if body.startswith("{") and body.endswith("}"):
        inner = body[1:-1].strip()
        body = inner + ",\n}" if inner else "}"
    return _HEADER + body + "\n# yapf: enable\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers", help="Path to include/tensor_api or an asc-devkit root")
    parser.add_argument("-o", "--output", type=Path, default=_DEFAULT_OUT)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(_PYTHON_ROOT))
    sys.path.insert(0, str(_REPO_ROOT / "python"))
    from asc.experimental.te._tensor_api_deprecated import (  # pylint: disable=import-outside-toplevel
        catalog_payload, find_tensor_api_include_root, parse_tensor_api_deprecated_headers,
    )

    root = args.headers or find_tensor_api_include_root()
    if root is None:
        print("asc-devkit Tensor API headers not found; set ASC_DEVKIT_PATH or pass --headers", file=sys.stderr)
        return 2
    parsed = parse_tensor_api_deprecated_headers(root)
    payload = catalog_payload(parsed)
    if not payload:
        print(f"no deprecated Tensor API names parsed from {root}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_catalog(payload), encoding="utf-8")
    print(f"wrote {len(payload)} deprecated Tensor API names to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
