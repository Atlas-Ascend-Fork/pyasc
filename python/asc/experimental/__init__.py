# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Namespace for optional, unstable Ascend programming-model extensions."""

import importlib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_extensions = _REPO_ROOT / "experimental"
if _extensions.is_dir():
    for _child in sorted(_extensions.iterdir()):
        _pkg = _child / "python" / "asc" / "experimental"
        if _pkg.is_dir():
            __path__.append(str(_pkg))


def _extension_names():
    names = set()
    for root in __path__:
        path = Path(root)
        if path.is_dir():
            names.update(child.name for child in path.iterdir() if (child / "__init__.py").is_file())
    return names


__all__ = sorted(_extension_names())


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = f"{__name__}.{name}"
    try:
        module = importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        hint = (f"{module_name} is optional and is not installed. Select it from the repository root with: "
                f"PYASC_SETUP_EXPERIMENTAL={name} pip install .")
        raise AttributeError(hint) from exc
    globals()[name] = module
    return module


def __dir__():
    return sorted(set(globals()) | set(__all__))
