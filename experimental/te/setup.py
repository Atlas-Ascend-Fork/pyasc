# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build the optional Python distribution independently of the main setup entry point.

The matching pyasc native runtime must have been built with this extension.
For a complete wheel, use PYASC_SETUP_EXPERIMENTAL=te at the repository root.
"""
import os
from pathlib import Path
import runpy

import setuptools
import setuptools_scm

TE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TE_ROOT.parents[1]


def get_version():
    if override := os.environ.get("PYASC_SETUP_VERSION"):
        return override
    # Share release versioning in a checkout; exported sdists retain PKG-INFO.
    core_setup = REPO_ROOT / "setup.py"
    if core_setup.is_file():
        return runpy.run_path(str(core_setup))["get_project_version"]()
    return setuptools_scm.get_version(root=str(TE_ROOT), fallback_version="1.0.0")


def setup():
    os.chdir(TE_ROOT)
    setuptools.setup(
        name=os.environ.get("PYASC_SETUP_TE_NAME", "pyasc-te"),
        version=get_version(),
        description="Optional Tensor API extension for pyasc",
        packages=setuptools.find_namespace_packages(where="python", include=["asc.experimental.te*"]),
        package_dir={"": "python"},
        package_data={"asc.experimental.te": ["README.md", "py.typed", "runtime/prepared_guard.cpp"]},
        install_requires=[os.environ.get("PYASC_SETUP_NAME", "pyasc")],
        python_requires=">=3.9",
        license="CANN Open Software License Agreement Version 2.0",
        zip_safe=False,
    )


if __name__ == "__main__":
    setup()
