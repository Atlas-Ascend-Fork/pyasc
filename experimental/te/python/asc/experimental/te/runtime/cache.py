# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Extension-owned compilation identity, computed once per process environment.

Restart the process after editing compiler sources, native headers or the
toolchain. The warm launch path never walks or hashes the header tree.
"""

import hashlib
import os
import shutil
from functools import lru_cache
from pathlib import Path


def _hash_tree(digest, root, suffix=None):
    root = Path(root).resolve()
    digest.update(str(root).encode())
    if not root.is_dir():
        digest.update(b"<missing>")
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or (suffix and path.suffix != suffix):
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")


@lru_cache(maxsize=8)
def environment_key(devkit_roots, toolkit, compiler, linker, extension_root):
    """Include extension code and native source contents in persistent keys.

    Git HEAD alone is insufficient for a dirty checkout or a source archive.
    Header contents cover both public declarations and implementation headers.
    Core PyAsc already includes libpyasc and its own Python code in its key.
    """
    digest = hashlib.sha256(b"pyasc-te.environment.v1\0")
    _hash_tree(digest, extension_root, suffix=".py")
    for root in devkit_roots:
        for subtree in ("include", "impl"):
            _hash_tree(digest, Path(root) / subtree)
    digest.update(str(Path(toolkit).resolve()).encode())
    for command in (compiler, linker):
        executable = shutil.which(command)
        digest.update(str(executable or command).encode())
        if executable:
            stat = os.stat(executable)
            digest.update(repr((stat.st_size, stat.st_mtime_ns, stat.st_ino)).encode())
    return digest.hexdigest()
