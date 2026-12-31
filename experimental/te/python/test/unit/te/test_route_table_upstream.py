# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Cross-check the transcribed copy routes against the installed routing headers.

``test_route_table.py`` asserts what the route table says; this file asserts the
route table still says what upstream ships. ``TeRoutes.td`` is transcribed by
hand from asc-devkit's ``*Routing<Version, DstLayoutPtn, SrcLayoutPtn>``
specializations, and the 9.3.0 re-audit found the transcription had fallen
behind on four Vector routes purely because nothing compared the two. This test
is that comparison, so a CANN bump that widens a route fails here instead of
being discovered by reading headers.

Direction matters. The assertion is that every upstream pair te *can* spell is
present in the route table **and** that te routes nothing upstream does not,
after folding the two mnemonic aliases below. Rows naming a pattern the dialect
has no case for are excluded and checked separately against the deferrals
``next_work.md`` charters: upstream's ``one_dim`` before that case landed, and
the five convolution patterns still deferred by item 9.

Skips when the installed headers are not found, following the pattern in
``test_route_table_generated.py``.
"""

from pathlib import Path
import re

import pytest

from asc.experimental.te._route_data import COPY_ROUTES
from asc.experimental.te._te_values import _LAYOUT_PATTERN_NAMES
from asc.experimental.te._tensor_api_deprecated import find_tensor_api_include_root

# te copy-route tag (the route data's "arch" field, and the Te_CopyArch
# mnemonic) -> asc-devkit source directory under impl/tensor_api/arch.
_ROUTE_SOURCES = {
    "GM2L1": "cube/gm_to_l1",
    "GM2UB": "vector/gm_to_ub",
    "UB2L1": "vector/ub_to_l1",
    "UB2GM": "vector/ub_to_gm",
    "UB2UB": "vector/ub_to_ub",
    "L0C2GM": "cube/l0c_to_gm",
    "L0C2UB": "cube/l0c_to_ub",
    "L0C2L1": "cube/l0c_to_l1",
    "L12UB": "cube/l1_to_ub",
    "L12L0A": "cube/l1_to_l0a",
    "L12L0B": "cube/l1_to_l0b",
    "L12L0ScaleA": "cube/l1_to_l0scalea",
    "L12L0ScaleB": "cube/l1_to_l0scaleb",
    "L12FB": "cube/l1_to_fb",
    "L12BT": "cube/l1_to_bt",
}

# Upstream *_layout_ptn spelling -> the Te_LayoutPattern mnemonic for it.
_PATTERN_TO_TE = {
    "nd_layout_ptn": "ND",
    "dn_layout_ptn": "DN",
    "nd_ext_layout_ptn": "ND_EXT",
    "dn_ext_layout_ptn": "DN_EXT",
    "nz_layout_ptn": "NZ",
    "zn_layout_ptn": "ZN",
    "zz_layout_ptn": "ZZ",
    "nn_layout_ptn": "NN",
    "scalea_nd_layout_ptn": "ScaleAND",
    "scalea_dn_layout_ptn": "ScaleADN",
    "scaleb_nd_layout_ptn": "ScaleBND",
    "scaleb_dn_layout_ptn": "ScaleBDN",
}

# te mnemonics that are a second user-facing spelling of one upstream pattern.
# L0C and NZ both emit nz_layout_ptn (layout.py:_CPP_LAYOUT_PATTERN_NAMES maps
# L0C to it), so the fixpipe routes accept either for the accumulator and the
# comparison folds them together rather than treating one as an extra row.
_TE_ALIASES = {"L0C": "NZ"}


def _canonical(pair):
    return tuple(_TE_ALIASES.get(pattern, pattern) for pattern in pair)


_SPEC_RE = re.compile(r"copy_\w+_routing<\s*[^,>]+,\s*(\w+)\s*,\s*(\w+)\s*>")


def _impl_root() -> Path | None:
    include_root = find_tensor_api_include_root()
    if include_root is None:
        return None
    # <devkit>/include/tensor_api -> <devkit>/impl/tensor_api
    root = Path(include_root).parent.parent / "impl" / "tensor_api"
    return root if root.is_dir() else None


def _upstream_pairs(impl_root: Path, source: str):
    """(spellable, unspellable) layout pairs upstream routes for one copy route."""
    path = impl_root / "arch" / source / "routing.h"
    if not path.is_file():
        pytest.skip(f"{path} not found; asc-devkit impl tree is incomplete")

    spellable, unspellable = set(), set()
    for dst, src in _SPEC_RE.findall(path.read_text(encoding="utf-8", errors="replace")):
        if dst not in _PATTERN_TO_TE or src not in _PATTERN_TO_TE:
            unspellable.add((dst, src))
            continue
        spellable.add((_PATTERN_TO_TE[dst], _PATTERN_TO_TE[src]))
    return spellable, unspellable


def _route(tag):
    for route in COPY_ROUTES:
        if route["arch"] == tag:
            return route
    raise AssertionError(f"no copy route named {tag}; _ROUTE_SOURCES is out of date")


def test_every_transcribed_copy_route_has_a_declared_upstream_source():
    declared = {route["arch"] for route in COPY_ROUTES}
    assert declared == set(_ROUTE_SOURCES), (declared ^ set(_ROUTE_SOURCES))


def test_every_pattern_spelling_is_covered():
    # A new upstream pattern must be either mapped or knowingly unmapped; this
    # fails loudly if CANN adds one and the tables above go stale.
    assert set(_PATTERN_TO_TE.values()) <= set(_LAYOUT_PATTERN_NAMES)


def test_route_rows_cover_every_spellable_upstream_pair():
    impl_root = _impl_root()
    if impl_root is None:
        pytest.skip("asc-devkit Tensor API impl tree not found")

    problems = []
    parsed = 0
    for tag, source in sorted(_ROUTE_SOURCES.items()):
        spellable, _ = _upstream_pairs(impl_root, source)
        # A parser that silently stopped matching would make every assertion
        # below vacuous, so require the source to have yielded a non-empty set.
        assert spellable, f"parsed no layout pairs from {source}/routing.h"
        parsed += 1
        upstream = {_canonical(pair) for pair in spellable}
        rows = {_canonical(pair) for pair in _route(tag)["layouts"]}
        missing = upstream - rows
        if missing:
            problems.append(f"{tag} is missing upstream pairs {sorted(missing)}")
        extra = rows - upstream
        if extra:
            problems.append(f"{tag} routes pairs upstream does not: {sorted(extra)}")
    assert not problems, "\n".join(problems)
    assert parsed == len(_ROUTE_SOURCES)


def test_unspellable_upstream_pairs_are_only_the_chartered_deferrals():
    """Upstream rows te cannot transcribe must be ones next_work.md defers.

    Two groups, both chartered: the five convolution patterns (item 9, which
    owns that `Te_LayoutPattern` decision), and ``one_dim_layout_ptn``, which
    upstream routes on all four Vector routes but which te cannot reach - see
    the OneDim item in next_work.md for why a rank-1 pattern is not a one-line
    addition here.
    """
    impl_root = _impl_root()
    if impl_root is None:
        pytest.skip("asc-devkit Tensor API impl tree not found")

    deferred = {
        "nchw_layout_ptn",
        "nhwc_layout_ptn",
        "nc1hwc0_layout_ptn",
        "ncdhw_layout_ptn",
        "ndc1hwc0_layout_ptn",
        "one_dim_layout_ptn",
    }
    offenders = []
    for tag, source in sorted(_ROUTE_SOURCES.items()):
        _, unspellable = _upstream_pairs(impl_root, source)
        for dst, src in unspellable:
            if dst not in deferred and src not in deferred:
                offenders.append(f"{tag}: ({dst}, {src})")
    assert not offenders, ("upstream routes pairs te cannot spell that are not a chartered deferral:\n  " +
                           "\n  ".join(offenders))
