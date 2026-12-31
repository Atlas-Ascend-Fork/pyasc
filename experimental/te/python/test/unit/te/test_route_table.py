# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Contract over the generated te route table (no MLIR).

These are the invariants the C++ side relies on, plus the facts the old
hand-written host table got wrong before the table existed.
"""

import pytest

from asc.experimental import te
from asc.experimental.te import _arch, _routes
from asc.experimental.te._route_data import COPY_ROUTES, MMAD_ROUTES

_ENGINES = {"GM", "UB", "L1", "L0A", "L0B", "L0C", "BIAS", "FIXBUF", "L0ScaleA", "L0ScaleB"}
_PATTERNS = {
    "ND",
    "DN",
    "ND_EXT",
    "DN_EXT",
    "NZ",
    "ZN",
    "ZZ",
    "NN",
    "L0C",
    "ScaleADN",
    "ScaleAND",
    "ScaleBDN",
    "ScaleBND",
}
_TRAIT_KINDS = {"DataCopy", "LoadData", "Fixpipe"}
_TRAIT_FIELDS = {"transposed", "roundMode", "enableRelu", "enableChannelSplit", "dualDst"}


def _route(tag):
    return next(r for r in COPY_ROUTES if r["cpp_class"] == tag)


# -- structural invariants the C++ table assumes -------------------------------


def test_copy_routes_are_keyed_uniquely_by_arch_and_trait_kind():
    keys = [(r["arch"], r["trait_kind"]) for r in COPY_ROUTES]
    assert len(keys) == len(set(keys))
    # One trait kind per arch is what lets expectedTraitKindForArch name the
    # required kind in a diagnostic.
    archs = [r["arch"] for r in COPY_ROUTES]
    assert len(archs) == len(set(archs))


def test_every_route_names_known_enum_cases():
    for route in COPY_ROUTES:
        assert route["dst_engine"] in _ENGINES, route
        assert route["src_engine"] in _ENGINES, route
        assert route["trait_kind"] in _TRAIT_KINDS, route
        assert set(route["trait_args"]) <= _TRAIT_FIELDS, route
        for dst, src in route["layouts"]:
            assert dst in _PATTERNS and src in _PATTERNS, (route["arch"], dst, src)


def test_no_route_accepts_every_layout():
    # An empty layout list would mean "anything goes", which is the hardcoded
    # fallback the route table replaces.
    for route in COPY_ROUTES:
        assert route["layouts"], route["arch"]


def test_callee_names_follow_the_pass_convention():
    # te-to-emitasc builds no callee strings of its own; it emits exactly these.
    for route in COPY_ROUTES:
        assert route["make_callee"] == f"PyAscTeMakeCopy{route['arch']}"
        assert route["trait_callee"] == f"PyAscTe{route['trait_kind']}Trait{route['arch']}"


def test_trait_args_match_the_trait_kind():
    for route in COPY_ROUTES:
        if route["trait_kind"] == "DataCopy":
            assert route["trait_args"] == ()
        elif route["trait_kind"] == "LoadData":
            assert route["trait_args"] == ("transposed", )
        else:
            assert route["trait_args"][:3] == ("roundMode", "enableRelu", "enableChannelSplit")


def test_mmad_routes_cover_both_mmad_types():
    assert {r["mmad_type"] for r in MMAD_ROUTES} == {"NORMAL", "MX"}
    for route in MMAD_ROUTES:
        assert route["c_engine"] == "L0C"
        assert route["a_engine"] == "L0A"
        assert route["b_engine"] == "L0B"
        assert set(route["bias_engines"]) == {"L0C", "BIAS"}
        assert route["dtypes"]


# -- the facts the old hand-written host table got wrong -----------------------


def test_gm2l1_nd_family_requires_the_same_spelling():
    layouts = set(_route("CopyGM2L1")["layouts"])
    assert {("ND", "ND"), ("ND_EXT", "ND_EXT")} <= layouts
    # The devkit's CopyGM2L1Routing has no ND<-DN or ND<-ND_EXT specialization.
    for bad in (("ND", "DN"), ("ND", "ND_EXT"), ("DN", "DN"), ("ND_EXT", "ND")):
        assert bad not in layouts, bad


def test_gm2l1_scale_destinations_only_take_scale_sources():
    layouts = set(_route("CopyGM2L1")["layouts"])
    assert {("ZZ", "ScaleAND"), ("ZZ", "ScaleADN"), ("ZZ", "ZZ")} <= layouts
    assert {("NN", "ScaleBND"), ("NN", "ScaleBDN"), ("NN", "NN")} <= layouts
    assert ("ZZ", "ND") not in layouts
    assert ("NN", "ND") not in layouts


def test_l12ub_has_no_zn_row():
    assert ("ZN", "ZN") not in set(_route("CopyL12UB")["layouts"])


def test_l0_scale_routes_take_only_their_fractal_pattern():
    assert set(_route("CopyL12L0ScaleA")["layouts"]) == {("ZZ", "ZZ")}
    assert set(_route("CopyL12L0ScaleB")["layouts"]) == {("NN", "NN")}


def test_vector_routes_match_the_930_layout_matrix():
    # CANN 9.3.0 widened all four Vector routes to the same six (dst, src) pairs:
    # the _EXT ND / DN spellings, the plain ND / DN spellings 9.2.0 did not route,
    # plus NZ and ZN. 9.2.0 routed only the _EXT spellings, and UB2GM carried no
    # ZN row while the other three did, so this set is the 9.3.0 transcription.
    expected = {
        ("ND_EXT", "ND_EXT"),
        ("ND", "ND"),
        ("DN_EXT", "DN_EXT"),
        ("DN", "DN"),
        ("NZ", "NZ"),
        ("ZN", "ZN"),
    }
    for tag in ("CopyGM2UB", "CopyUB2L1", "CopyUB2GM", "CopyUB2UB"):
        assert set(_route(tag)["layouts"]) == expected, tag


def test_vector_routes_omit_one_dim_until_the_pattern_case_exists():
    # Upstream also routes (one_dim, one_dim) on all four Vector routes, but a
    # route row may not name a pattern Te_LayoutPattern cannot spell. See the
    # Vector copies section of TeRoutes.td; adding the OneDim case is its own
    # slice.
    for tag in ("CopyGM2UB", "CopyUB2L1", "CopyUB2GM", "CopyUB2UB"):
        assert ("OneDim", "OneDim") not in set(_route(tag)["layouts"]), tag


def test_rank_one_copy_reaches_gm2ub_through_the_nd_row():
    """Rank-1 reaches a Vector route through `(ND, ND)`, not through a OneDim row.

    The rows are absent (the test above) and rank-1 still routes, because te
    classifies a *traced* rank-1 dense layout as `ND`, which the 9.3.0
    retranscription added to every Vector route. The re-audit in next_work.md
    item 22 records what that means for the item: transcribing
    `(one_dim, one_dim)` would reclassify rank-1 rather than add reach. This
    pins the classification, so a change that moves rank-1 onto a OneDim row
    has to come here and say so.
    """
    import asc
    from asc.experimental.te._te_trace import trace_te_module
    from asc.language.core.dtype import float32

    seen = {}

    def kernel(gm_src: asc.GlobalAddress, gm_dst: asc.GlobalAddress):
        src = te.make_tensor(te.make_mem_ptr(gm_src), te.make_layout((64, ), stride=(1, )))
        dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype="f32", offset=0),
                             te.make_layout((64, ), stride=(1, )))
        seen["src"] = _routes._named_pattern(src)
        seen["dst"] = _routes._named_pattern(dst)
        seen["route"] = _routes.infer_copy_operation(dst, src)

    trace = trace_te_module(kernel, [float32, float32], func_name="rank_one_copy")
    try:
        trace.finalize()
    finally:
        trace.close()

    assert seen == {"src": "ND", "dst": "ND", "route":
                    "CopyGM2UB"}, ("rank-1 no longer classifies as ND on both sides; revisit next_work.md item 22")


def test_ub2ub_matches_the_gm2ub_layout_matrix():
    assert set(_route("CopyUB2UB")["layouts"]) == set(_route("CopyGM2UB")["layouts"])


def test_fixpipe_admits_the_devkit_cast_set_only():
    for tag in ("CopyL0C2GM", "CopyL0C2UB", "CopyL0C2L1"):
        dtypes = set(_route(tag)["dtypes"])
        assert dtypes == {("f32", "f32"), ("i32", "i32"), ("f16", "f32"), ("bf16", "f32")}
        # The wider set is reachable only through a quant operand.
        assert ("i8", "f32") in set(_route(tag)["quant_dtypes"])


def test_l0c_pattern_is_accepted_alongside_nz_on_the_fixpipe_source():
    # LayoutPattern::L0C is this dialect's spelling of the accumulator's
    # NZLayoutPtn, so both must route.
    layouts = set(_route("CopyL0C2GM")["layouts"])
    assert {("ND", "L0C"), ("ND", "NZ")} <= layouts


def test_l0c2l1_admits_only_the_devkit_nz_route():
    # The dialect's L0C spelling renders as NZLayoutPtn in AscendC.
    assert set(_route("CopyL0C2L1")["layouts"]) == {("NZ", "NZ"), ("NZ", "L0C")}


def test_datacopy_routes_default_to_matching_element_types():
    # An empty dtype list means "dst must equal src"; only the routes the devkit
    # gives an explicit table carry one.
    explicit = {r["cpp_class"] for r in COPY_ROUTES if r["dtypes"]}
    assert explicit == {
        "CopyL12BT", "CopyL12FB", "CopyL0C2GM", "CopyL0C2L1", "CopyL0C2UB", "CopyL12L0ScaleA", "CopyL12L0ScaleB"
    }


def test_l12bt_is_the_one_widening_datacopy_route():
    assert set(_route("CopyL12BT")["dtypes"]) == {("f32", "bf16"), ("f32", "f16"), ("f32", "f32"), ("i32", "i32")}


# -- the derived host lookups --------------------------------------------------


def test_arch_maps_round_trip_through_the_table():
    for route in COPY_ROUTES:
        assert _arch.arch_to_cpp(route["arch"]) == route["cpp_class"]
        assert _arch.op_class_to_arch(route["cpp_class"]) == route["arch"]
    assert _arch.op_class_to_arch("MmadOperation") == "MmadOperation"


def test_trait_kind_for_arch_matches_the_table():
    for route in COPY_ROUTES:
        assert _routes.trait_kind_for_arch(route["arch"]) == route["trait_kind"]
    assert _routes.trait_kind_for_arch("NotAnArch") is None


def test_every_public_copy_tag_has_a_route():
    tags = [name for name in te.__all__ if name.startswith("Copy") and name not in {"CopyAtom", "CopyTraits"}]
    covered = {route["cpp_class"] for route in COPY_ROUTES}
    assert set(tags) == covered


def test_l0c2l1_engine_pair_has_route():
    assert _routes._ENGINE_ROUTES[("L1", "L0C")] == ("CopyL0C2L1", )


def test_ub2ub_engine_pair_has_route():
    assert _routes._ENGINE_ROUTES[("UB", "UB")] == ("CopyUB2UB", )


def test_host_copy_check_rejects_a_layout_the_table_omits():
    gm = te.make_tensor(te.make_gm_mem_ptr("gm", "half"), te.make_nd_layout(16, 16))
    zz = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_zz_layout(16, 16, dtype="half"))
    atom = te.make_copy(te.CopyGM2L1())
    with pytest.raises(te.UnsupportedFeatureError, match="does not admit layout"):
        _routes.check_copy_route(atom, zz, gm)
