/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/Utils/LayoutAlgebra.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::te;

namespace {

//===----------------------------------------------------------------------===//
// IntTuple: a leaf is an int64 value; a node is a list of children. Mirrors the
// oracle's "leaf == int, mode == tuple" representation.
//===----------------------------------------------------------------------===//

struct IT {
    bool isLeaf = true;
    int64_t value = 0;
    // std::vector (not SmallVector) so a node can hold children of its own
    // (incomplete-at-definition) type without needing inline storage sizing.
    std::vector<IT> sub;

    static IT leaf(int64_t v)
    {
        IT t;
        t.isLeaf = true;
        t.value = v;
        return t;
    }
    static IT node(llvm::ArrayRef<IT> cs)
    {
        IT t;
        t.isLeaf = false;
        t.sub.assign(cs.begin(), cs.end());
        return t;
    }
};

// A layout = (shape, stride) sharing the same nesting profile.
struct LP {
    IT shape;
    IT stride;
};

//===----------------------------------------------------------------------===//
// Attribute <-> IT conversion.
//===----------------------------------------------------------------------===//

IT fromAttr(IntTupleAttr a)
{
    Attribute v = a.getValue();
    if (auto i = dyn_cast<IntAttr>(v))
        return IT::leaf(i.getValue());
    auto arr = cast<ArrayAttr>(v);
    llvm::SmallVector<IT, 4> cs;
    for (Attribute e : arr)
        cs.push_back(fromAttr(cast<IntTupleAttr>(e)));
    return IT::node(cs);
}

// te int_tuple leaves are int32 (matching AscendC); guard the int64 -> int32 narrowing so a
// value that overflows int32 fails loudly instead of silently wrapping.
int32_t toInt32Checked(int64_t v)
{
    if (v > std::numeric_limits<int32_t>::max() || v < std::numeric_limits<int32_t>::min())
        llvm::report_fatal_error("te layout int_tuple leaf overflows int32");
    return static_cast<int32_t>(v);
}

IntTupleAttr toAttr(MLIRContext* ctx, const IT& t)
{
    if (t.isLeaf)
        return IntTupleAttr::get(ctx, IntAttr::getStatic(ctx, toInt32Checked(t.value)));
    llvm::SmallVector<Attribute, 4> cs;
    for (const IT& c : t.sub)
        cs.push_back(toAttr(ctx, c));
    return IntTupleAttr::get(ctx, ArrayAttr::get(ctx, cs));
}

//===----------------------------------------------------------------------===//
// IntTuple primitives.
//===----------------------------------------------------------------------===//

void flatten(const IT& t, llvm::SmallVectorImpl<int64_t>& out)
{
    if (t.isLeaf) {
        out.push_back(t.value);
        return;
    }
    for (const IT& c : t.sub)
        flatten(c, out);
}

int64_t productOf(const IT& shape)
{
    llvm::SmallVector<int64_t, 8> fs;
    flatten(shape, fs);
    int64_t p = 1;
    for (int64_t s : fs)
        p *= s;
    return p;
}

int64_t cosizeOf(const IT& shape, const IT& stride)
{
    llvm::SmallVector<int64_t, 8> fs, fd;
    flatten(shape, fs);
    flatten(stride, fd);
    int64_t c = 1;
    for (size_t i = 0; i < fs.size(); ++i)
        c += (fs[i] - 1) * fd[i];
    return c;
}

int64_t ceilDiv(int64_t a, int64_t b)
{
    // A zero-extent (shape-0) layout mode reaches here as a zero divisor; fail with a clear
    // message instead of an integer division-by-zero SIGFPE that crashes the translator.
    if (b == 0)
        llvm::report_fatal_error("te layout algebra: division by zero (zero-extent layout mode)");
    return (a + b - 1) / b;
}

IT leavesNode(llvm::ArrayRef<int64_t> vals)
{
    llvm::SmallVector<IT, 8> cs;
    for (int64_t v : vals)
        cs.push_back(IT::leaf(v));
    return IT::node(cs);
}

//===----------------------------------------------------------------------===//
// canonicalize (oracle canonicalize / LayoutUtils.h:canonicalizeStridePair):
// shape-1 modes get stride 0; single-element nodes unwrap.
//===----------------------------------------------------------------------===//

LP canonicalize(const IT& shape, const IT& stride)
{
    if (shape.isLeaf) {
        if (shape.value == 1)
            return {IT::leaf(1), IT::leaf(0)};
        return {shape, stride};
    }
    if (shape.sub.size() == 1)
        return canonicalize(shape.sub[0], stride.sub[0]);
    llvm::SmallVector<IT, 4> rs, rd;
    for (size_t i = 0; i < shape.sub.size(); ++i) {
        LP c = canonicalize(shape.sub[i], stride.sub[i]);
        rs.push_back(c.shape);
        rd.push_back(c.stride);
    }
    return {IT::node(rs), IT::node(rd)};
}

LP canonicalizeList(llvm::ArrayRef<int64_t> s, llvm::ArrayRef<int64_t> d)
{
    return canonicalize(leavesNode(s), leavesNode(d));
}

//===----------------------------------------------------------------------===//
// coalesce (oracle coalesce / LayoutUtils.h:coalesceImpl), inner-first.
//===----------------------------------------------------------------------===//

LP coalesce(const IT& shape, const IT& stride)
{
    llvm::SmallVector<int64_t, 8> fs, fd;
    flatten(shape, fs);
    flatten(stride, fd);
    size_t n = fs.size();
    if (n == 0)
        return {IT::leaf(1), IT::leaf(0)};
    int64_t currS = fs[n - 1], currD = fd[n - 1];

    if (n == 1) {
        if (currS == 1)
            return {IT::leaf(1), IT::leaf(0)};
        return {IT::leaf(currS), IT::leaf(currD)};
    }

    llvm::SmallVector<int64_t, 8> resS, resD;
    for (int i = static_cast<int>(n) - 2; i >= 0; --i) {
        int64_t ns = fs[i], nd = fd[i];
        if (ns == 1)
            continue;
        if (currS == 1) {
            currS = ns;
            currD = nd;
            continue;
        }
        bool merged = false;
        if (ns * nd == currD) {
            currS = ns * currS;
            currD = nd;
            merged = true;
        }
        if (!merged) {
            resS.push_back(currS);
            resD.push_back(currD);
            currS = ns;
            currD = nd;
        }
    }

    if (resS.empty()) {
        if (currS == 1)
            return {IT::leaf(1), IT::leaf(0)};
        return {IT::leaf(currS), IT::leaf(currD)};
    }
    resS.push_back(currS);
    resD.push_back(currD);
    std::reverse(resS.begin(), resS.end());
    std::reverse(resD.begin(), resD.end());
    return {leavesNode(resS), leavesNode(resD)};
}

//===----------------------------------------------------------------------===//
// composition (oracle composition_impl / composition).
//===----------------------------------------------------------------------===//

// ls/ld are the (coalesced) outer; they are a leaf or a flat node of leaves.
LP compositionImpl(const IT& ls, const IT& ld, const IT& rs, const IT& rd)
{
    if (!rs.isLeaf) {
        llvm::SmallVector<IT, 4> outS, outD;
        for (size_t i = 0; i < rs.sub.size(); ++i) {
            LP e = compositionImpl(ls, ld, rs.sub[i], rd.sub[i]);
            outS.push_back(e.shape);
            outD.push_back(e.stride);
        }
        return {IT::node(outS), IT::node(outD)};
    }

    int64_t rsV = rs.value, rdV = rd.value;
    if (rdV == 0)
        return {IT::leaf(rsV), IT::leaf(rdV)};
    if (ls.isLeaf)
        return canonicalize(IT::leaf(rsV), IT::leaf(ld.value * rdV));

    int64_t restShape = rsV, restStride = rdV;
    llvm::SmallVector<int64_t, 4> resultShape, resultStride;
    int64_t resultCount = 0;
    int64_t lastShape = rsV, lastStride = rdV;
    size_t R = ls.sub.size();
    for (size_t i = 0; i + 1 < R; ++i) {
        int64_t currShape = ls.sub[i].value, currStride = ld.sub[i].value;
        int64_t nextShape = ceilDiv(currShape, restStride);
        int64_t nextStride = ceilDiv(restStride, currShape);
        if (nextShape == 1 || restShape == 1) {
            restStride = nextStride;
            continue;
        }
        int64_t newShape = std::min(nextShape, restShape);
        int64_t newStride = restStride * currStride;
        lastShape = newShape;
        lastStride = newStride;
        resultShape.push_back(lastShape);
        resultStride.push_back(lastStride);
        restShape = restShape / newShape;
        restStride = nextStride;
        resultCount++;
    }

    int64_t lhsLastStride = ld.sub[R - 1].value;
    if (resultCount == 0)
        return canonicalize(IT::leaf(restShape), IT::leaf(restStride * lhsLastStride));
    if (restShape == 1) {
        if (resultCount == 1)
            return canonicalize(IT::leaf(lastShape), IT::leaf(lastStride));
        return canonicalizeList(resultShape, resultStride);
    }
    resultShape.push_back(restShape);
    resultStride.push_back(restStride * lhsLastStride);
    return canonicalizeList(resultShape, resultStride);
}

LP compositionLP(const LP& outer, const LP& inner)
{
    LP c = coalesce(outer.shape, outer.stride);
    LP r = compositionImpl(c.shape, c.stride, inner.shape, inner.stride);
    return canonicalize(r.shape, r.stride);
}

//===----------------------------------------------------------------------===//
// complement (oracle complement_impl / complement).
//===----------------------------------------------------------------------===//

LP filterZeroShape(const IT& shape, const IT& stride)
{
    llvm::SmallVector<int64_t, 8> fs, fd;
    flatten(shape, fs);
    flatten(stride, fd);
    llvm::SmallVector<int64_t, 8> ks, kd;
    for (size_t i = 0; i < fs.size(); ++i)
        if (fd[i] != 0) {
            ks.push_back(fs[i]);
            kd.push_back(fd[i]);
        }
    if (ks.empty())
        return {IT::leaf(1), IT::leaf(0)};
    if (ks.size() == 1)
        return {IT::leaf(ks[0]), IT::leaf(kd[0])};
    return {leavesNode(ks), leavesNode(kd)};
}

LP complementImpl(const IT& fsIT, const IT& fdIT, int64_t codomain)
{
    llvm::SmallVector<int64_t, 8> flatS, flatD;
    flatten(fsIT, flatS);
    flatten(fdIT, flatD);
    size_t R = flatD.size();

    if (R == 1 && flatD[0] == 0)
        return {IT::leaf(codomain), IT::leaf(1)};

    llvm::SmallVector<std::pair<int64_t, int64_t>, 8> modes; // (shape, stride)
    for (size_t i = 0; i < R; ++i)
        modes.push_back({flatS[i], flatD[i]});
    std::stable_sort(
        modes.begin(), modes.end(),
        [](const std::pair<int64_t, int64_t>& a, const std::pair<int64_t, int64_t>& b) { return a.second < b.second; });

    int64_t lastStride = 1;
    llvm::SmallVector<int64_t, 8> resultShape, resultStride;
    resultStride.push_back(1);
    for (size_t i = 0; i + 1 < R; ++i) {
        int64_t minStride = modes[i].second;
        // lastStride becomes 0 when a prior mode has a zero shape; guard the raw division so a
        // zero-extent layout fails clearly instead of via a division-by-zero SIGFPE.
        if (lastStride == 0)
            llvm::report_fatal_error("te layout algebra: zero-stride mode in complement");
        int64_t newShape = minStride / lastStride;
        int64_t newStride = minStride * modes[i].first;
        resultShape.push_back(newShape);
        resultStride.push_back(newStride);
        lastStride = newStride;
    }

    std::pair<int64_t, int64_t> lastMode = modes[R - 1];
    resultShape.push_back(lastMode.second / lastStride);
    int64_t newStrideForRest = lastMode.second * lastMode.first;
    resultShape.push_back(ceilDiv(codomain, newStrideForRest));
    resultStride.push_back(newStrideForRest);
    return coalesce(leavesNode(resultShape), leavesNode(resultStride));
}

LP complementLP(const LP& layout, int64_t codomain)
{
    // layoutComplement: drop stride-0 leaves, then coalesce. filterZeroShape returns the shape
    // and stride filtered in lockstep, so coalesce must consume the *filtered* stride too --
    // pairing the filtered shape with the original (unfiltered) stride mis-aligns leaves.
    LP fz = filterZeroShape(layout.shape, layout.stride);
    LP c = coalesce(fz.shape, fz.stride);
    return complementImpl(c.shape, c.stride, codomain);
}

//===----------------------------------------------------------------------===//
// logical_divide (oracle _leaf_divide / logical_divide_bymode).
//===----------------------------------------------------------------------===//

LP leafDivide(const LP& sub, int64_t tile)
{
    int64_t size = productOf(sub.shape);
    LP divisor{IT::leaf(tile), IT::leaf(1)};
    LP comp = complementLP(divisor, size); // leaf pair (shape, stride)
    IT rs = IT::node({IT::leaf(tile), comp.shape});
    IT rd = IT::node({IT::leaf(1), comp.stride});
    return compositionLP(sub, {rs, rd});
}

void topModes(const IT& shape, const IT& stride, llvm::SmallVectorImpl<LP>& modes)
{
    if (shape.isLeaf) {
        modes.push_back({shape, stride});
        return;
    }
    for (size_t i = 0; i < shape.sub.size(); ++i)
        modes.push_back({shape.sub[i], stride.sub[i]});
}

LP logicalDivideLP(const LP& layout, const LP& divisor)
{
    llvm::SmallVector<LP, 4> layModes;
    topModes(layout.shape, layout.stride, layModes);

    llvm::SmallVector<int64_t, 4> tiles;
    {
        llvm::SmallVector<LP, 4> divModes;
        topModes(divisor.shape, divisor.stride, divModes);
        for (const LP& m : divModes)
            tiles.push_back(productOf(m.shape));
    }

    llvm::SmallVector<IT, 4> outS, outD;
    for (size_t i = 0; i < layModes.size(); ++i) {
        if (i < tiles.size()) {
            LP r = leafDivide(layModes[i], tiles[i]);
            outS.push_back(r.shape);
            outD.push_back(r.stride);
        } else {
            outS.push_back(layModes[i].shape);
            outD.push_back(layModes[i].stride);
        }
    }
    return {IT::node(outS), IT::node(outD)};
}

//===----------------------------------------------------------------------===//
// product (oracle logical_product / blocked_product).
//===----------------------------------------------------------------------===//

LP logicalProductLP(const LP& block, const LP& grid)
{
    int64_t codomain = productOf(block.shape) * cosizeOf(grid.shape, grid.stride);
    LP comp = complementLP(block, codomain);
    LP composed = compositionLP(comp, grid);
    IT retS = IT::node({block.shape, composed.shape});
    IT retD = IT::node({block.stride, composed.stride});
    return canonicalize(retS, retD);
}

// intTupleZip of two equal-length nodes -> node of (a_i, b_i) pairs.
IT zip2(const IT& a, const IT& b)
{
    auto children = [](const IT& t) -> std::vector<IT> {
        if (t.isLeaf)
            return {t};
        return t.sub;
    };
    std::vector<IT> ca = children(a), cb = children(b);
    // intTupleZip requires the two mode lists to be the same length (oracle _zip2 asserts this);
    // silently truncating to the shorter would drop modes from a malformed blocked_product.
    if (ca.size() != cb.size())
        llvm::report_fatal_error("te blocked_product zip2: mismatched mode-list lengths");
    llvm::SmallVector<IT, 4> out;
    for (size_t i = 0; i < ca.size(); ++i)
        out.push_back(IT::node({ca[i], cb[i]}));
    return IT::node(out);
}

LP blockedProductLP(const LP& block, const LP& grid)
{
    LP lp = logicalProductLP(block, grid);
    IT outShape = zip2(lp.shape.sub[0], lp.shape.sub[1]);
    IT outStride = zip2(lp.stride.sub[0], lp.stride.sub[1]);
    return {outShape, outStride};
}

//===----------------------------------------------------------------------===//
// LayoutAttr <-> LP bridges.
//===----------------------------------------------------------------------===//

LP fromLayout(LayoutAttr l) { return {fromAttr(l.getShape()), fromAttr(l.getStride())}; }

LayoutAttr buildResult(MLIRContext* ctx, const LP& lp, LayoutTraitAttr trait)
{
    LayoutPatternAttr pattern = LayoutPatternAttr::get(ctx, LayoutPattern::ND);
    LayoutTraitAttr t = trait ? trait : LayoutTraitAttr::get(ctx, NoneType::get(ctx), /*c0=*/16);
    return LayoutAttr::get(ctx, pattern, t, toAttr(ctx, lp.shape), toAttr(ctx, lp.stride));
}

} // namespace

//===----------------------------------------------------------------------===//
// Public API.
//===----------------------------------------------------------------------===//

LayoutAttr mlir::te::layoutComposition(MLIRContext* ctx, LayoutAttr outer, LayoutAttr inner)
{
    return buildResult(ctx, compositionLP(fromLayout(outer), fromLayout(inner)), outer.getTrait());
}

LayoutAttr mlir::te::layoutCoalesce(MLIRContext* ctx, LayoutAttr layout)
{
    LP lp = fromLayout(layout);
    return buildResult(ctx, coalesce(lp.shape, lp.stride), layout.getTrait());
}

LayoutAttr mlir::te::layoutComplement(MLIRContext* ctx, LayoutAttr layout, std::optional<int64_t> codomain)
{
    LP lp = fromLayout(layout);
    int64_t cod = codomain ? *codomain : cosizeOf(lp.shape, lp.stride);
    return buildResult(ctx, complementLP(lp, cod), layout.getTrait());
}

LayoutAttr mlir::te::layoutLogicalDivide(MLIRContext* ctx, LayoutAttr layout, LayoutAttr divisor)
{
    return buildResult(ctx, logicalDivideLP(fromLayout(layout), fromLayout(divisor)), layout.getTrait());
}

LayoutAttr mlir::te::layoutBlockedProduct(MLIRContext* ctx, LayoutAttr block, LayoutAttr grid)
{
    return buildResult(ctx, blockedProductLP(fromLayout(block), fromLayout(grid)), block.getTrait());
}

//===----------------------------------------------------------------------===//
// classifyFractalPattern.
//===----------------------------------------------------------------------===//

std::optional<LayoutPattern> mlir::te::classifyFractalPattern(LayoutAttr layout)
{
    IT shape = fromAttr(layout.getShape());
    IT stride = fromAttr(layout.getStride());

    auto is2x2 = [](const IT& t) -> bool {
        if (t.isLeaf || t.sub.size() != 2)
            return false;
        for (const IT& m : t.sub) {
            if (m.isLeaf || m.sub.size() != 2)
                return false;
            for (const IT& x : m.sub)
                if (!x.isLeaf)
                    return false;
        }
        return true;
    };
    if (!is2x2(shape) || !is2x2(stride))
        return std::nullopt;

    int64_t s00 = shape.sub[0].sub[0].value, s01 = shape.sub[0].sub[1].value;
    int64_t s10 = shape.sub[1].sub[0].value, s11 = shape.sub[1].sub[1].value;
    int64_t d00 = stride.sub[0].sub[0].value, d01 = stride.sub[0].sub[1].value;
    int64_t d10 = stride.sub[1].sub[0].value, d11 = stride.sub[1].sub[1].value;

    constexpr int64_t F = 16; // FRACTAL_FIXED

    // NZ / L0C / ZZ all share the shape anchor ((16,*),(c0,*)) with stride ((c0,?),(1,?)). They
    // differ only in WHICH stride is the fixed fractal-internal c0*16: NZ/L0C pin d01==c0*16 (and
    // d11 carries the align(m,16)-dependent outer stride), while ZZ pins d11==c0*16 (and d01
    // carries the align(n,c0)-dependent outer stride). For a tiny layout both can equal c0*16
    // (genuinely ambiguous); NZ is tried first so the ambiguous case stays NZ, and ZZ is only
    // claimed when it is clearly NOT NZ (d01 != c0*16).
    if (s00 == F) {
        int64_t c0 = s10;
        if (c0 > 0 && d00 == c0 && d10 == 1 && (s01 == 1 || d01 == F * c0)) {
            LayoutTraitAttr tr = layout.getTrait();
            bool noDtype = tr && (!tr.getDtype() || isa<NoneType>(tr.getDtype()));
            if (c0 == F && noDtype && tr.getC0() == F)
                return LayoutPattern::L0C;
            return LayoutPattern::NZ;
        }
        if (c0 > 0 && d00 == c0 && d10 == 1 && d11 == F * c0 && d01 != F * c0)
            return LayoutPattern::ZZ;
    }

    // ZN / NN both share the shape anchor ((c0,*),(16,*)) with stride ((1,?),(c0,?)): ZN pins
    // d11==c0*16, NN (MX fp8, c0 pinned to 2) pins d01==c0*16 with d11 carrying the raw-m outer
    // stride. ZN is tried first (ambiguous-tiny stays ZN); NN is only claimed when clearly not ZN.
    if (s10 == F) {
        int64_t c0 = s00;
        if (c0 > 0 && d00 == 1 && d10 == c0 && (s11 == 1 || d11 == F * c0))
            return LayoutPattern::ZN;
        if (c0 == 2 && d00 == 1 && d10 == c0 && d01 == F * c0 && d11 != F * c0)
            return LayoutPattern::NN;
    }

    return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Scalar helpers.
//===----------------------------------------------------------------------===//

int64_t mlir::te::layoutSize(LayoutAttr layout) { return productOf(fromAttr(layout.getShape())); }

int64_t mlir::te::layoutCosize(LayoutAttr layout)
{
    return cosizeOf(fromAttr(layout.getShape()), fromAttr(layout.getStride()));
}

void mlir::te::layoutTopModeSizes(LayoutAttr layout, llvm::SmallVectorImpl<int64_t>& sizes)
{
    IT shape = fromAttr(layout.getShape());
    if (shape.isLeaf) {
        sizes.push_back(shape.value);
        return;
    }
    for (const IT& m : shape.sub)
        sizes.push_back(productOf(m));
}
