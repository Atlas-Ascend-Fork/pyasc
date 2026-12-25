/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_OPS_TD
#define TE_OPS_TD

include "Base.td"
include "Attributes.td"
include "Types.td"

include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Te_Op<string mnemonic, list<Trait> traits = []>
    : Op<Te_Dialect, mnemonic, traits> {
  let cppNamespace = "::mlir::te";
  let assemblyFormat = "`(` operands `)` attr-dict `:` functional-type(operands, results)";
}

class Te_InferOp<string mnemonic, list<Trait> traits = []>
    : Te_Op<mnemonic, !listconcat([Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>], traits)>;

class Te_InferActionOp<string mnemonic, list<Trait> traits = []>
    : Te_Op<mnemonic, !listconcat([DeclareOpInterfaceMethods<InferTypeOpInterface>], traits)>;

// Tile dataflow. Ranked tensor values describe one window, never an
// allocation of the complete intermediate. Scheduling is independent of names.
def Te_TileInputOp : Te_Op<"tile_input"> {
  let arguments = (ins Arg<AnyMemRef, "global source", [MemRead]>:$source, BoolAttr:$shared);
  let results = (outs AnyRankedTensor:$result);
}

def Te_TileContractOp : Te_Op<"tile_contract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs, BoolAttr:$transpose_rhs);
  let results = (outs AnyRankedTensor:$result);
}

def Te_TileScaleOp : Te_Op<"tile_scale", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input, F32Attr:$scale);
  let results = (outs AnyRankedTensor:$result);
}

class Te_TileUnary<string mnemonic> : Te_Op<mnemonic, [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
}

def Te_TileCausalOp : Te_TileUnary<"tile_causal">;
def Te_TileSoftmaxOp : Te_TileUnary<"tile_softmax">;
def Te_TileSiluOp : Te_TileUnary<"tile_silu">;
def Te_TileDivideOp : Te_TileUnary<"tile_divide_by_length">;

def Te_PipelineStoreOp : Te_Op<"pipeline_store"> {
  let arguments = (ins Arg<AnyMemRef, "global destination", [MemWrite]>:$dst,
                       AnyRankedTensor:$input, I32:$pages, I32:$groups,
                       I32:$cube_lag, I32:$vector_lag);
}

//===----------------------------------------------------------------------===//
// Constructors (spec section 4.4)
//===----------------------------------------------------------------------===//

def Te_MakeShapeOp : Te_InferOp<"make_shape"> {
  let summary = "Build an int_tuple shape (static attr or dynamic operands)";
  let arguments = (ins Variadic<I32>:$dims, OptionalAttr<Te_IntTupleAttr>:$static_value);
  let results = (outs Te_IntTupleType:$result);
}

def Te_MakeStrideOp : Te_InferOp<"make_stride"> {
  let summary = "Build an int_tuple stride (static attr or dynamic operands)";
  let arguments = (ins Variadic<I32>:$dims, OptionalAttr<Te_IntTupleAttr>:$static_value);
  let results = (outs Te_IntTupleType:$result);
}

def Te_MakeCoordOp : Te_InferOp<"make_coord"> {
  let summary = "Build an int_tuple coord (static attr or dynamic operands)";
  let arguments = (ins Variadic<I32>:$dims, OptionalAttr<Te_IntTupleAttr>:$static_value);
  let results = (outs Te_IntTupleType:$result);
}

def Te_MakeLayoutOp : Te_InferOp<"make_layout"> {
  let summary = "Build a layout from shape/stride tuples plus optional pattern/trait";
  let arguments = (ins Te_IntTupleType:$shape, Te_IntTupleType:$stride,
                       OptionalAttr<Te_LayoutPatternAttr>:$pattern,
                       OptionalAttr<Te_LayoutTraitAttr>:$trait);
  let results = (outs Te_LayoutType:$result);
}

def Te_MakeFrameLayoutOp : Te_InferOp<"make_frame_layout"> {
  let summary = "Build a fractal frame layout from dynamic dims plus pattern/trait";
  let arguments = (ins Variadic<I32>:$dims,
                       OptionalAttr<Te_LayoutPatternAttr>:$pattern,
                       OptionalAttr<Te_LayoutTraitAttr>:$trait);
  let results = (outs Te_LayoutType:$result);
}

def Te_MakePointerOp : Te_InferOp<"make_pointer"> {
  let summary = "Build a typed pointer with explicit engine and element type";
  let arguments = (ins Variadic<AnyType>:$args, Te_AddressSpaceAttr:$engine,
                       TypeAttr:$elem_type);
  let results = (outs Te_PointerType:$result);
}

def Te_MakeLocalPointerOp : Te_InferOp<"make_local_pointer"> {
  let summary = "Build a typed local pointer with explicit engine and element type";
  let arguments = (ins Variadic<AnyType>:$args, Te_AddressSpaceAttr:$engine,
                       TypeAttr:$elem_type);
  let results = (outs Te_PointerType:$result);
}

def Te_MakeTensorOp : Te_InferOp<"make_tensor"> {
  let summary = "Build a tensor from a pointer and a layout";
  let arguments = (ins Te_PointerType:$ptr, Te_LayoutType:$layout);
  let results = (outs Te_TensorType:$result);
  let hasVerifier = 1;
}

def Te_SliceOp : Te_InferOp<"slice"> {
  let summary = "Slice a tensor along a coordinate with a first-class shape";
  let arguments = (ins Te_TensorType:$src, Variadic<I32>:$coord,
                       Te_IntTupleType:$shape,
                       OptionalAttr<Te_IntTupleAttr>:$static_coord);
  let results = (outs Te_TensorType:$result);
}

def Te_MakeSingleBatchSubTensorOp : Te_InferOp<"make_single_batch_sub_tensor"> {
  let summary = "Extract a single-batch sub-tensor view";
  let arguments = (ins Te_TensorType:$src, Variadic<I32>:$batch);
  let results = (outs Te_TensorType:$result);
}

def Te_GetOp : Te_Op<"get", [Pure]> {
  let summary = "Extract a sub int_tuple or a scalar from an int_tuple";
  let arguments = (ins Te_IntTupleType:$tuple, DenseI32ArrayAttr:$indices);
  let results = (outs AnyTypeOf<[Te_IntTupleType, I32]>:$result);
}

def Te_SizeOp : Te_InferOp<"size"> {
  let summary = "Return the logical product of a shape, layout, or tensor";
  let arguments = (ins AnyTypeOf<[Te_IntTupleType, Te_LayoutType, Te_TensorType]>:$input);
  let results = (outs I32:$result);
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Atoms (spec section 4.4)
//===----------------------------------------------------------------------===//

def Te_MakeCopyOp : Te_InferOp<"make_copy"> {
  let summary = "Build a copy atom from an arch op tag and a copy trait";
  let arguments = (ins Te_CopyArchAttr:$arch, Te_CopyTraitAttr:$trait);
  let results = (outs Te_CopyAtomType:$result);
  // The (arch, trait kind) pair must name a row in TeRoutes.td. Rejecting here
  // means te.copy never sees an atom the lowering has no helper for.
  let hasVerifier = 1;
}

def Te_MakeMmadOp : Te_InferOp<"make_mmad"> {
  let summary = "Build an mma atom from an mmad trait";
  let arguments = (ins Te_MmadTraitAttr:$trait);
  let results = (outs Te_MmaAtomType:$result);
}

def Te_MakeMmadParamsOp : Te_Op<"make_mmad_params", [Pure]> {
  let summary = "Build native static or runtime matrix dimensions and accumulator controls";
  let arguments = (ins Variadic<I32>:$args, OptionalAttr<Te_MmadParamsAttr>:$params);
  let results = (outs Te_MmadParamsType:$result);
  let hasVerifier = 1;
}

def Te_MakeFixpipeParamsOp : Te_Op<"make_fixpipe_params", [Pure]> {
  let summary = "Build a static fixpipe params value";
  let arguments = (ins Variadic<I32>:$args, OptionalAttr<Te_FixpipeParamsAttr>:$params);
  let results = (outs Te_FixpipeParamsType:$result);
}

def Te_MakeGmToUbParamsOp : Te_Op<"make_gm_to_ub_params", [Pure]> {
  let summary = "Build a static GM-to-UB copy params value";
  let arguments = (ins Variadic<I32>:$args, OptionalAttr<Te_GmToUbParamsAttr>:$params);
  let results = (outs Te_GmToUbParamsType:$result);
}

def Te_WithParamsOp : Te_InferOp<"with_params"> {
  let summary = "Attach runtime params to a copy/mma atom (result type = atom type)";
  let arguments = (ins AnyTypeOf<[Te_CopyAtomType, Te_MmaAtomType]>:$atom,
                       AnyTypeOf<[Te_MmadParamsType, Te_FixpipeParamsType, Te_GmToUbParamsType]>:$params);
  let results = (outs AnyTypeOf<[Te_CopyAtomType, Te_MmaAtomType]>:$result);
}

//===----------------------------------------------------------------------===//
// Actions (spec section 4.4)
//===----------------------------------------------------------------------===//

def Te_AddOp : Te_Op<"add"> {
  let summary = "Add dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_MulOp : Te_Op<"mul"> {
  let summary = "Multiply dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// The arithmetic set CANN 9.3.0's register layer covers, on the same contract as
// add/mul: destination-first, dense static f16/f32 UB views on a 3510 AIV.
def Te_SubOp : Te_Op<"sub"> {
  let summary = "Subtract dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_DivOp : Te_Op<"div"> {
  let summary = "Divide dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_MaxOp : Te_Op<"max"> {
  let summary = "Elementwise maximum of dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_MinOp : Te_Op<"min"> {
  let summary = "Elementwise minimum of dense UB tensors on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// Unary elementwise set. Same contract as add/mul - destination-first, dense
// static UB views on a 3510 AIV - with one operand. Each of these is a
// register-tensor expression in `experimental/arch/vector/basic_arithmetic.h`;
// the element types each one accepts are narrower than the binary set and are
// checked in Python against `impl/.../reg_utils.h`'s `supports_*_v` traits.
def Te_AbsOp : Te_Op<"abs"> {
  let summary = "Elementwise absolute value of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_NegOp : Te_Op<"neg"> {
  let summary = "Elementwise negation of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_ReluOp : Te_Op<"relu"> {
  let summary = "Elementwise ReLU of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

// Transcendental set: float math only (half / float), matching
// `supports_float_math_v` upstream.
def Te_ExpOp : Te_Op<"exp"> {
  let summary = "Elementwise exponential of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_LnOp : Te_Op<"ln"> {
  let summary = "Elementwise natural logarithm of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_LogOp : Te_Op<"log"> {
  let summary = "Elementwise base-10 logarithm (``log``) of a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_Log2Op : Te_Op<"log2"> {
  let summary = "Elementwise base-2 logarithm of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_SqrtOp : Te_Op<"sqrt"> {
  let summary = "Elementwise square root of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

// Composite set. abs_diff and fma keep one destination-first dense-UB contract
// like the binary ops; fma takes three sources. Both are register expressions in
// `experimental/arch/vector/composite_compute.h`; abs_diff is half/float only
// and fma is half/bfloat16/float (the `supports_abs_diff_v` / `supports_fma_v`
// traits), which the VF body enforces through the register call it instantiates.
def Te_AbsDiffOp : Te_Op<"abs_diff"> {
  let summary = "Elementwise absolute difference of two dense UB tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// `prelu(src, slope)` is `src` where positive and `slope * src` elsewhere. It is
// the same two-tensor shape as abs_diff, but the second operand is a per-element
// slope rather than a peer input, and its element set is `supports_float_math_v`
// (half / float), which the verifier checks.
def Te_PreluOp : Te_Op<"prelu"> {
  let summary = "Elementwise parametric ReLU of a dense UB tensor with a slope tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       Arg<Te_TensorType, "negative slope", [MemRead]>:$slope);
  let hasVerifier = 1;
}

// `leaky_relu` is prelu's scalar-slope sibling: one slope for every element
// instead of a tensor of them. A scalar is a compile-time constant here, not a
// traced value, so it rides as an attribute rather than an operand - the same
// shape `complement`'s codomain uses. It is emitted as a literal cast to the
// element type, which is what the register call's `const T&` parameter needs.
def Te_LeakyReluOp : Te_Op<"leaky_relu"> {
  let summary = "Elementwise leaky ReLU of a dense UB tensor with a scalar slope";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       F64Attr:$slope);
  let hasVerifier = 1;
}

// `axpy(dst, src, scalar)` is `dst = scalar * src + dst`: the accumulator shape
// of `mula` with `leaky_relu`'s scalar operand, so `dst` is read as well as
// written and the factor is an attribute. Its element set is `supports_axpy_v`
// (half / float).
def Te_AxpyOp : Te_Op<"axpy"> {
  let summary = "Elementwise scalar*src + dst accumulating into a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemRead, MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       F64Attr:$scale);
  let hasVerifier = 1;
}

// `iota` is the one Vector op with no source tensor: it generates a lane-index
// sequence from a scalar start, so the start and the order are both attributes
// and the destination is the only operand. Its element set is the impl's
// static_assert list (int8 / int16 / int32 / half / float) - note that it
// excludes the unsigned types the other integer ops accept.
def Te_IotaOp : Te_Op<"iota"> {
  let summary = "Fill a dense UB tensor with a lane-index sequence";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       F64Attr:$start,
                       StrAttr:$order);
  let hasVerifier = 1;
}

// `cast` is the first Vector op whose source and destination element types
// differ. It is bound for the *same-width* pairs only - the six combinations in
// `type_conversion_table.h` where both sides are 16 bits or both are 32 bits
// (half<->bfloat16, half<->int16, float<->int32). That restriction is
// load-bearing, not arbitrary: a cross-width cast maps one source register onto
// a different number of destination lanes (the devkit's own gtest sizes the two
// registers separately), which the current element-count `te.element_count`
// model cannot express. Cross-width pairs stay outstanding until that model has
// a lane ratio.
//
// The three `cast_options` fields ride as string attributes and are emitted as
// `cast_options{cast_layout::X, cast_round_mode::Y, cast_sat_mode::Z}`, the
// spelling the devkit's gtest uses for a `constexpr cast_options`.
def Te_CastOp : Te_Op<"cast"> {
  let summary = "Convert a dense UB tensor to another same-width element type";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$layout,
                       StrAttr:$round,
                       StrAttr:$sat);
  let hasVerifier = 1;
}

// `expand(cond)` turns a packed mask into per-lane prefix counts: position i
// holds the number of set mask bits before i. The result is an integer data
// tensor, so the source is the mask view and the destination is data - the
// reverse pairing of `select`.
def Te_ExpandOp : Te_Op<"expand"> {
  let summary = "Expand a packed mask into per-lane prefix counts";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "condition", [MemRead]>:$cond);
  let hasVerifier = 1;
}

// `pack` and `unpack` halve and double the element width by 16 bits at a time,
// keeping one element per element - so unlike `cast` they change no element
// count, only the width. `pack` keeps the low bits of each source element;
// `unpack` widens the low or high half of the source register. `part` selects
// which half of the source register the op reads (unpack) or writes (pack).
def Te_PackOp : Te_Op<"pack"> {
  let summary = "Narrow each dense UB element to the low half of its bits";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$part);
  let hasVerifier = 1;
}

def Te_UnpackOp : Te_Op<"unpack"> {
  let summary = "Widen each dense UB element from half-width, extending its sign or zeros";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$part);
  let hasVerifier = 1;
}

// `move(dst, src, cond)` copies the elements `cond` selects from `src` into
// `dst`, leaving the rest of `dst` untouched - which is exactly `select` with
// `dst` as its false branch. It is bound as its own name because the devkit
// spells it that way, but the destination is read as well as written.
def Te_MoveOp : Te_Op<"move"> {
  let summary = "Copy mask-selected elements of a dense UB tensor into another";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemRead, MemWrite]>:$dst,
                       Arg<Te_TensorType, "condition", [MemRead]>:$cond,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

// `fill(dst, value)` broadcasts a scalar to every lane. te already exports a
// `te.fill`, but that one is the L1/Cube-side fill; this is the register-level
// one from `arch/vector/data_padding.h`, so it takes the trailing underscore
// that `abs_` and `select_` use for the same kind of collision.
//
// Only the all-lane scalar form is bound. The devkit also has a mask-carrying
// overload and a "broadcast src's lowest element" overload; with every lane
// selected, `merge_mode` distinguishes nothing, so documenting them as
// unbound is honest rather than hiding a partial contract.
def Te_RegFillOp : Te_Op<"fill_"> {
  let summary = "Broadcast a scalar into every lane of a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       F64Attr:$value);
  let hasVerifier = 1;
}

// `compress` keeps the mask-selected lanes and packs them into the low lanes in
// their original order, zero-filling the rest. The result is still one register
// wide, so the destination keeps the source's shape - only the positions move.
def Te_CompressOp : Te_Op<"compress"> {
  let summary = "Compact mask-selected elements into the low lanes of a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "condition", [MemRead]>:$cond,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}
// `move_mask(src, offset)` extracts one data block of a register and expands it
// into a mask. A block is 8 bytes for a uint32 source and 16 for uint16, so the
// offset runs over 32 or 16 blocks respectively. Each selected bit occupies one
// nibble of the resulting mask rather than one bit: a measured sweep puts source
// bit k at nibble k % 8 of word k / 8, set to 0xF. `move_mask` is therefore the
// inverse of `compress`, which reads one element per nibble.
def Te_MoveMaskOp : Te_Op<"move_mask"> {
  let summary = "Extract one data block of a register into a packed mask";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       I32Attr:$offset);
  let hasVerifier = 1;
}
def Te_HistogramsOp : Te_Op<"histograms"> {
  let summary = "Accumulate a bin histogram of a uint8 tensor into a uint16 tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemRead, MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$half,
                       StrAttr:$mode);
  let hasVerifier = 1;
}

// The carry pair is the one arithmetic op with two results of different kinds:
// the sum (or difference) is a data register and the carry (or borrow) is a
// mask register, so the destination is a data view plus the packed uint32 view
// a mask takes. `supports_carry_v` is int32/uint32 only.
def Te_AddCarryOp : Te_Op<"add_carry"> {
  let summary = "Elementwise int32/uint32 sum into a data view and a packed carry mask";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "carry destination", [MemWrite]>:$carry,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1);
  let hasVerifier = 1;
}

def Te_SubCarryOp : Te_Op<"sub_carry"> {
  let summary = "Elementwise int32/uint32 difference into a data view and a packed borrow mask";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "borrow destination", [MemWrite]>:$carry,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1);
  let hasVerifier = 1;
}

// `select(cond, src0, src1)` is the one Vector op whose third operand is a
// mask register rather than a data register. `cond` is a packed uint32 view,
// which is the only form a mask takes as a tensor; a set bit selects src0.
def Te_SelectOp : Te_Op<"select"> {
  let summary = "Elementwise select between two dense UB tensors under a packed mask";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "condition", [MemRead]>:$cond,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1);
  let hasVerifier = 1;
}

// Register masks are 256 bits wide, and the only tensor form te can carry them
// in is the packed word layout the devkit itself loads and stores: a uint32 UB
// tensor of eight words, because `load`/`store` transfer exactly 32 bytes for a
// mask register. `dtype` names the element whose width fixes the lane
// granularity - a mask selecting half lanes is not the same bitmap as one
// selecting float lanes - so it is part of the op rather than implied.
def Te_MakeMaskOp : Te_Op<"make_mask"> {
  let summary = "Fill a packed uint32 mask view with a lane pattern";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       StrAttr:$pattern,
                       StrAttr:$dtype);
  let hasVerifier = 1;
}

// `muls_cast(src, scalar)` is `half(src * scalar)`: the one op that scales by a
// scalar *and* narrows the element type. `supports_muls_cast_v` admits exactly
// float -> half, so both element types are fixed rather than checked. `layout`
// is not exposed: it selects which half of the source register the conversion
// reads, and te needs both halves to cover all eight source elements of a
// register, so the parity is not the caller's choice - same as the widening cast.
def Te_MulsCastOp : Te_Op<"muls_cast"> {
  let summary = "Elementwise src * scalar converted from float to half";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       F64Attr:$scale);
  let hasVerifier = 1;
}

// `exp_diff(src0, src1)` is `exp(src0 - src1)`. Only the float/float overload is
// bound: the half-input overload takes a position argument and returns float,
// which needs the two-dtype form `cast` has just introduced, and is therefore
// still outstanding.
def Te_ExpDiffOp : Te_Op<"exp_diff"> {
  let summary = "Elementwise exp(src0 - src1) of two dense UB float tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "first input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "second input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// Reductions. `reduce_sum`/`reduce_max`/`reduce_min` collapse a whole dense UB
// tensor to a single value, which the register layer leaves in lane 0 with every
// other lane zeroed (`reg_reduce.h`: "receives the ... in element 0 and zeros in
// the remaining elements"). te's contract mirrors that: `dst` need only be large
// enough to hold one element, and only `dst[0]` is written.
//
// This is a loop-carried accumulation rather than the elementwise shape: each
// iteration reduces one register and folds it into the running accumulator, so
// the op is only meaningful with the whole tensor as its domain. `scope` selects
// element (one value) or datablock (eight values, one per DataBlock); the
// datablock form writes the low elements as the hardware leaves them.
//
// `reduce_sum` may also widen (int16 -> int32, uint16 -> uint32), which is why
// its destination is checked separately from its source.
def Te_ReduceSumOp : Te_Op<"reduce_sum"> {
  let summary = "Sum every element of a dense UB tensor into the destination's first element";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$scope);
  let hasVerifier = 1;
}

def Te_ReduceMaxOp : Te_Op<"reduce_max"> {
  let summary = "Maximum of every element of a dense UB tensor into the destination's first element";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$scope);
  let hasVerifier = 1;
}

def Te_ReduceMinOp : Te_Op<"reduce_min"> {
  let summary = "Minimum of every element of a dense UB tensor into the destination's first element";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src,
                       StrAttr:$scope);
  let hasVerifier = 1;
}

def Te_FmaOp : Te_Op<"fma"> {
  let summary = "Elementwise fused multiply-add of three dense UB tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1,
                       Arg<Te_TensorType, "third source", [MemRead]>:$src2);
  let hasVerifier = 1;
}

// Accumulator composites. Unlike every other Vector op in this dialect these
// read their destination as well as write it: upstream takes the accumulator
// register by non-const reference and folds the sources into it
// (`composite_compute.h`), so `dst` carries both [MemRead] and [MemWrite] and
// the register call's `dst.mask` - not `src0.mask` - selects the lanes. The
// destination is therefore a real input and an in-place-only alias; there is no
// form of these ops that does not consume the previous destination contents.
def Te_MaddOp : Te_Op<"madd"> {
  let summary = "Elementwise dst * src0 + src1 accumulating into a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemRead, MemWrite]>:$dst,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1);
  let hasVerifier = 1;
}

def Te_MulaOp : Te_Op<"mula"> {
  let summary = "Elementwise dst + src0 * src1 accumulating into a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemRead, MemWrite]>:$dst,
                       Arg<Te_TensorType, "first source", [MemRead]>:$src0,
                       Arg<Te_TensorType, "second source", [MemRead]>:$src1);
  let hasVerifier = 1;
}

def Te_Log10Op : Te_Op<"log10"> {
  let summary = "Elementwise base-10 logarithm of a dense UB tensor on the AIV V pipeline";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_TruncOp : Te_Op<"trunc"> {
  let summary = "Elementwise fractional-part truncation of a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

// Bitwise set. `logical_compute.h` declares these as register operators rather
// than named functions, so they take the unary / binary operand shapes the
// arithmetic set already uses. The element types are the `supports_not_v` /
// `supports_and_v` / `supports_or_v` / `supports_xor_v` traits in
// `impl/.../reg_utils.h`: `not` covers bool plus every 8/16/32-bit int and
// half/float, while the three binary operators are integer-only (no half, no
// float) - the register layer's static_assert is the authority, the verifier
// checks only the location and dtype agreement it can see.
def Te_NotOp : Te_Op<"bitwise_not"> {
  let summary = "Elementwise bitwise complement of a dense UB tensor";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$src);
  let hasVerifier = 1;
}

def Te_AndOp : Te_Op<"bitwise_and"> {
  let summary = "Elementwise bitwise AND of two dense UB tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_OrOp : Te_Op<"bitwise_or"> {
  let summary = "Elementwise bitwise OR of two dense UB tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_XorOp : Te_Op<"bitwise_xor"> {
  let summary = "Elementwise bitwise exclusive-OR of two dense UB tensors";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// Shift pair. `logical_compute.h` declares `operator<<` / `operator>>` in two
// forms: a register shift and an `int16_t` scalar shift. Only the register form
// is bound - the Vector contract here is tensor-tensor elementwise, so a scalar
// operand has no representation. The second operand is therefore a tensor whose
// element type is the *signed* integer of the same width as the source
// (`supports_shift_pair_v`), which is why the verifier does not require the two
// dtypes to match the way the bitwise binary ops do.
def Te_ShiftLeftOp : Te_Op<"shift_left"> {
  let summary = "Elementwise left shift of a dense UB tensor by a register shift";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "shift amount", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_ShiftRightOp : Te_Op<"shift_right"> {
  let summary = "Elementwise right shift of a dense UB tensor by a register shift";
  let arguments = (ins Arg<Te_TensorType, "destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "shift amount", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// `mull` returns a ``reg_pair<T>`` - the low and high halves of the element-wise
// 32x32->64-bit products - so like the reorder pair it takes two destinations.
// Its element set is `supports_mull_v` (int32 / uint32 only), which the verifier
// checks; the two halves share that one type.
def Te_MullOp : Te_Op<"mull"> {
  let summary = "Elementwise 32-bit multiply returning the low and high halves";
  let arguments = (ins Arg<Te_TensorType, "low destination", [MemWrite]>:$dst0,
                       Arg<Te_TensorType, "high destination", [MemWrite]>:$dst1,
                       Arg<Te_TensorType, "left input", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "right input", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

// Reorder set. Both produce two register results from two sources, so they
// take two destinations - the only ops in this dialect with two results. The
// element types are the `is_data_reorder_support_type` set in
// `data_reorder_impl.h` (8/16/32-bit ints and floats including the fp8 family).
def Te_InterleaveOp : Te_Op<"interleave"> {
  let summary = "Interleave two dense UB tensors element-wise into two destinations";
  let arguments = (ins Arg<Te_TensorType, "first destination", [MemWrite]>:$dst0,
                       Arg<Te_TensorType, "second destination", [MemWrite]>:$dst1,
                       Arg<Te_TensorType, "first source", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "second source", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_DeinterleaveOp : Te_Op<"deinterleave"> {
  let summary = "Deinterleave two dense UB tensors element-wise into two destinations";
  let arguments = (ins Arg<Te_TensorType, "first destination", [MemWrite]>:$dst0,
                       Arg<Te_TensorType, "second destination", [MemWrite]>:$dst1,
                       Arg<Te_TensorType, "first source", [MemRead]>:$lhs,
                       Arg<Te_TensorType, "second source", [MemRead]>:$rhs);
  let hasVerifier = 1;
}

def Te_CopyOp : Te_Op<"copy"> {
  let summary = "Perform a copy via a copy atom";
  // The trailing variadic carries everything Copy() takes after (dst, src),
  // forwarded straight through in order: any quant operand first, then the
  // region form CANN 9.3.0 added as (dst_coord, src_coord, copy_shape). Empty
  // for a plain copy.
  //
  // Region arguments are `!te.int_tuple` and quant arguments are a tensor or an
  // integer scalar, so the two are separable by type - which is how upstream
  // separates them too, by overload resolution on the same argument list. ODS
  // would not accept separate variadic groups here without
  // AttrSizedOperandSegments, and adding that would change the op's textual
  // format and every construction site for no gain.
  let arguments = (ins Te_CopyAtomType:$atom, Te_TensorType:$dst, Te_TensorType:$src,
                       Variadic<AnyType>:$quant);
  let hasVerifier = 1;
}

def Te_MmadOp : Te_Op<"mmad"> {
  let summary = "Perform a matrix multiply-accumulate via an mma atom";
  let arguments = (ins Te_MmaAtomType:$atom, Te_TensorType:$c, Te_TensorType:$a,
                       Te_TensorType:$b, Optional<Te_TensorType>:$bias);
  let hasVerifier = 1;
}

def Te_CopyAsyncOp : Te_InferActionOp<"copy_async"> {
  let summary = "Perform a copy and return a pipe-scoped completion token";
  let arguments = (ins Te_CopyAtomType:$atom, Te_TensorType:$dst, Te_TensorType:$src,
                       Variadic<AnyType>:$quant);
  let results = (outs Te_AsyncTokenType:$token);
  let hasVerifier = 1;
}

def Te_MmadAsyncOp : Te_InferActionOp<"mmad_async"> {
  let summary = "Perform matrix multiply-accumulate and return a Cube completion token";
  let arguments = (ins Te_MmaAtomType:$atom, Te_TensorType:$c, Te_TensorType:$a,
                       Te_TensorType:$b, Optional<Te_TensorType>:$bias);
  let results = (outs Te_AsyncTokenType:$token);
  let hasVerifier = 1;
}

def Te_WaitOp : Te_Op<"wait"> {
  let summary = "Wait for all prior work on a token's execution resource";
  let arguments = (ins Te_AsyncTokenType:$token);
}

def Te_JoinOp : Te_InferOp<"join"> {
  let summary = "Merge same-resource completion dependencies";
  let arguments = (ins Variadic<Te_AsyncTokenType>:$tokens);
  let results = (outs Te_AsyncTokenType:$token);
  let hasVerifier = 1;
}

def Te_SetL2CacheHintOp : Te_Op<"set_l2_cache_hint"> {
  let summary = "Set an L2 cache hint on a tensor";
  let arguments = (ins Te_TensorType:$tensor, Te_CacheModeAttr:$mode);
}

// CANN 9.3.0 added asc::te::print_layout (tensor_api/utils/print.h), which
// prints a rank-2 layout as a logical-coordinate-to-physical-index table. It is
// a debug action with no result, so it carries no traits beyond the dialect's.
def Te_PrintLayoutOp : Te_Op<"print_layout"> {
  let summary = "Print a rank-2 layout as a logical-coordinate-to-physical-index table";
  let arguments = (ins Te_LayoutType:$layout);
}

//===----------------------------------------------------------------------===//
// Layout algebra (Phase F, spec section 4.2). Pure, InferType-folding ops whose
// result is a fully materialized !te.layout. divisor/inner/block/grid are
// !te.layout (no separate tile type). Lowered away by te-materialize-layout.
//===----------------------------------------------------------------------===//

def Te_CompositionOp : Te_InferOp<"composition"> {
  let summary = "Functional composition outer o inner of two layouts";
  let arguments = (ins Te_LayoutType:$outer, Te_LayoutType:$inner);
  let results = (outs Te_LayoutType:$result);
  let hasVerifier = 1;
}

def Te_LogicalDivideOp : Te_InferOp<"logical_divide"> {
  let summary = "Tile each top mode of a layout by the divisor layout's modes";
  let arguments = (ins Te_LayoutType:$layout, Te_LayoutType:$divisor);
  let results = (outs Te_LayoutType:$result);
  let hasVerifier = 1;
}

def Te_CoalesceOp : Te_InferOp<"coalesce"> {
  let summary = "Inner-first coalesce of a layout";
  let arguments = (ins Te_LayoutType:$layout);
  let results = (outs Te_LayoutType:$result);
}

def Te_ComplementOp : Te_InferOp<"complement"> {
  let summary = "Complement of a layout within an optional codomain";
  let arguments = (ins Te_LayoutType:$layout, OptionalAttr<I64Attr>:$codomain);
  let results = (outs Te_LayoutType:$result);
}

def Te_BlockedProductOp : Te_InferOp<"blocked_product"> {
  let summary = "Blocked (tile-contiguous) product of a block layout over a grid layout";
  let arguments = (ins Te_LayoutType:$block, Te_LayoutType:$grid);
  let results = (outs Te_LayoutType:$result);
}


// Bounded single-slot 1-AIC/2-AIV handoff. The dedicated te-lower-mixed pass
// validates domain, layout and synchronization invariants before opaque lowering.
def Te_YieldOp : Te_Op<"yield", [Terminator]> {
  let assemblyFormat = "attr-dict";
}

def Te_MixedTileOp : Te_Op<"mixed_tile", [SingleBlockImplicitTerminator<"YieldOp">, RecursiveMemoryEffects]> {
  let summary = "A drained single-slot Cube-to-Vector handoff on dav-3510";
  let arguments = (ins I64Attr:$ready_flag, I64Attr:$release_flag, I64Attr:$ack_flag, StrAttr:$protocol);
  let regions = (region SizedRegion<1>:$cube, SizedRegion<1>:$vector);
  let assemblyFormat = "$cube $vector attr-dict";
}

def Te_PublishOp : Te_Op<"publish"> {
  let summary = "Publish one Cube tile into the paired AIV local UB buffers";
  let arguments = (ins Arg<Te_TensorType, "paired AIV destination", [MemWrite]>:$dst,
                       Arg<Te_TensorType, "Cube source", [MemRead]>:$src);
}

#endif // TE_OPS_TD
