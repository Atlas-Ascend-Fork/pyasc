<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# te contract tables (machine-gated)

These tables are the machine-readable contract inventories for
`asc.experimental.te`. They were moved here on 2026-09-19 from the
retired `docs/python-api/te/contract_tables.md` (stale since 2026-09-18).
They are gated by `test_te_contract.py` / `test_te_single_trunk.py` and
read by `scripts/gen_te_api_docs.py`; keep the `te-contract:*` markers
intact and edit rows only in the same change as the code they lock.

<!-- te-contract:single_trunk -->
| Symbol | Status | Notes |
|--------|--------|-------|
| `experimental/te/python/asc/experimental/te/` | Normative | Only public Tensor API package. `import asc.experimental.te` / `from asc.experimental import te`. |
| `@asc.jit` | Normative | Only Tensor API entry decorator. Language-only kernels share this decorator but not the TE lowering path. |
| `copy(atom, dst, src)` | Normative | Ordinary arity. Do not flip to destination-first. |
| `experimental/te/include/te/Dialect/Te/` | Normative | Only Te dialect tree. Hierarchical `!te.int_tuple` / `!te.layout`. |
| `Compiler.run_inprocess` | Normative | Only TE compile terminus. `TeTrace` builds the IR; `te-to-emitasc` lowers it. |
| `@asc.kernel` | Deferred | mlir-minimal experiment. Not a master decorator. |
| `CompilerSession` | Deferred | mlir-minimal experiment. Not on master. |
| `parse_module TE seam` | Deferred | Forbidden on the Tensor API path. `asc._C.parse_module` may still exist for the language stack. |
| `copy(dst, src)` | Deferred | PDF / frontend-experiment ordinary arity. Not `asc.experimental.te.copy`. |
<!-- /te-contract:single_trunk -->

<!-- te-contract:freeze_refs -->
| Tag | Status | Notes |
|-----|--------|-------|
| `ref/te-mlir-minimal-2026-08-23` | Harvest | Object `c4bea9c3f4add4ff55dfc6b932fef2d0001c1a69`. Inspect with `git show`. Do not merge its Te IR tree. |
| `ref/te-python-frontend-2026-08-23` | Harvest | Object `423491128afe8ec4d774b545edea473f8f61e513`. Commit `a49f06f` deletes the compilable stack. |
<!-- /te-contract:freeze_refs -->
<!-- te-contract:te -->
| Symbol | Status | Te / IR | Notes |
|--------|--------|---------|-------|
| `typing` | Normative | — | Module tier. Public typing vocabulary. |
| `core` | Normative | — | Module tier. Tuple folds. |
| `layout` | Normative | — | Module tier. |
| `memory` | Normative | — | Module tier. |
| `tensor` | Normative | — | Module tier. |
| `atom` | Normative | — | Module tier. |
| `algorithm` | Normative | — | Module tier. Ordinary `copy(atom, dst, src)`. |
| `arch` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `advanced` | Normative | — | Module tier. Token-returning wrappers; `wait` lowers to a conservative resource-scoped pipe barrier. |
| `algebra` | Normative | — | Module qualification. Flat algebra is also Normative. |
| `capability` | Normative | — | `TargetProfile`, `is_supported`, `require_supported`. Route-gated names consult `_route_data.targets` when `soc` maps to an `__NPU_ARCH__` id (`dav-3510` → `3510`), matching `routeAvailableOnTarget`. `dtype_targets` is not an existence gate. Unknown soc is name-set only. |
| `deferred` | Normative | — | Qualified deferred-features facade. Factories raise; convolution layouts have no `Te_LayoutPattern` case, SSBUF has no `AddressSpace` case. |
| `errors` | Normative | — | `TensorAPIError` hierarchy. |
| `DType` | Normative | — | Extension alias of `asc.dtypes.DataType`. `name` is the Pythonic canonical (`"float16"`); `cpp` is the AscendC spelling (`"half"`). |
| `T` | Normative | — | Alias namespace over the shared registry. `T.f16 is T.half is asc.float16`. Aliases are also flattened onto the package (`te.f16 is te.T.f16`). |
| `as_dtype` | Normative | — | `as_dtype("f16") is T.f16`. Unknown names raise `ValueError`; non-Tensor types (e.g. `"float64"`) raise `ValueError`. |
| `make_shape` | Normative | `te.make_shape` | Host tuple; JIT returns a `TeTuple` (emitted when consumed). |
| `make_stride` | Normative | `te.make_stride` | Host tuple; JIT returns a `TeTuple` (emitted when consumed by `make_layout`). |
| `make_coord` | Normative | `te.make_coord` | Host tuple; JIT returns a `TeTuple` (emitted when consumed). |
| `make_tile` | Normative | — | Host-only tile tuple. No Te op. |
| `rank` | Normative | — | Host fold; works on traced tuples. |
| `depth` | Normative | — | Host fold. |
| `size` | Normative | `te.size` | Static product on host values; host `te.dyn` leaves return `te.dyn`; JIT dynamic shapes return a traced i32. |
| `squeeze` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `zero_coord` | Normative | `zero_coord` | The "start at the origin" sentinel for `copy`'s `dst_coord`/`src_coord` (`asc::te::zero_coord`). te resolves it to an all-zero coordinate of the copy shape's structure, the way `resolve_copy_coord` does, so the emitted call carries explicit zeros. |
| `get` | Normative | `te.get` | Host fold; works on traced `TeTuple` entries. |
| `select_` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `is_static` | Normative | — | Predicate: Python `int` leaves are static; `te.dyn`, traced i32, and layouts/tensors that contain either are dynamic. |
| `DynamicInt` | Normative | — | Host `?` placeholder with optional divisibility (`?{div=n}`). No SSA value. |
| `dyn` | Normative | — | `DynamicInt()` singleton (divisibility 1). |
| `assume` | Normative | — | CuTe-shaped divisibility attach: host `int` / `te.dyn` → `DynamicInt(n)`; JIT traced i32 is returned unchanged. |
| `Constexpr` | Normative | — | Alias of `asc.ConstExpr`. Annotated kernel arguments specialize the compilation (CuTe `cutlass.Constexpr`); not a runtime i32. |
| `const_expr` | Normative | — | CuTe `cutlass.const_expr`: require a compile-time Python value. A traced i32 raises. |
| `is_congruent` | Normative | — | Host predicate. |
| `is_weakly_congruent` | Normative | — | Host predicate. |
| `crd2idx` | Normative | — | Host/JIT index fold. Accepts `(coord, layout)` or `(coord, shape, stride)`. `Layout(coord)` and `L(i, j)` reuse this path. TraceInt coordinates emit `arith.muli` / `arith.addi`; there is no Te dialect `crd2idx` op. |
| `idx2crd` | Normative | — | Host inverse of `crd2idx`. Accepts `(idx, layout)` or `(idx, shape, stride)`. Compact right-major strides when `stride` is omitted and the second argument is a tuple. |
| `flatten` | Normative | — | Host flatten of a hierarchical IntTuple or of a layout's shape/stride leaves. Fractal `pattern` is dropped. |
| `coshape` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `cosize` | Normative | — | Host extent fold. Accepts `(shape, stride)` or host `Layout`. |
| `capacity` | Normative | — | Host extent fold. Accepts `(shape, stride)` or host `Layout`. `Layout.capacity` is storage footprint; `Layout.cosize` is codomain size. |
| `pretty_str` | Normative | — | CuTe-style readable string for layouts, tensors, pointers, tuples, and dtypes. JIT wrappers read metadata back from the traced type; `te.dyn` and traced leaves render as `?` or `?{div=n}`. |
| `print` | Normative | — | Host-side `print_values(*values, sep=' ', end='\n')`, exported as `te.print` (the module keeps the builtin unshadowed internally). Renders each value through `pretty_str`, so a layout reads `(shape):(stride)`, a tensor carries its engine and dtype, and a dynamic leaf reads `?` instead of the wrapper object's `repr`. Runs where it is called: inside `@asc.jit` it prints at trace time and emits nothing, which is `next_work.md` item 6's compile-time print. It is not the device `asc::te::print` — device output stays on `printf` and `print_tensor`. |
| `print_layout` | Normative | `te.print_layout` | CANN 9.3.0 `asc::te::print_layout` from `tensor_api/utils/print.h` (the include rides with the helper that calls it). Prints a rank-2 layout as a logical-coordinate-to-physical-index table. Inside `@asc.jit` the call reaches that header; on the host the same table is rendered from the layout's shape and stride, so a host call shows what the device call would. te layouts nest their modes, so rank 2 means two top-level modes and each mode's extent is the product of its own leaves. |
| `printf` | Normative | `ascendc.printf` | Host prints via `print`; inside `@asc.jit` emits a CANN device printf. `{}` slots take any value (static values inline as text, dynamic i32/i1 scalars become `%d` operands); C-style `%` conversions are supported. |
| `print_tensor` | Normative | `ascendc.dump_tensor` | CuTe-shaped dump. Host prints `pretty_str` metadata and small `from_dlpack` contents (default cap 256). Inside `@asc.jit` dumps a tile through the existing Asc `dump_tensor` op + `ASCENDC_DUMP` channel. Does not invent a new device protocol. `print_type` (CANN 9.3.0's flag for whether the pointer and layout precede the elements) governs the host metadata line; the device channel prints only elements and its desc label, so the flag has nothing to suppress there. Ordinary `print` stays unsupported inside jit. |
| `Layout` | Normative | `!te.layout` | Host descriptor; JIT uses `TeLayout`. Callable: `L(i, j)` and `L((i, j))` are `crd2idx`. |
| `LayoutTrait` | Normative | `#te.layout_trait` | dtype (canonical C++ spelling) + C0. |
| `LayoutPattern` | Normative | `#te.layout_pattern` | ND/DN/ND_EXT/DN_EXT/NZ/ZN/ZZ/NN/L0C/Scale*. |
| `FRACTAL_FIXED` | Normative | — | Fractal blocking constant (16). |
| `emit_layout_cpp_expr` | Legacy | — | Host-side C++ string helper for layout inspection. |
| `make_layout` | Normative | `te.make_layout` | Shape + stride layout. |
| `make_identity_layout` | Normative | — | FlyDSL / CuTe identity layout: first mode is fastest (`(4, 8):(1, 4)`). Distinct from compact `make_layout(shape)`, which is right-major. |
| `make_ordered_layout` | Normative | — | Compact layout from an outermost-to-innermost `order` permutation (same convention as `stride_order`). |
| `recast_layout` | Normative | — | Host recast of a flat layout between dtypes by scaling the contiguous mode and strides. |
| `make_pattern_layout` | Normative | `te.make_layout` | Pattern-tagged `make_layout`. |
| `make_frame_layout` | Normative | `te.make_frame_layout` | Fractal frame constructor. |
| `make_nd_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_dn_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_nd_ext_layout` | Normative | `te.make_frame_layout` | Main frame layout. Cube e2e uses this for GM. Host accepts `te.dyn`; JIT accepts traced i32 extents. |
| `make_dn_ext_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_nz_layout` | Normative | `te.make_frame_layout` | Main frame layout. Cube e2e uses this for L1/L0A. |
| `make_zn_layout` | Normative | `te.make_frame_layout` | Main frame layout. Cube e2e uses this for L0B. |
| `make_zz_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_nn_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_l0c_layout` | Normative | `te.make_frame_layout` | Main frame layout. Cube e2e uses this for L0C. |
| `make_scale_adn_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_scale_and_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_scale_bdn_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `make_scale_bnd_layout` | Normative | `te.make_frame_layout` | Main frame layout. |
| `get_shape` | Normative | — | Host query. |
| `get_stride` | Normative | — | Host query. |
| `is_layout` | Normative | — | Host/JIT predicate (`Layout`, `TeLayout`, or shape+stride+pattern). |
| `mark_layout_dynamic` | Normative | — | CuTe-shaped host mark: all shape modes become `te.dyn`; stride 0 and the leading stride 1 stay static. Accepts `Layout` or tensor. |
| `mark_compact_shape_dynamic` | Normative | — | CuTe-shaped host mark of one compact mode plus divisibility. Frame layouts rebuild `(M, N)`; flat layouts recompute compact strides. |
| `AddressSpace` | Normative | `#te.address_space` | GM/UB/L1/L0A/L0B/L0C/BIAS/FIXBUF. |
| `Engine` | Legacy | — | Deprecated alias of `AddressSpace`. Reaching for it emits `AscTensorApiDeprecationWarning` carrying the version, removal date and replacement that CANN 9.3.0 records for the retired PascalCase `Engine()` member; the alias still resolves, so existing callers keep working. |
| `Pointer` | Normative | `!te.ptr` | Host descriptor; JIT uses `TePointer`. `.dtype` is the canonical C++ spelling. |
| `ViewEngine` | Normative | — | Host pointer wrapper used by tensors. |
| `make_mem_ptr` | Normative | `te.make_pointer` | JIT: `GlobalAddress` → GM pointer; `make_mem_ptr(engine, dtype, offset)` → on-chip. Host: named descriptor. |
| `make_ptr` | Normative | — | CuTe-shaped alias: `make_ptr(dtype, engine=..., addr=...)` or `offset=...`. |
| `make_local_mem_ptr` | Normative | `te.make_local_pointer` | JIT on-chip pointer from engine + dtype + offset. Host name is `ENGINE:offset`. |
| `make_gm_mem_ptr` | Normative | — | Host-only named factory. Use `make_mem_ptr(addr)` in JIT. |
| `make_ub_mem_ptr` | Normative | — | Host-only named factory. |
| `make_l1_mem_ptr` | Normative | — | Host-only named factory. |
| `make_l0a_mem_ptr` | Normative | — | Host-only named factory. |
| `make_l0b_mem_ptr` | Normative | — | Host-only named factory. |
| `make_l0c_mem_ptr` | Normative | — | Host-only named factory. |
| `make_bias_mem_ptr` | Normative | — | Host-only named factory. |
| `make_fixbuf_mem_ptr` | Normative | — | Host-only named factory. |
| `make_l0scalea_mem_ptr` | Normative | — | Host-only named factory for `location::l0scalea`, the MX ScaleA destination. The devkit's `l1_to_l0scalea` copy static_asserts that location, which is why it is its own address space rather than L0A. |
| `make_l0scaleb_mem_ptr` | Normative | — | Host-only named factory for `location::l0scaleb`; `l1_to_l0scaleb` asserts the same. |
| `LocalTensor` | Normative | `!te.tensor` | On-chip tensor view. Static `t[0:64, 0:64]` slice sugar (JIT emits `te.slice`). |
| `GlobalTensor` | Normative | `!te.tensor` | GM tensor view. Legacy: `isinstance(gm, LocalTensor)` is true. Same static slice sugar as `LocalTensor`. Method `set_l2_cache_hint` → `te.set_l2_cache_hint`. |
| `TensorSlice` | Normative | `te.slice` | Host slice view; JIT uses `slice_` or static `__getitem__`. |
| `make_tensor` | Normative | `te.make_tensor` | Pointer + layout. |
| `from_dlpack` | Normative | — | CuTe-shaped host wrap of NumPy / `torch.Tensor` / DLPack as a GM `GlobalTensor`. Rank-2 row-major uses `make_nd_ext_layout`. |
| `slice_` | Normative | `te.slice` | Public slice spelling (underscore avoids `slice`). Also reachable as `tensor[0:64, 0:64]`. |
| `make_single_batch_sub_tensor` | Normative | `te.make_single_batch_sub_tensor` | JIT-only batched view. |
| `is_tensor` | Normative | — | Protocol predicate (`_te_kind == "tensor"`) for host and JIT handles. |
| `is_pointer` | Normative | — | Protocol predicate (`_te_kind == "pointer"`) for host and JIT handles. |
| `AtomicKind` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `CleanTarget` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `FillParams` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `set_atomic_add` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `set_atomic_max` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `set_atomic_min` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `disable_dma_atomic` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `datacache_clean_and_invalid` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `datacache_clean` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `set_copy_pad_val` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `fill` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `CacheMode` | Normative | `#te.cache_mode` | L2 hint enum. |
| `MmadType` | Normative | `#te.mmad_type` | NORMAL / MX. |
| `RoundMode` | Normative | `#te.round_mode` | Fixpipe rounding. |
| `UnitFlagMode` | Normative | `#te.unit_flag_mode` | Unit-flag mode. Upstream is not contiguous: `disable=0`, `enable_keep=2`, `enable_update=3`, so 1 is not a mode; `debug_check_unit_flag` asserts the three for mmad and every `l0c_to_*` copy. |
| `DualDstMode` | Normative | `#te.dual_dst_mode` | Fixpipe dual destination. |
| `CopyGM2L1` | Normative | `#te.copy_arch<GM2L1>` | Cube e2e proven. |
| `CopyL12UB` | Normative | `#te.copy_arch<L12UB>` | Route-table row; no `CheckL12UbDataType` exists, so its same-dtype rule is this dialect's own. |
| `CopyL12L0A` | Normative | `#te.copy_arch<L12L0A>` | Cube e2e proven (`load_data` / explicit copy). |
| `CopyL12L0B` | Normative | `#te.copy_arch<L12L0B>` | Cube e2e proven. |
| `CopyL12L0ScaleA` | Normative | `#te.copy_arch<L12L0ScaleA>` | `load_data` infers it from ScaleA layouts. Route is `ZZ <- ZZ` on `location::l0scalea`; the payload is the MX scale type, spelled `!te.fp8_e8m0` because upstream carries e8m0 as a builtin only from MLIR 20, and emits as AscendC `fp8_e8m0_t` — which is what the devkit's implementation reinterprets its buffers to and static_asserts. Compiles through bisheng. |
| `CopyL12L0ScaleB` | Normative | `#te.copy_arch<L12L0ScaleB>` | `load_data` infers it from ScaleB layouts. Route is `NN <- NN` on `location::l0scaleb`; same payload, and `make_nn_layout` defaults its `layout_trait` dtype to it, so the trait formatter has to know `!te.fp8_e8m0` as well as the element-type emitter. |
| `CopyL12FB` | Normative | `#te.copy_arch<L12FB>` | `data_copy_from_l1` to FIXBUF. `ui64 <- ui64` only, on a pattern-tagged frame: the devkit routes `copy_l1_to_fixbuf` on `(nd_ext_layout_ptn, nd_ext_layout_ptn)` and `(nd_layout_ptn, nd_layout_ptn)` and otherwise falls through to an ignore variant whose own static_assert is malformed in 9.3.0, so a bare `make_layout` fails with "too many template arguments for variable template 'is_same_v'" rather than naming the missing pattern. |
| `CopyL12BT` | Normative | `#te.copy_arch<L12BT>` | `data_copy_from_l1` to BIAS. The one widening DataCopy route (`f32 <- bf16 / f16 / f32`). |
| `CopyL0C2GM` | Normative | `#te.copy_arch<L0C2GM>` | Cube e2e proven (`fixpipe` / explicit copy). |
| `CopyL0C2L1` | Normative | `#te.copy_arch<L0C2L1>` | L0C accumulator to L1 (`NZ <- NZ`; dialect `L0C` is the source-side NZ spelling). |
| `CopyL0C2UB` | Normative | `#te.copy_arch<L0C2UB>` | `fixpipe` to UB. Adds the `dualDst` trait template arg over `CopyL0C2GM`. |
| `CopyGM2UB` | Normative | `#te.copy_arch<GM2UB>` | Vector copy. Route uses the `_EXT` ND spellings plus `NZ` / `ZN`. |
| `CopyUB2L1` | Normative | `#te.copy_arch<UB2L1>` | Vector copy. Same four layout pairs as `CopyGM2UB`. |
| `CopyUB2GM` | Normative | `#te.copy_arch<UB2GM>` | Vector copy. The one vector route with no `ZN` pair. |
| `CopyUB2UB` | Normative | `#te.copy_arch<UB2UB>` | Vector on-chip copy. Same four layout pairs as `CopyGM2UB`. |
| `DataCopyTrait` | Normative | `#te.copy_trait` kind DataCopy | Default GM/L1/UB trait. |
| `LoadDataTrait` | Normative | `#te.copy_trait` kind LoadData | L1→L0 trait (`transposed`). |
| `FixpipeTrait` | Normative | `#te.copy_trait` kind Fixpipe | L0C output trait. |
| `FixpipeParams` | Normative | `te.make_fixpipe_params` | Static fixpipe params. |
| `GmToUbParams` | Normative | `gm_to_ub_params` | GM-to-UB copy params (CANN 9.3.0): left/right padding counts (0..255) and `enable_constant_pad`. Bind with `atom.with_params(...)` on a `CopyGM2UB` atom. |
| `CopyTraits` | Normative | — | Host atom binder (op + trait). |
| `CopyAtom` | Normative | `!te.copy_atom` | Result of `make_copy`. Method `with_params` binds `FixpipeParams`. |
| `MmadOperation` | Normative | — | Cube mmad arch tag. |
| `MmadTraitDefault` | Normative | `#te.mmad_trait` | Default mmad trait. |
| `MmadTrait` | Normative | `#te.mmad_trait` | Full mmad trait. |
| `MmadParams` | Normative | `te.make_mmad_params` | Static mmad params. |
| `MmadTraits` | Normative | — | Host atom binder. |
| `MmadAtom` | Normative | `!te.mma_atom` | Result of `make_mmad`. Methods `with_params` / `with_mmad` → `te.with_params`. |
| `add` | Normative | `te.add` | Dense f16/f32 UB addition on a 3510 AIV; destination first. See the [Vector contract tests](../../te_mlir/test_vector_arithmetic.py). |
| `add_carry` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `mul` | Normative | `te.mul` | Dense f16/f32 UB multiplication with the same contract as `add`. |
| `sub` | Normative | `te.sub` | Dense f16/f32 UB subtraction with the same contract as `add`. |
| `sub_carry` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `div` | Normative | `te.div` | Dense f16/f32 UB division with the same contract as `add`. The quotient is accurate to one ULP but is not guaranteed correctly rounded; measured on the dav-3510 Model for f32: 350 exact, 26 one ULP low, 10 one ULP high over 386 elements. |
| `max` | Normative | `te.max` | Elementwise maximum of dense f16/f32 UB tensors with the same contract as `add`. |
| `min` | Normative | `te.min` | Elementwise minimum of dense f16/f32 UB tensors with the same contract as `add`. |
| `abs_` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `neg` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `relu` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `exp` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `ln` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `log` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `log2` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `log10` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sqrt` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `trunc` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `unpack` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `abs_diff` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `fill_` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `fma` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `bitwise_not` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `bitwise_and` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `bitwise_or` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `bitwise_xor` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `madd` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `move` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `move_mask` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `mula` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `mull` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `leaky_relu` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `expand` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `make_mask` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `none_mask` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `select` | Normative | — | Host fold over `get`. No dedicated Te op. |
| `muls_cast` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `axpy` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `histograms` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `iota` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `cast` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `exp_diff` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `reduce_sum` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `reduce_max` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `reduce_min` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `shift_left` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `shift_right` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `pack` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `prelu` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `interleave` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `deinterleave` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `compress` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `copy` | Normative | `te.copy` | All eight of `copy.h`'s overloads. Explicit atom `copy(atom, dst, src[, quant])`, implicit atom `copy(dst, src[, quant])`, and on either of them the region form `[quant,] dst_coord, src_coord, copy_shape` that CANN 9.3.0 added. A coordinate is a tuple or `te.zero_coord` and must share the copy shape's structure; the region must fit entirely inside both tensors, which the device enforces as upstream does. Accepts a `CopyAtom`, arch class, or arch instance. JIT-only. |
| `make_copy` | Normative | `te.make_copy` | Host descriptor or JIT atom. |
| `mmad` | Normative | `te.mmad` | `mmad(atom, c, a, b)`. JIT-only. Cube e2e proven. |
| `make_mmad` | Normative | `te.make_mmad` | Host descriptor or JIT atom. |
| `data_copy_gm2l1` | Normative | `te.copy` + GM2L1 | Convenience wrapper. |
| `data_copy_from_l1` | Normative | `te.copy` + L12BT/L12FB | Convenience wrapper. |
| `load_data` | Normative | `te.copy` + L12L0* | Convenience wrapper. Cube e2e proven for L12L0A. |
| `fixpipe` | Normative | `te.copy` + L0C2GM/L0C2UB | Convenience wrapper. Cube e2e proven for L0C2GM. |
| `composition` | Normative | `te.composition` | Phase F algebra. Host static fold when no backend; emits in JIT. |
| `logical_divide` | Normative | `te.logical_divide` | Phase F algebra. Host static fold when no backend. |
| `logical_product` | Normative | — | Host fold of the unzipped product; `blocked_product` is `zip(logical_product)`. No dialect op yet. |
| `coalesce` | Normative | `te.coalesce` | Phase F algebra. Host static fold when no backend. |
| `complement` | Normative | `te.complement` | Phase F algebra. Host static fold when no backend. |
| `filter` | Normative | — | Host fold of CuTe ``filter``: drop shape-1 and stride-0 modes, then contiguous coalesce. No dialect op. |
| `right_inverse` | Normative | — | Host fold of CuTe / FlyDSL ``right_inverse``. Satisfies ``layout(result(i)) == i`` on ``size(result)``. No dialect op. |
| `blocked_product` | Normative | `te.blocked_product` | Phase F algebra. Host static fold when no backend. |
| `TensorAPIError` | Normative | — | Base exception. |
| `UnsupportedFeatureError` | Normative | — | No backend, or unsupported route. |
| `AmbiguousRoutingError` | Normative | — | More than one inferred copy route. |
| `TraceError` | Normative | — | Backend emit failed. |
| `CompilationError` | Normative | — | Raised on the in-process TE path when codegen or `Compiler.run_inprocess` raises `RuntimeError` or `MLIRError`. `NotImplementedError` is not wrapped. Language-only `@asc.jit` still raises `RuntimeError`. |
| `int8` | Normative | — | Flattened dtype alias of `int8` (`te.<key> is te.T.<key>`). |
| `int8_t` | Normative | — | Flattened dtype alias of `int8`. |
| `i8` | Normative | — | Flattened dtype alias of `int8`. |
| `bool_` | Normative | — | Flattened dtype alias of `int8` (NumPy-style spelling; **not** a 1-bit bool). |
| `int16` | Normative | — | Flattened dtype alias of `int16`. |
| `int16_t` | Normative | — | Flattened dtype alias of `int16`. |
| `i16` | Normative | — | Flattened dtype alias of `int16`. |
| `int32` | Normative | — | Flattened dtype alias of `int32`. |
| `int32_t` | Normative | — | Flattened dtype alias of `int32`. |
| `i32` | Normative | — | Flattened dtype alias of `int32`. |
| `int_` | Normative | — | Flattened dtype alias of `int32` (NumPy-style spelling; NumPy's `int_` is C `long`, typically 64-bit — ours is 32-bit). |
| `int64` | Normative | — | Flattened dtype alias of `int64`. |
| `int64_t` | Normative | — | Flattened dtype alias of `int64`. |
| `i64` | Normative | — | Flattened dtype alias of `int64`. |
| `uint8` | Normative | — | Flattened dtype alias of `uint8`. |
| `uint8_t` | Normative | — | Flattened dtype alias of `uint8`. |
| `u8` | Normative | — | Flattened dtype alias of `uint8`. |
| `uint16` | Normative | — | Flattened dtype alias of `uint16`. |
| `uint16_t` | Normative | — | Flattened dtype alias of `uint16`. |
| `u16` | Normative | — | Flattened dtype alias of `uint16`. |
| `uint32` | Normative | — | Flattened dtype alias of `uint32`. |
| `uint32_t` | Normative | — | Flattened dtype alias of `uint32`. |
| `u32` | Normative | — | Flattened dtype alias of `uint32`. |
| `uint64` | Normative | — | Flattened dtype alias of `uint64`. |
| `uint64_t` | Normative | — | Flattened dtype alias of `uint64`. |
| `u64` | Normative | — | Flattened dtype alias of `uint64`. |
| `float16` | Normative | — | Flattened dtype alias of `float16`. |
| `half` | Normative | — | Flattened dtype alias of `float16` (AscendC spelling). |
| `f16` | Normative | — | Flattened dtype alias of `float16` (MLIR spelling). |
| `bfloat16` | Normative | — | Flattened dtype alias of `bfloat16`. |
| `bfloat16_t` | Normative | — | Flattened dtype alias of `bfloat16` (AscendC spelling). |
| `bf16` | Normative | — | Flattened dtype alias of `bfloat16` (MLIR spelling). |
| `float32` | Normative | — | Flattened dtype alias of `float32`. |
| `f32` | Normative | — | Flattened dtype alias of `float32` (MLIR spelling). |
| `float_` | Normative | — | Flattened dtype alias of `float32` (NumPy-style spelling). The AscendC spelling `float` is a Python builtin and is deliberately NOT flattened (use `te.T.float`). |
| `int4` | Normative | — | Flattened dtype alias of `int4` (`int4b_t`). |
| `int4b_t` | Normative | — | Flattened dtype alias of `int4` (AscendC spelling). |
| `i4` | Normative | — | Flattened dtype alias of `int4` (MLIR spelling). |
| `fp8_e4m3fn` | Normative | — | Flattened dtype alias of `fp8_e4m3fn`. |
| `fp8_e4m3fn_t` | Normative | — | Flattened dtype alias of `fp8_e4m3fn` (AscendC spelling). |
| `float8_e4m3fn` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `float8_e4m3fn_t` | Normative | — | Flattened dtype alias of `fp8_e4m3fn`. |
| `float8_e4m3_t` | Normative | — | Flattened dtype alias of `fp8_e4m3fn`. |
| `fp8_e5m2` | Normative | — | Flattened dtype alias of `fp8_e5m2`. |
| `fp8_e5m2_t` | Normative | — | Flattened dtype alias of `fp8_e5m2` (AscendC spelling). |
| `float8_e5m2` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `float8_e5m2_t` | Normative | — | Flattened dtype alias of `fp8_e5m2`. |
| `fp8_e8m0` | Normative | — | Flattened dtype alias of `fp8_e8m0` (MX scale; version-gated, needs LLVM 20+). |
| `fp8_e8m0_t` | Normative | — | Flattened dtype alias of `fp8_e8m0` (AscendC spelling). |
| `fp8` | Normative | — | Flattened dtype alias of `fp8_e8m0` — **not** e4m3 (MX scale default, matching the AscendC `fp8` layout-trait keyword). |
| `float8_e8m0_t` | Normative | — | Flattened dtype alias of `fp8_e8m0`. |
| `hifloat8` | Normative | — | Flattened dtype alias of `hifloat8` (Huawei HiFloat8; carried by the dialect element type `!te.hif8`, no upstream MLIR builtin). |
| `hifloat8_t` | Normative | — | Flattened dtype alias of `hifloat8` (AscendC spelling). |
| `hif8` | Normative | — | Flattened dtype alias of `hifloat8`. |
| `fp4` | Normative | — | Flattened dtype alias of `fp4` (version-gated, needs LLVM 21+). |
| `fp4x2_e2m1_t` | Normative | — | Flattened dtype alias of `fp4` (AscendC spelling). |
| `f4` | Normative | — | Flattened dtype alias of `fp4` (MLIR spelling). |
| `fp4x2_e2m1` | Normative | — | Flattened dtype alias of `fp4`. |
| `float4_e2m1x2_t` | Normative | — | Flattened dtype alias of `fp4`. |
| `Pipe` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `SyncScope` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `mutex` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `lock_guard` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_pipe` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_block_arrive` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_block_wait` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_intra_arrive` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_intra_wait` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_inter_arrive` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_inter_wait` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_subblock_arrive` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_subblock_wait` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `sync_data_barrier` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `get_vf_len` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `get_phy_buf_addr` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `get_sub_block_id` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `get_sub_block_num` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
| `init_soc_state` | Normative | — | Public API behavior is gated by test_te_api_surface.py. |
<!-- /te-contract:te -->
<!-- te-contract:te_ops -->
| Symbol | Status | Python | Notes |
|--------|--------|--------|-------|
| `te.make_shape` | Normative | `make_shape` | Static attr or dynamic i32 dims, including nested dynamic `!te.int_tuple`. Host `te.dyn` is a descriptor only. |
| `te.make_stride` | Normative | `make_stride` | Host tuple fold; JIT emits when consumed by `make_layout`. |
| `te.make_coord` | Normative | `make_coord` | |
| `te.make_layout` | Normative | `make_layout` | |
| `te.make_frame_layout` | Normative | `make_frame_layout` and `make_*_layout` | Static or runtime i32 `(M, N)`. Lit/tests may run `te-fold-frame-layout`. Product JIT keeps frame layouts (`materialize-layout=false`). |
| `te.make_pointer` | Normative | `make_mem_ptr` | GM pointer. |
| `te.make_local_pointer` | Normative | `make_local_mem_ptr` | On-chip pointer. |
| `te.make_tensor` | Normative | `make_tensor` | |
| `te.slice` | Normative | `slice_` / tensor indexing | Coordinate plus a first-class flat shape operand; both may contain runtime i32 values and must describe a non-negative, in-bounds view. |
| `te.make_single_batch_sub_tensor` | Normative | `make_single_batch_sub_tensor` | |
| `te.get` | Normative | `get` | Sub-tuple or scalar. |
| `te.size` | Normative | `size` | Dynamic shape, layout, or tensor product (flat or nested); lowers to the matching CANN Te `Size` helper. |
| `te.make_copy` | Normative | `make_copy` | Verifier: `(arch, trait kind)` must name a `TeRoutes.td` row. |
| `te.make_mmad` | Normative | `make_mmad` | |
| `te.make_mmad_params` | Normative | `MmadParams` | |
| `te.make_fixpipe_params` | Normative | `FixpipeParams` | |
| `te.make_gm_to_ub_params` | Normative | `GmToUbParams` | Static GM-to-UB copy params value; consumed by `te.with_params`. |
| `te.with_params` | Normative | `MmadAtom.with_params` / `TeAtom.with_params` | Not a flat `__all__` name. |
| `te.add` | Normative | `PyAscTeAdd` | Reads lhs/rhs and writes dst; AIV/V. Static dense-layout and alias checks precede lowering. |
| `te.mul` | Normative | `PyAscTeMul` | Reads lhs/rhs and writes dst; AIV/V. Same contract as `te.add`. |
| `te.sub` | Normative | `PyAscTeSub` | Reads lhs/rhs and writes dst; AIV/V. Same contract as `te.add`. |
| `te.div` | Normative | `PyAscTeDiv` | Reads lhs/rhs and writes dst; AIV/V. Same contract as `te.add`. |
| `te.max` | Normative | `PyAscTeMax` | Reads lhs/rhs and writes dst; AIV/V. Same contract as `te.add`. |
| `te.min` | Normative | `PyAscTeMin` | Reads lhs/rhs and writes dst; AIV/V. Same contract as `te.add`. |
| `te.abs` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.neg` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.relu` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.exp` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.ln` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.log` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.log2` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.sqrt` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.abs_diff` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.prelu` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.leaky_relu` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.axpy` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.iota` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.cast` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.expand` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.pack` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.unpack` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.move` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.fill_` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.compress` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.move_mask` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.histograms` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.add_carry` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.sub_carry` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.select` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.make_mask` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.muls_cast` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.exp_diff` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.reduce_sum` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.reduce_max` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.reduce_min` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.fma` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.madd` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.mula` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.log10` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.trunc` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.bitwise_not` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.bitwise_and` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.bitwise_or` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.bitwise_xor` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.shift_left` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.shift_right` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.mull` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.interleave` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.deinterleave` | Normative | — | Dialect operation covered by the MLIR lit suites. |
| `te.copy` | Normative | `copy` | Optional trailing `quant`, which widens the fixpipe dtype table. Verifier checks address spaces; `te-to-emitasc` checks layout + dtype. |
| `te.mmad` | Normative | `mmad` | Optional bias (L0C or BIAS). Verifier checks operand address spaces; `te-to-emitasc` checks patterns + dtype triples. |
| `te.copy_async` | Normative | `advanced.copy` | Same route checks as `te.copy`; returns a pipe-scoped `!te.async_token`. |
| `te.mmad_async` | Normative | `advanced.mmad` | Same route checks as `te.mmad`; returns a Cube-scoped token. |
| `te.wait` | Normative | `advanced.wait` | Lowers to C API `asc_sync_pipe` for same-pipeline ordering; it does not establish a cross-pipeline or cross-core handoff. |
| `te.join` | Normative | `advanced.join` | Same-resource verifier; joins dependencies without changing ordinary action arity. |
| `te.set_l2_cache_hint` | Normative | `GlobalTensor.set_l2_cache_hint` | Not a flat `__all__` name. |
| `te.print_layout` | Normative | `print_layout` | Prints a rank-2 layout table on the device (`asc::te::print_layout`). No result. |
| `te.composition` | Normative | `composition` | Lowered by `te-materialize-layout`. |
| `te.logical_divide` | Normative | `logical_divide` | |
| `te.coalesce` | Normative | `coalesce` | |
| `te.complement` | Normative | `complement` | |
| `te.blocked_product` | Normative | `blocked_product` | |
| `te.yield` | Normative | Region terminator | Ends a mixed participant region. |
| `te.mixed_tile` | Normative | `advanced.cube_vector_tile` | Validated 3510 1-AIC/2-AIV single-slot protocol; two participant regions. |
| `te.publish` | Normative | `stage.publish` | Publish a 32x32 f32 L0C/L1 tile into two 16x32 AIV UB tiles. |
<!-- /te-contract:te_ops -->
Names in this table are deliberately **not** on master: they are the frontend-only half, and
`test_te_contract.py` enforces the absence in both directions
(`_FRONTEND_EXTRAS_NOT_ON_MASTER`). A comparison of the CANN Tensor API against master's
surface therefore has to exclude them, or it reports each as a missing interface when it is a
chartered deferral - `squeeze` and `Img2ColParams` are the two that were mistaken for gaps in
the 2026-10-13 CANN 9.3.0 audit.

<!-- te-contract:frontend -->
| Symbol | Status | Notes |
|--------|--------|-------|
| `LayoutTraitDefault` | Harvest | Frontend trait spelling. Master uses `LayoutTrait`. |
| `LayoutTraitScale` | Harvest | Frontend trait spelling. |
| `LayoutTraitFP4` | Harvest | Frontend trait spelling. |
| `make_l0c_compat_layout` | Harvest | Compatibility alias. |
| `Tensor` | Harvest | Unified tensor type. Master splits `LocalTensor` / `GlobalTensor`. |
| `GlobalTensorSlice` | Harvest | Exists on master as an implementation class, not in `__all__`. |
| `CopyMode` | Deferred | Frontend-only enum. The devkit derives the mode from the layout pair, so the route table has no column for it. |
| `Img2ColParams` | Deferred | Frontend-only params. The img2col `CopyL12L0A` sources are `NC1HWC0` / `NDC1HWC0`, which `Te_LayoutPattern` cannot spell. |
<!-- /te-contract:frontend -->
<!-- te-contract:legacy_paths -->
| Symbol | Status | Notes |
|--------|--------|-------|
| `@asc.jit(te_upstream=True)` | Legacy | Optional override. Default is auto-detect of `asc.experimental.te` use → structured `TeTrace` + `Compiler.run_inprocess`. |
| `CodegenOptions.te_inprocess` | Legacy | Reserved; not consulted. In-process path is selected by `te_upstream` or auto-detect. |
| `experimental/te/python/asc/experimental/te/matmul_tensor_api.py` | Legacy | Removed static generator; raises if called. |
| `python/asc/tensor_dsl/` | Legacy | Deleted compatibility shim (previously re-exported the Tensor API package). Import `asc.experimental.te`. |
<!-- /te-contract:legacy_paths -->
