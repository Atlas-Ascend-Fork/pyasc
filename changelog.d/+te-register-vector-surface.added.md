The experimental Tensor API now covers the elementwise register-vector surface of
CANN 9.3.0. `te.bitwise_not`, `te.bitwise_and`, `te.bitwise_or`,
`te.bitwise_xor`, `te.shift_left` and `te.shift_right` mirror the operators in
`experimental/arch/vector/logical_compute.h`; `te.mull` returns the low and high
halves of the 32-bit product; `te.madd`, `te.mula` and `te.axpy` are the
accumulator composites, which read their destination as well as writing it;
`te.prelu` takes a per-element slope tensor while `te.leaky_relu` takes a scalar
slope; and `te.iota` fills a tensor with a lane-index sequence, so it is the one
op with no source tensor.

Each op carries the devkit's own element-type restriction, checked during
compilation rather than at the device compiler: the bitwise binary operators and
shifts are integer-only, `te.mull` is int32/uint32, `te.madd` and `te.leaky_relu`
and `te.axpy` are half/bfloat16/float or half/float as their upstream traits say,
while `te.mula` also admits the 16- and 32-bit integers and `te.iota` accepts the
signed integers only. A register shift must be the signed integer of the same
width as its input, so `uint8` shifted by `int8` is accepted and `uint32` shifted
by `uint32` is rejected with a diagnostic.

A new gate, `test_register_vector_coverage.py`, parses the devkit's
`experimental/arch/vector` declarations and fails when one has no te
classification, so this surface cannot silently drift again.

`te.reduce_sum`, `te.reduce_max` and `te.reduce_min` reduce a whole UB tensor
down to a single value. Only the first element of the destination is written:
for `reduce_sum` the lane 0 total, for the extrema the extreme value. `scope`
selects `"element"`, which yields one total, or `"datablock"`, which keeps one
partial per 32-byte block in the first eight elements instead - a 64-element
float input therefore produces eight block sums that add back up to the element
total. `te.reduce_sum` may widen, so int16 to int32 and uint16 to uint32
accumulate in the destination's width; the extrema require matching element
types. The scope upstream calls `pair` is not bound, because it reduces two
halves of a register pair and te has no pair-valued tensor.

`te.muls_cast` is the one op that scales by a scalar *and* narrows the element
type: `dst = half(src * scale)`. It is float-to-half only, which is the whole of
`supports_muls_cast_v`, so the destination must be a half view and the source a
float view. The conversion leaves its eight results in the even lanes of a
sixteen-lane half register, so the emitted helper deinterleaves the register
against itself to compact them before storing.

`te.make_mask` and `te.none_mask` write a register mask out to a packed uint32
view - the eight words a 256-bit mask register occupies, which is the only
tensor form a mask takes. `pattern` selects the lane pattern, and a float lane
covers one nibble of the bitmap, so `all` fills every word with `0x11111111`
while `half` fills four. `te.select_` is the one Vector op whose condition is a
mask rather than a data register: it takes that packed view as `cond` and picks
`src0` where the bit is set. It carries a trailing underscore because
`te.select` is already the CuTe-style mode projection, the same reason `abs` is
exported as `abs_`.

`te.add_carry` and `te.sub_carry` are the one arithmetic pair with two results
of different kinds: the sum or difference goes to a data view and the carry or
borrow to a packed mask view, in the same eight-words-per-register layout
`te.make_mask` writes. Both are int32/uint32 only, which is the whole of
`supports_carry_v`. Their polarity differs and the difference is easy to get
backwards: `te.add_carry` sets a bit when the sum overflows, while
`te.sub_carry` sets one when the difference does *not* borrow.

`te.expand` is the reverse pairing of `te.select_`: it reads a packed mask and
writes per-lane prefix counts, so position `i` of the destination counts the set
mask bits before `i` and the first lane is always zero. A destination of 64
lanes under the `half` pattern therefore counts 0 to 31 and then stays at 32.

`te.pack` and `te.unpack` halve and double the element width, one element per
element: `pack` keeps the low bits of each source element (uint16 or int16 to
uint8, uint32 or int32 to uint16, and the destination is unsigned even from a
signed source), while `unpack` widens with a sign or zero extension. Both bind
`part="low"` only. The `high` half addresses the far half of a register rather
than of the tensor - `pack high` leaves the destination untouched and
`unpack high` reads one register further into the source - which the dense
two-view contract has no way to describe, so the verifier rejects it.

`te.move(dst, src, cond)` copies the elements `cond` selects from `src` into
`dst` and leaves every other destination element alone, so unlike `te.select_`
it is a merge rather than a choice between two sources - the destination is read
as well as written.

`te.fill_` is the register-level scalar broadcast from
`arch/vector/data_padding.h`: every lane takes the same value. It carries a
trailing underscore because `te.fill` is already the L1/Cube-side fill, which
takes fill parameters and writes a different memory space - the same
disambiguation `abs_` and `select_` use.

The layout algebra gains `te.coshape`, the codomain extent
`sum((shape[i] - 1) * |stride[i]|)` that the devkit computes per mode - the same
sum as `te.cosize` without its trailing element, so a single-element layout has
a coshape of zero. `te.squeeze` drops rank-1 modes by index or by pattern and
keeps every other mode as it was, which is the counterpart of `te.flatten`:
flatten merges modes, squeeze removes them.

`te.get_sub_block_id` and `te.get_sub_block_num` join the flat facade alongside
`te.get_vf_len` and `te.get_phy_buf_addr`. They were already reachable through
the submodule; the export is what makes them part of the documented surface.

The coverage gate now sweeps all five devkit areas - `tensor/`, `algorithm/`,
`arch/`, `atom/` and `experimental/` - rather than the register-vector headers
alone, so a name added anywhere in the Tensor API fails the suite until it has
a te spelling or a recorded reason.

`te.compress` keeps the lanes the mask selects and packs them into the low
positions in their original order, zero-filling the rest, so the destination
keeps the source's shape and only the positions move. The register it returns
still carries the source mask, which is a trap: storing it unchanged writes the
compacted values straight back where they came from and the call measures as a
no-op. The emitted helper overrides the mask with an all-lanes one, so an input
of 64 elements with one lane in four selected yields 16 compacted values
followed by 48 zeros.

`te.histograms` accumulates a bin histogram of a uint8 view into a uint16 one.
The destination is an accumulator - it is read as well as written - so clear it
before the first call. `mode="frequency"` counts occurrences and
`mode="cumulative"` reports how many source elements are at most each value.

`half` selects a value range rather than a half of the register, which is what
the underlying `bin0` / `bin1` names encode: `half="low"` bins values 0-127 at
index `value` and `half="high"` bins values 128-255 at index `value - 128`, so a
run of 130 and 200 is counted by `high` as bins 2 and 72 and ignored entirely by
`low`.

`te.move_mask` extracts one data block of a uint32 or uint16 view and expands it
into a packed mask: `offset` selects the block (8 bytes for uint32, 16 for
uint16, so 32 or 16 blocks respectively), and each selected source bit occupies
a whole nibble of the result rather than one bit - source bit `k` lands at
nibble `k % 8` of word `k / 8`, set to `0xF`. That makes it the inverse of
`te.compress`, which reads one element per nibble.
