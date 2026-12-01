# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor layer — LocalTensor, GlobalTensor, and make_tensor factory.

Aligns with the snake-case ``asc::te`` tensor types produced by
``make_tensor`` (a pointer plus a layout, on GM or on-chip memory).
"""

from __future__ import annotations

from typing import Any, Optional, Union

from ._dispatch import emit, has_backend
from .atom import CacheMode
from .dtype import as_dtype
from .layout import Layout, make_dn_ext_layout, make_frame_layout, make_layout, make_nd_ext_layout
from .memory import AddressSpace, Pointer, ViewEngine, make_gm_mem_ptr
from .typing import is_int_tuple_like, is_pointer, is_tensor

# -- LocalTensor ---------------------------------------------------------------


class LocalTensor:
    """A tensor view over local (on-chip) memory.

    AscendC equivalent: LocalTensor<TensorAttribute<ViewEngine<Iterator>, LayoutType>>

    Composes a ViewEngine (wrapping a Pointer) with a Layout descriptor.
    Used for UB, L1, L0A, L0B, L0C, BiasTable, and Fixpipe Buffer tensors.
    """

    _te_kind = "tensor"

    def __init__(self, ptr: Union[Pointer, ViewEngine], layout: Layout):
        if isinstance(ptr, Pointer):
            self._engine = ViewEngine(ptr)
        elif isinstance(ptr, ViewEngine):
            self._engine = ptr
        else:
            raise TypeError(f"Expected Pointer or ViewEngine, got {type(ptr)}")

        if not isinstance(layout, Layout):
            raise TypeError(f"Expected Layout, got {type(layout)}")

        self._layout = layout

    # -- read-only properties --------------------------------------------------

    @property
    def engine(self) -> ViewEngine:
        """Return the ViewEngine.

        AscendC equivalent: Engine()
        """
        return self._engine

    @property
    def layout(self) -> Layout:
        """Return the Layout.

        AscendC equivalent: Layout()
        """
        return self._layout

    @property
    def data(self) -> Pointer:
        """Return the underlying data pointer.

        AscendC equivalent: Data()
        """
        return self._engine.ptr

    @property
    def shape(self) -> tuple:
        """Return the tensor shape.

        AscendC equivalent: Shape()
        """
        return self._layout.shape

    @property
    def stride(self) -> tuple:
        """Return the tensor stride.

        AscendC equivalent: Stride()
        """
        return self._layout.stride

    @property
    def dtype(self) -> str:
        """Return the element dtype string (canonical C++ spelling, e.g. 'half').

        AscendC equivalent: elementType of the underlying Iterator.
        """
        return self._engine.dtype

    @property
    def engine_name(self) -> str:
        """Return the hardware memory engine name string (e.g. 'UB', 'L0A').

        AscendC equivalent: the location::<engine> template argument of make_mem_ptr.
        """
        return self._engine.engine.value

    @property
    def ptr_name(self) -> str:
        """Return the C++ symbol name of the underlying memory pointer."""
        return self.data.name

    # -- query methods ---------------------------------------------------------

    def size(self) -> int:
        """Return the logical element count.

        AscendC equivalent: Size()
        """
        return self._layout.size

    def capacity(self) -> int:
        """Return the total memory capacity (may exceed size for non-contiguous).

        AscendC equivalent: Capacity()
        """
        return self._layout.capacity

    def slice(self, coord, info):
        """Return a tensor view sliced by coord and shape/info.

        AscendC equivalent: slice(tensor, make_coord(...), make_shape(...))
        """
        return TensorSlice(self, coord, info)

    def __getitem__(self, key):
        return _getitem_slice(self, key)

    def mark_layout_dynamic(self, leading_dim: Optional[int] = None):
        """Return a tensor whose layout is marked fully dynamic (CuTe ``mark_layout_dynamic``)."""
        from .layout import mark_layout_dynamic
        return mark_layout_dynamic(self, leading_dim=leading_dim)

    def mark_compact_shape_dynamic(self, mode: int, stride_order=None, divisibility: int = 1):
        """Return a tensor with one compact mode marked dynamic."""
        from .layout import mark_compact_shape_dynamic
        return mark_compact_shape_dynamic(self, mode, stride_order=stride_order, divisibility=divisibility)

    def __repr__(self):
        return (f"LocalTensor(dtype={self.dtype}, engine={self.engine_name}, "
                f"ptr={self.ptr_name}, layout={self._layout})")


# -- GlobalTensor --------------------------------------------------------------


class GlobalTensor(LocalTensor):
    """A tensor view over Global Memory (GM/HBM/DDR).

    AscendC equivalent: GlobalTensor<...>

    Supports L2 cache hint configuration.
    """

    def __init__(self, ptr: Union[Pointer, ViewEngine], layout: Layout):
        super().__init__(ptr, layout)
        if self.engine_name != "GM":
            raise ValueError(f"GlobalTensor requires GM engine, got {self.engine_name}")
        self._l2_cache_hint: Optional[CacheMode] = None

    def set_l2_cache_hint(self, mode: CacheMode) -> None:
        """Record an L2 cache hint for this GM tensor.

        AscendC equivalent: GlobalTensor::SetL2CacheHint(CacheMode). Only GlobalTensor
        exposes this (LocalTensor does not). On the host descriptor this records the hint
        for inspection; the JIT TeTensor path emits the actual ``SetL2CacheHint`` call.
        """
        if not isinstance(mode, CacheMode):
            raise TypeError(f"set_l2_cache_hint expects a CacheMode, got {type(mode)}")
        self._l2_cache_hint = mode

    @property
    def l2_cache_hint(self) -> Optional[CacheMode]:
        """Return the recorded L2 cache hint (or None if unset)."""
        return self._l2_cache_hint

    def slice(self, coord, info):
        """Return a GM tensor view sliced by coord and shape/info.

        A slice of a GM tensor is still GM, so it keeps the L2 cache-hint API (a plain
        TensorSlice would drop it).
        """
        return GlobalTensorSlice(self, coord, info)

    __getitem__ = LocalTensor.__getitem__

    def __repr__(self):
        return (f"GlobalTensor(dtype={self.dtype}, engine=GM, "
                f"ptr={self.ptr_name}, layout={self._layout})")


# -- Tensor slice view ----------------------------------------------------------


class TensorSlice(LocalTensor):
    """A tensor view produced by ``asc::te::slice``.

    The slice keeps a link to its parent tensor so code generators can emit
    ``slice(parent, make_coord(...), make_shape(...))`` instead of materializing a
    new buffer.

    AscendC equivalent: the result of slice(tensor, coord, shape).
    """

    def __init__(self, parent: LocalTensor, coord, info):
        """Create a TensorSlice view over parent at coord with shape info."""
        self._parent = parent
        self._coord = tuple(coord)
        self._slice_shape = tuple(info)
        layout = _make_slice_layout(parent.layout, self._slice_shape)
        super().__init__(parent.engine, layout)

    @property
    def parent(self) -> LocalTensor:
        """Return the parent LocalTensor from which this slice was taken."""
        return self._parent

    @property
    def coord(self) -> tuple:
        """Return the logical coordinate at which the slice begins."""
        return self._coord

    @property
    def slice_shape(self) -> tuple:
        """Return the shape of this slice view."""
        return self._slice_shape

    def __repr__(self):
        return (f"TensorSlice(parent={self._parent.ptr_name}, coord={self._coord}, "
                f"shape={self._slice_shape})")


class GlobalTensorSlice(TensorSlice):
    """A slice of a GlobalTensor — a GM view that keeps the L2 cache-hint API.

    A plain TensorSlice subclasses LocalTensor and therefore drops set_l2_cache_hint /
    l2_cache_hint, which GlobalTensor exposes; this subclass re-exposes them (reusing
    GlobalTensor's implementations) so slicing a GM tensor stays a GM tensor.
    """

    def __init__(self, parent: "GlobalTensor", coord, info):
        super().__init__(parent, coord, info)
        self._l2_cache_hint = parent.l2_cache_hint

    set_l2_cache_hint = GlobalTensor.set_l2_cache_hint
    l2_cache_hint = GlobalTensor.l2_cache_hint


def _is_jit_tensor(value) -> bool:
    """True for a structured JIT tensor without importing the MLIR wrapper module."""
    return is_tensor(value) and not isinstance(value, LocalTensor)


def _is_jit_pointer(value) -> bool:
    """True for a structured JIT pointer without importing the MLIR wrapper module."""
    return is_pointer(value) and not isinstance(value, Pointer)


def _is_static_flat_shape(value) -> bool:
    return all(isinstance(v, int) for v in value)


def _parse_tensor_slice_key(key):
    """Parse ``tensor[coord, shape]`` or two static/traced Python slices."""
    from .errors import UnsupportedFeatureError

    def valid_bound(value):
        if isinstance(value, int):
            return True
        if not has_backend() or not callable(getattr(value, "to_ir", None)):
            return False
        try:
            return str(value.to_ir().type) == "i32"
        except (AttributeError, TypeError):
            return False

    if key is Ellipsis or (isinstance(key, tuple) and Ellipsis in key):
        raise UnsupportedFeatureError(
            "asc.experimental.te tensor ellipsis indexing is not supported (static 2-D slices only)")
    if not isinstance(key, tuple):
        raise TypeError("tensor indexing requires a tuple of slices or (coord, shape)")
    if len(key) != 2:
        raise TypeError("tensor indexing requires exactly two modes: (coord, shape) or [slice, slice]")
    left, right = key
    if isinstance(left, tuple) and isinstance(right, tuple):
        return tuple(left), tuple(right)
    if isinstance(left, slice) and isinstance(right, slice):
        for part in (left, right):
            if part.start is not None and not valid_bound(part.start):
                raise UnsupportedFeatureError(
                    "asc.experimental.te tensor slice bounds must be integers or traced values inside @asc.jit")
            if part.stop is not None and not valid_bound(part.stop):
                raise UnsupportedFeatureError(
                    "asc.experimental.te tensor slice bounds must be integers or traced values inside @asc.jit")
            if part.start is None or part.stop is None or part.step not in (None, 1):
                raise UnsupportedFeatureError(
                    "asc.experimental.te tensor slices require explicit start/stop bounds and unit stride")
            if isinstance(part.start, int) and isinstance(part.stop, int):
                if part.start < 0 or part.stop < part.start:
                    raise ValueError("asc.experimental.te tensor slice bounds require 0 <= start <= stop")
        return (left.start, right.start), (left.stop - left.start, right.stop - right.start)
    raise TypeError("tensor indexing accepts (coord, shape) or two Python slices")


def _validate_static_slice_bounds(tensor, coord, info) -> None:

    def components(value):
        if is_int_tuple_like(value):
            return tuple(value.entries)
        return tuple(value) if isinstance(value, (tuple, list)) else None

    coord = components(coord)
    info = components(info)
    if coord is None or info is None:
        return
    if len(coord) != len(info):
        raise ValueError("slice coordinate and shape rank must match")
    for start, extent in zip(coord, info):
        if ((isinstance(start, int) and start < 0) or (isinstance(extent, int) and extent < 0)):
            raise ValueError("slice coordinates and extents must be non-negative")

    shape = components(getattr(tensor, "shape", None))
    logical_shape = components(getattr(getattr(tensor, "layout", None), "frame_args", None))
    if logical_shape is not None and len(logical_shape) == len(coord):
        shape = logical_shape
    if shape is None or len(shape) != len(coord):
        return

    def static_extent(mode):
        if isinstance(mode, int):
            return mode
        nested = components(mode)
        if nested is None or not all(isinstance(value, int) for value in nested):
            return None
        result = 1
        for value in nested:
            result *= value
        return result

    for start, extent, mode in zip(coord, info, shape):
        dimension = static_extent(mode)
        if dimension is None or not all(isinstance(value, int) for value in (start, extent)):
            continue
        if start + extent > dimension:
            raise IndexError(f"slice [{start}:{start + extent}] exceeds tensor extent {dimension}")


def _getitem_slice(tensor, key):
    coord, info = _parse_tensor_slice_key(key)
    _validate_static_slice_bounds(tensor, coord, info)
    if has_backend() and _is_jit_tensor(tensor):
        return emit("slice", tensor, coord, info)
    return tensor.slice(coord, info)


def _make_slice_layout(parent_layout: Layout, shape: tuple) -> Layout:
    if parent_layout.pattern is not None and _is_static_flat_shape(shape) and len(shape) == 2:
        return make_frame_layout(parent_layout.pattern, shape[0], shape[1], trait=parent_layout.trait)
    return Layout(shape, parent_layout.stride, pattern=parent_layout.pattern, trait=parent_layout.trait)


def slice_(tensor, coord, info):
    """Return a sliced tensor view (underscore avoids the ``slice`` builtin).

    ``coord`` is the origin and ``info`` is the view shape. Also reachable as
    ``tensor[m:m + 64, 0:K]`` or ``tensor[(coord), (shape)]``. Start and length
    must be non-negative and in-bounds. Host returns ``TensorSlice`` /
    ``GlobalTensorSlice``; inside ``@asc.jit`` this emits ``te.slice``.
    """
    _validate_static_slice_bounds(tensor, coord, info)
    if has_backend() and _is_jit_tensor(tensor):
        return emit("slice", tensor, coord, info)
    return tensor.slice(coord, info)


def make_single_batch_sub_tensor(tensor, batch_idx):
    """Extract a single-batch sub-tensor from a batched tensor (batch axis stripped).

    AscendC equivalent: MakeSingleBatchSubTensor(tensor, batchIdx). Offsets the engine
    pointer by ``batchStride * batchIdx`` and removes the leading batch mode from the
    layout (depth 5 → 4 for fractal, 3 → 2 for ND). Requires a batched (depth-3 or
    depth-5) layout, so it is only available on the JIT path — host batched layouts are
    not modeled by this DSL.
    """
    if has_backend() and _is_jit_tensor(tensor):
        return emit("make_single_batch_sub_tensor", tensor, batch_idx)
    from .errors import UnsupportedFeatureError
    raise UnsupportedFeatureError("make_single_batch_sub_tensor requires a batched tensor and an installed "
                                  "Tensor API tracing backend (@asc.jit)")


# -- Host DLPack / framework tensors -------------------------------------------


def _is_row_major(shape, stride) -> bool:
    expected = 1
    for extent, step in zip(reversed(shape), reversed(stride)):
        if extent == 1:
            continue
        if step != expected:
            return False
        expected *= extent
    return True


def inspect_host_tensor(obj) -> tuple[Any, tuple, tuple, str]:
    """Return ``(buffer, shape, stride_in_elements, dtype_name)`` for a host array."""
    host = getattr(obj, "_host_buffer", None)
    if host is not None and getattr(obj, "_te_kind", None) == "tensor":
        return host, tuple(obj.shape), tuple(obj.stride), obj.dtype
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            if obj.dim() == 0:
                raise TypeError("from_dlpack expects a non-scalar torch.Tensor")
            shape = tuple(int(v) for v in obj.shape)
            stride = tuple(int(v) for v in obj.stride())
            dtype_str = str(obj.dtype)
            dtype = dtype_str[6:] if dtype_str.startswith("torch.") else dtype_str
            return obj, shape, stride, dtype
    except ModuleNotFoundError:
        pass
    import numpy as np
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            raise TypeError("from_dlpack expects a non-scalar ndarray")
        item = int(obj.dtype.itemsize) or 1
        shape = tuple(int(v) for v in obj.shape)
        stride = tuple(int(s // item) for s in obj.strides)
        return obj, shape, stride, str(obj.dtype)
    if hasattr(obj, "__dlpack__"):
        import numpy as np
        return inspect_host_tensor(np.from_dlpack(obj))
    raise TypeError(f"from_dlpack expects a NumPy ndarray, torch.Tensor, or DLPack object, "
                    f"got {type(obj).__name__}")


def from_dlpack(obj, *, layout: Optional[Layout] = None, dtype=None):
    """Wrap a NumPy / torch / DLPack tensor as a host GM ``GlobalTensor`` (CuTe ``from_dlpack``).

    Rank-2 row-major arrays default to ``make_nd_ext_layout`` so they route through
    Cube GM copies; packed column-major matrices use ``make_dn_ext_layout``.
    Other views keep their actual shape and strides in a generic layout. This
    does not imply that every native copy operation accepts arbitrary strides.
    The original buffer is stored on ``_host_buffer`` for launch.

    ``dtype`` optionally reinterprets equal-width elements without converting
    their bits, for example uint16 storage containing bfloat16 values. Different
    element widths require an explicit host view before wrapping the buffer.
    """
    buf, shape, stride, storage_dtype = inspect_host_tensor(obj)
    if dtype is None:
        dtype = storage_dtype
    elif as_dtype(dtype).width_bits != as_dtype(storage_dtype).width_bits:
        raise ValueError("dtype reinterpretation requires the same element width as host storage")
    if not isinstance(dtype, str):
        dtype = getattr(dtype, "cpp", None) or getattr(dtype, "name", str(dtype))
    if layout is None:
        if len(shape) == 2 and _is_row_major(shape, stride):
            layout = make_nd_ext_layout(shape[0], shape[1])
        elif len(shape) == 2 and _is_row_major(tuple(reversed(shape)), tuple(reversed(stride))):
            layout = make_dn_ext_layout(shape[0], shape[1])
        else:
            layout = make_layout(shape, stride=stride)
    tensor = make_tensor(make_gm_mem_ptr(getattr(obj, "__name__", "dlpack"), dtype), layout)
    tensor._host_buffer = buf
    from .core import is_static
    if is_static(layout):
        tensor._host_layout = layout
    return tensor


def host_tensor_buffer(obj):
    """Return the launchable memory object for a ``from_dlpack`` tensor or raw array."""
    host = getattr(obj, "_host_buffer", None)
    return obj if host is None else host


# -- Tensor factory ------------------------------------------------------------


def make_tensor(ptr: Union[Pointer, ViewEngine], layout, stride=None):
    """Build a tensor from a pointer and a layout, or from a shape and stride.

    A GM pointer yields :class:`GlobalTensor`; any on-chip engine yields
    :class:`LocalTensor`. Inside ``@asc.jit`` this emits ``te.make_tensor``.

    AscendC equivalent: ``make_tensor(iter, args...)``, whose trailing arguments
    are forwarded to ``make_layout``. ``make_tensor(ptr, shape)`` and
    ``make_tensor(ptr, shape, stride)`` are therefore the same as passing a
    layout built from them.
    """
    from .layout import is_layout, make_layout

    if not is_layout(layout):
        if layout is None:
            raise TypeError("make_tensor requires a layout, or a shape and optional stride")
        layout = make_layout(layout, stride=stride)
    elif stride is not None:
        raise TypeError("make_tensor: pass either a layout, or a shape and stride, not both")

    if has_backend() and _is_jit_pointer(ptr):
        return emit("make_tensor", ptr, layout)

    engine = ptr.engine if isinstance(ptr, (Pointer, ViewEngine)) else None
    if engine is None:
        raise TypeError(f"ptr must be Pointer or ViewEngine, got {type(ptr)}")

    if engine == AddressSpace.gm:
        return GlobalTensor(ptr, layout)
    return LocalTensor(ptr, layout)


__all__ = [
    "GlobalTensor",
    "GlobalTensorSlice",
    "LocalTensor",
    "TensorSlice",
    "from_dlpack",
    "make_single_batch_sub_tensor",
    "make_tensor",
    "slice_",
]
