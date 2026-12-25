# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pickle
import inspect
from types import FunctionType
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, overload, Union

from pathlib import Path
import numpy as np

from ..codegen.function import Function, P, T
from ..codegen.function_visitor import CodegenOptions, CustomBuiltins, FunctionVisitor
from ..codegen.specialization import BaseArgType, PointerArgType, PlainArgType, Specialization, StructArgType, IRArgType
from ..common.compat import get_annotations, merge_dict
from ..language.core.constexpr import ConstExpr
from ..language.core.dtype import DataType, KnownTypes as KT
from ..language.core.struct import Struct
from .device_struct import DeviceStruct
from ..language.core.utils import global_builder
from ..lib import runtime as rt
from .._C import ir
from .compiler import CompileOptions, Compiler
from .kernel_meta import CompiledKernel, LaunchedKernel
from .launcher import LaunchOptions, Launcher
from .cache import get_cache_manager, get_file_cache_key, get_mem_cache_key

DT = TypeVar("DT")


@dataclass(frozen=True)
class CompilePrereqs:
    arg_types: Dict[str, BaseArgType]
    constexprs: Dict[str, ConstExpr]
    codegen_options: CodegenOptions
    compile_options: CompileOptions


class JITFunction(Function[P, T]):
    codegen: Type[FunctionVisitor] = FunctionVisitor
    compiler: Type[Compiler] = Compiler
    launcher: Type[Launcher] = Launcher

    def __init__(self, fn: Callable[P, T], **options):
        super().__init__(fn)
        clashed_args = self.get_clashed_args(fn)
        if clashed_args:
            raise RuntimeError("The following argument names conflict with JIT configuration options: " +
                               ", ".join(clashed_args))
        unknown_options = set(options).difference(self.get_config_keywords())
        if unknown_options:
            raise RuntimeError("The following option names are unknown: " + ", ".join(unknown_options))
        self.default_options: Dict[str, Any] = options
        self.launch_options = self.launcher.options_cls()
        self.kernel_cache: Dict[str, CompiledKernel] = {}

    def __getitem__(self, options: Union[int, tuple]) -> Callable[P, T]:
        if not isinstance(options, tuple):
            options = (options, )
        try:
            launch_options = self.launcher.options_cls(*options)
        except Exception as e:
            raise TypeError("Provided launch options are not supported") from e

        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            return self._run_with_options(launch_options, args, kwargs)

        return run

    @staticmethod
    def get_arg_type(value: Any) -> BaseArgType:
        if isinstance(value, bool):
            return PlainArgType(KT.bool_)
        if isinstance(value, int):
            return PlainArgType(KT.int_)
        if isinstance(value, float):
            return PlainArgType(KT.float_)
        if isinstance(value, np.ndarray):
            return PointerArgType(DataType(str(np.dtype(value.dtype))))
        if isinstance(value, np.generic):
            return PlainArgType(DataType(str(value.dtype)))
        if isinstance(value, DeviceStruct):
            return StructArgType(value.struct_type)
        if isinstance(value, Struct):
            return StructArgType(type(value))
        try:
            import torch
            if isinstance(value, torch.Tensor):
                dtype_str = str(value.dtype)
                dtype = DataType(dtype_str[6:] if dtype_str.startswith("torch.") else dtype_str)
                return PlainArgType(dtype) if value.dim() == 0 else PointerArgType(dtype)
        except ModuleNotFoundError:
            pass
        # Mock arguments
        if isinstance(value, MockTensor):
            return PointerArgType(value.dtype)
        if isinstance(value, MockValue):
            return PlainArgType(value.dtype)
        raise TypeError(f"Argument type in JIT function is not supported: {value.__class__.__name__}")

    @staticmethod
    def extract_kwargs(datacls: Type[DT], base_kwargs: Dict[str, Any]) -> DT:
        keywords = (f.name for f in fields(datacls))
        kwargs = {}
        for keyword in keywords:
            if keyword in base_kwargs:
                kwargs[keyword] = base_kwargs[keyword]
                del base_kwargs[keyword]
        return datacls(**kwargs)

    @staticmethod
    def create_context() -> ir.Context:
        context = ir.Context()
        context.disable_multithreading()
        ir.load_dialects(context)
        return context

    @staticmethod
    def get_arg_dtype(arg_type: BaseArgType) -> str:
        if isinstance(arg_type, PointerArgType):
            return str(arg_type.dtype)
        if isinstance(arg_type, PlainArgType):
            return str(arg_type.dtype)
        if isinstance(arg_type, IRArgType):
            return str(arg_type.py_type)
        if isinstance(arg_type, StructArgType):
            return str(arg_type.py_type)
        raise NotImplementedError(f"Not implemented for {arg_type.__class__.__name__}")

    @classmethod
    def get_clashed_args(cls, fn: Callable) -> List[str]:
        keywords = set(cls.get_config_keywords())
        signature = inspect.signature(fn)
        keywords.intersection_update(signature.parameters)
        return list(keywords)

    @classmethod
    def get_config_keywords(cls) -> List[str]:
        attr = "_config_keywords"
        cached_keywords = cls.__dict__.get(attr, None)
        if cached_keywords is not None:
            return cached_keywords
        keywords = []
        for datacls in cls.codegen.options_cls, cls.compiler.options_cls, cls.launcher.options_cls:
            keywords.extend(f.name for f in fields(datacls))
        setattr(cls, attr, keywords)
        return keywords

    def create_compile_prereqs(self, *args: P.args, **kwargs: P.kwargs) -> Tuple[CompilePrereqs, Tuple[Any, ...]]:
        kwargs = merge_dict(self.default_options, kwargs)
        codegen_options = self.extract_kwargs(self.codegen.options_cls, kwargs)
        compile_options = self.extract_kwargs(self.compiler.options_cls, kwargs)
        bound_args = self._get_signature().bind(*args, **kwargs)
        bound_args.apply_defaults()
        annotations = get_annotations(self.fn)
        runtime_args, constexprs = self.split_args(bound_args.arguments, annotations)
        arg_types = self.infer_runtime_arg_types(runtime_args, annotations)
        prereqs = CompilePrereqs(arg_types, constexprs, codegen_options, compile_options)
        return prereqs, self.expand_launch_args(runtime_args, arg_types)

    def _gen_cache_factors(self, prereqs: CompilePrereqs) -> str:
        cache_factors = []
        separator = ";"

        key = separator.join([f"{name}={val}" for name, val in vars(prereqs.codegen_options).items()])
        cache_factors.append(key)
        key = separator.join([f"{name}={val}" for name, val in vars(prereqs.compile_options).items()])
        cache_factors.append(key)
        key = separator.join([f"{name}={repr(val)}" for name, val in prereqs.constexprs.items()])
        cache_factors.append(key)
        key = separator.join(
            [f"{name}={val.__class__.__name__}:{self.get_arg_dtype(val)}" for name, val in prereqs.arg_types.items()])
        cache_factors.append(key)
        key = f"fn_name={self.fn_name};soc_version={rt.get_soc_version().value}"
        cache_factors.append(key)
        separator = "__"
        cache_factors = separator.join(cache_factors)
        return cache_factors

    def _compile_and_cache(self, prereqs: CompilePrereqs) -> Tuple[CompiledKernel, Optional[str]]:
        if prereqs.compile_options.always_compile:
            kernel = self._compile_kernel(prereqs)
            return kernel, None
        return self._cache_kernel(prereqs)

    def _compile_kernel(self, prereqs: CompilePrereqs) -> CompiledKernel:
        mod = self._run_codegen(Specialization(prereqs.arg_types, prereqs.constexprs), prereqs.codegen_options)
        return self._run_compiler(mod, prereqs.compile_options)

    def _cache_kernel(self, prereqs: CompilePrereqs) -> Tuple[CompiledKernel, str]:
        cache_factors = self._gen_cache_factors(prereqs)
        mem_cache_key = get_mem_cache_key(cache_factors)
        kernel = self.kernel_cache.get(mem_cache_key, None)
        if kernel is not None:
            return kernel, mem_cache_key
        file_cache_key = get_file_cache_key(self.cache_key, cache_factors)
        file_cache_manager = get_cache_manager(file_cache_key)
        kernel_file_name = self.fn.__name__ + ".o"
        cached_kernel_file = file_cache_manager.get_file(kernel_file_name)
        if cached_kernel_file is not None:
            dst = Path(cached_kernel_file)
            with open(dst, 'rb') as file:
                kernel = pickle.load(file)
        else:
            kernel = self._compile_kernel(prereqs)
            kernel_bin = pickle.dumps(kernel)
        if cached_kernel_file is None:
            file_cache_manager.put(kernel_bin, kernel_file_name)
            self.kernel_cache[mem_cache_key] = kernel
        return kernel, mem_cache_key

    def _run_codegen(self, spec: Specialization, options: CodegenOptions) -> ir.ModuleOp:
        self.context = self.create_context()
        if not options.ir_multithreading:
            self.context.disable_multithreading()
        try:
            global_builder.set_ir_builder(self.context)
            visitor = self.codegen(self.src, spec, self.compute_globals(), self.location, options, is_kernel=True)
            visitor.visit(self.node)
            return global_builder.get_ir_module()
        finally:
            global_builder.teardown()

    def _run_compiler(self, mod: ir.ModuleOp, options: CompileOptions) -> CompiledKernel:
        compiler = self.compiler(options)
        return compiler.run(mod, self.fn.__name__)

    def _run_launcher(self, kernel: CompiledKernel, options: LaunchOptions, runtime_args: Tuple[Any],
                      mem_cache_key: Optional[str]) -> None:
        enable_cache = mem_cache_key is not None

        def save_launched_kernel(handle: rt.Function) -> None:
            if enable_cache:
                self.kernel_cache[mem_cache_key] = LaunchedKernel.from_compiled(kernel, handle)

        launcher = self.launcher(options)
        launcher.run(kernel, self.fn.__name__, runtime_args, not enable_cache, save_launched_kernel)

    @staticmethod
    def _signature_mapping_matches(current: Optional[dict], snapshot: dict) -> bool:
        if current is None:
            return not snapshot
        return len(current) == len(snapshot) and all(key in snapshot and snapshot[key] is value
                                                     for key, value in current.items())

    def _get_signature(self) -> inspect.Signature:
        fn = self.fn
        # Custom function attributes can affect inspect.signature (e.g. wrapped
        # functions, explicit signatures, text signatures or partial methods).
        # Keep their original inspection behavior instead of caching them.
        if type(fn) is not FunctionType:
            return inspect.signature(fn)
        attributes = fn.__dict__
        if type(attributes) is not dict or attributes:
            return inspect.signature(fn)
        code, defaults = fn.__code__, fn.__defaults__
        kwdefaults, annotations = fn.__kwdefaults__, fn.__annotations__
        if ((defaults is not None and type(defaults) is not tuple)
                or (kwdefaults is not None and type(kwdefaults) is not dict) or type(annotations) is not dict):
            return inspect.signature(fn)
        if ((kwdefaults and any(type(key) is not str for key in kwdefaults))
                or any(type(key) is not str for key in annotations)):
            return inspect.signature(fn)
        cached = getattr(self, "_signature_cache", None)
        if (cached is not None and cached[0] is fn and cached[1] is code and cached[2] is defaults
                and self._signature_mapping_matches(kwdefaults, cached[3])
                and self._signature_mapping_matches(annotations, cached[4])):
            return cached[5]
        # Capture metadata before parsing. Changes made while parsing must not
        # pair an old signature with a new snapshot and hide cache invalidation.
        kwdefaults_snapshot = {} if kwdefaults is None else kwdefaults.copy()
        annotations_snapshot = annotations.copy()
        signature = inspect.signature(fn)
        current_kwdefaults, current_annotations = fn.__kwdefaults__, fn.__annotations__
        if (self.fn is fn and fn.__dict__ is attributes and not attributes and fn.__code__ is code
                and fn.__defaults__ is defaults and (current_kwdefaults is None or type(current_kwdefaults) is dict)
                and type(current_annotations) is dict
                and (not current_kwdefaults or all(type(key) is str for key in current_kwdefaults))
                and all(type(key) is str for key in current_annotations)
                and self._signature_mapping_matches(current_kwdefaults, kwdefaults_snapshot)
                and self._signature_mapping_matches(current_annotations, annotations_snapshot)):
            self._signature_cache = (fn, code, defaults, kwdefaults_snapshot, annotations_snapshot, signature)
        else:
            self._signature_cache = None
        return signature

    def infer_runtime_arg_types(self, runtime_args: Dict[str, Any], annotations: Dict[str,
                                                                                      Any]) -> Dict[str, BaseArgType]:
        return {name: self.get_arg_type(value) for name, value in runtime_args.items()}

    def expand_launch_args(self, runtime_args: Dict[str, Any], arg_types: Dict[str, BaseArgType]) -> Tuple[Any, ...]:
        return tuple(runtime_args.values())

    def _run(self, *args: P.args, **kwargs: P.kwargs) -> T:
        return self._run_with_options(self.launch_options, args, kwargs)

    def _run_with_options(self, launch_options: LaunchOptions, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> T:
        prereqs, runtime_args = self.create_compile_prereqs(*args, **kwargs)
        kernel, mem_cache_key = self._compile_and_cache(prereqs)
        self._run_launcher(kernel, launch_options, runtime_args, mem_cache_key)


@overload
def jit(fn: Callable[P, T]) -> JITFunction[P, T]:
    """Instantiate JIT function without additional options"""
    ...


@overload
def jit(**options) -> Callable[[Callable[P, T]], JITFunction[P, T]]:
    """Instantiate JIT function and provide options (see CodegenOptions, CompileOptions, LaunchOptions)"""
    """for example, use @jit(debug = True) to pass True to CompileOptions.debug"""
    ...


_jit_factories = []


def register_jit_factory(factory):
    """Register ``factory(fn, options) -> JITFunction | None``.

    Extensions install their own decorator choice here. The mainline ``jit``
    does not import any concrete extension.
    """
    _jit_factories.append(factory)


def jit(fn: Optional[Callable[P, T]] = None, **options):
    """Decorate a Python function as an Ascend kernel entry (``@asc.jit``).

    This is the PyAsc counterpart of declaring a kernel with
    ``extern "C" __global__ __aicore__`` in Ascend C. The decorated function is
    lowered to Ascend C, compiled by the BiSheng compiler, and launched on the
    device.

    Keyword arguments are fields of :class:`~asc.CodegenOptions`,
    :class:`~asc.CompileOptions`, and :class:`~asc.LaunchOptions`.
    For example, ``@asc.jit(debug=True)`` forwards ``debug`` to
    :class:`~asc.CompileOptions`. Launch configuration is passed in
    brackets: ``kernel[core_num](...)`` or ``kernel[core_num, stream](...)``.

    Args:
        fn: Function to decorate. If omitted, a decorator with ``options`` is returned.
        **options: Codegen, compile, and launch options.
    """
    from ..language.basic.debug import device_assert, device_print
    from ..language.core.range import range as asc_range
    custom_builtins = CustomBuiltins({"assert": device_assert, "print": device_print, "range": asc_range})
    options.setdefault("custom_builtins", custom_builtins)

    def decorator(fn: Callable[P, T]) -> JITFunction[P, T]:
        for factory in _jit_factories:
            chosen = factory(fn, options)
            if chosen is not None:
                return chosen
        return JITFunction(fn, **options)

    if fn is None:
        return decorator
    return decorator(fn)


class MockTensor:

    def __init__(self, dtype: DataType):
        self.dtype = dtype


class MockValue:

    def __init__(self, dtype: DataType):
        self.dtype = dtype
