# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ast
import inspect
import re
import textwrap
import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, get_args, get_origin
from typing_extensions import ParamSpec

from asc.language.core.constexpr import ConstExpr, require_constexpr
from asc.common.compat import get_annotations

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class FunctionLocation:
    filename: str = "<source>"
    line_offset: int = 0


class Function(Generic[P, T]):
    fn: Callable[P, T]
    node: ast.FunctionDef
    location: FunctionLocation
    src: Optional[List[str]]

    def __init__(self, fn: Callable[P, T]):
        if not callable(fn):
            raise TypeError(f"{fn.__class__.__name__} instance is not callable")
        self.fn = fn
        self.node = self.get_function_node(fn)
        self.location = self.get_location(fn)

        self.raw_src, self.starting_line_number = self.get_source_lines(fn)
        if self.starting_line_number is not None:
            self.location.line_offset = self.starting_line_number - 1
        self.src = "".join(self.raw_src).splitlines()

        self.fn_name = self.get_full_name(fn)
        src_temp = textwrap.dedent("".join(self.raw_src))
        self.src_without_decorator = src_temp[re.search(r"^def\s+\w+\s*\(", src_temp, re.MULTILINE).start():]
        self.hash = None

        self.used_global_vals: Dict[Tuple[str, int], Tuple[Any, Dict[str, Any]]] = {}

        # reuse docs of wrapped function
        self.__doc__ = fn.__doc__
        self.__name__ = fn.__name__
        self.__qualname__ = fn.__qualname__
        self.__globals__ = fn.__globals__
        self.__module__ = fn.__module__

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        return self.fn(*args, **kwargs)

    @property
    def cache_key(self):
        # NOTE: hash should be attribute of `self`
        if self.hash is None:
            # Set a placeholder hash to break recursion in case the function
            # transitively calls itself. The full hash is set after.
            self.hash = f"recursion:{self.fn_name}"
            try:
                nonlocals = inspect.getclosurevars(self.fn).nonlocals
                from .dependencies_finder import DependenciesFinder
                # A closure variable always shadows its same-named global inside the function body,
                # so names captured from enclosing scopes must not be visible through the globals
                # mapping; otherwise the dependency finder would resolve them to the global value.
                globals_ = {name: value for name, value in self.__globals__.items() if name not in nonlocals}
                dependencies_finder = DependenciesFinder(
                    name_=self.fn_name,
                    globals_=globals_,
                    nonlocals_=nonlocals,
                    src_=self.src_without_decorator,
                )

                dependencies_finder.visit(self.parse())
                self.hash = dependencies_finder.ret + str(self.starting_line_number)
                self.used_global_vals = dict(sorted(dependencies_finder.used_global_vals.items()))

                self.hash += str([(name, val)
                                  for (name, _), (val, _) in self.used_global_vals.items()
                                  if isinstance(val, ConstExpr)])
                self.hash = hashlib.sha256(self.hash.encode("utf-8")).hexdigest()
            except Exception:
                self.hash = None
                self.used_global_vals = {}
                raise
        return self.hash

    @staticmethod
    def get_function_node(fn: Callable) -> ast.FunctionDef:
        source = inspect.getsource(fn)
        source = textwrap.dedent("".join(source))
        def_match = re.search(r"^def\s+\w+\s*\(", source, re.MULTILINE)
        decorator_line_offset = source[:def_match.start()].count('\n')
        source = source[def_match.start():]
        node = ast.parse(source)
        if not isinstance(node, ast.Module) or len(node.body) != 1:
            raise RuntimeError("Unexpected function definition, must be ast.Module node with a single child")
        def_node = node.body[0]
        if not isinstance(def_node, ast.FunctionDef):
            raise TypeError(f"JIT compilation is applicable to functions only, got {def_node.__class__.__name__}")
        ast.increment_lineno(def_node, decorator_line_offset)
        return def_node

    @staticmethod
    def get_location(fn: Callable) -> FunctionLocation:
        code = fn.__code__
        return FunctionLocation(code.co_filename, code.co_firstlineno)

    @staticmethod
    def get_source_lines(fn: Callable) -> Optional[Tuple[List[str], int]]:
        try:
            lines, lnum = inspect.getsourcelines(fn)
            return lines, lnum
        except OSError:
            return None

    @staticmethod
    def get_full_name(fn: Callable) -> str:
        return f"{fn.__module__}.{fn.__qualname__}"

    @staticmethod
    def split_args(args: Dict[str, Any], annotations: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, ConstExpr]]:
        runtime_args: Dict[str, Any] = {}
        constexprs: Dict[str, ConstExpr] = {}
        for name, value in args.items():
            ann_type = annotations.get(name, object)
            if isinstance(value, ConstExpr):
                constexprs[name] = value
            # A caller module that uses `from __future__ import annotations` hands
            # us the annotation source text rather than the object, so issubclass
            # would be called on a str. Such a parameter cannot be a generated
            # ConstExpr[T] (that needs the evaluated type), so it is runtime.
            elif isinstance(ann_type, str):
                runtime_args[name] = value
            elif issubclass(get_origin(ann_type) or ann_type, ConstExpr):
                ann_args = get_args(ann_type)
                if len(ann_args) != 0:
                    require_constexpr(value, *ann_args, arg_name=name)
                constexprs[name] = ConstExpr(value)
            else:
                runtime_args[name] = value
        return runtime_args, constexprs

    def get_constexpr_args(self) -> Set[str]:
        annotations = get_annotations(self.fn)
        constexpr_args = set()
        for name in inspect.signature(self.fn).parameters:
            annotation = annotations.get(name, object)
            annotation_origin = get_origin(annotation)
            if annotation_origin is not None:
                is_constexpr = issubclass(annotation_origin, ConstExpr)
            else:
                is_constexpr = isinstance(annotation, type) and issubclass(annotation, ConstExpr)
            if is_constexpr:
                constexpr_args.add(name)
        return constexpr_args

    def compute_globals(self) -> Dict[str, Any]:
        globals = self.fn.__globals__
        closure = self.fn.__closure__
        if closure is None:
            return globals
        globals = globals.copy()
        for name, cell in zip(self.fn.__code__.co_freevars, closure):
            globals[name] = cell.cell_contents
        return globals

    # we do not parse `src` in the constructor because
    # the user might want to monkey-patch self.src dynamically.
    # Our unit tests do this, for example.
    def parse(self):
        tree = ast.parse(self.src_without_decorator)
        if not isinstance(tree, ast.Module):
            raise TypeError("tree must be type of ast.Module")
        if len(tree.body) != 1:
            raise ValueError("the length of tree.body must be 1")
        if not isinstance(tree.body[0], ast.FunctionDef):
            raise TypeError("tree.body[0] must be type of ast.FunctionDef")
        return tree
