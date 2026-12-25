# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Signature reuse preserves current master binding and launch behavior.

Uses unittest and a real JITFunction with its compiler/launcher boundary stubbed;
no compiler executable, simulator or device is required. Importing asc still
requires the project's native Python bindings.
"""

import functools
import inspect
import sys
import unittest
from unittest.mock import patch

import numpy as np

from asc.language.core.constexpr import ConstExpr
from asc.runtime.jit import JITFunction


def make_jit(fn):
    # Avoid source parsing and device configuration: only the binding path runs.
    instance = JITFunction.__new__(JITFunction)
    instance.fn = fn
    return instance


def binding_result(signature, args, kwargs):
    try:
        return ("ok", dict(signature.bind(*args, **kwargs).arguments))
    except TypeError as error:
        return ("error", str(error))


class SignatureCacheTests(unittest.TestCase):

    def assert_matches_live(self, kernel):
        self.assertEqual(kernel._get_signature(), inspect.signature(kernel.fn))

    def test_unchanged_function_is_parsed_once(self):

        def fn(a: int, b: float = 2.0):
            pass

        kernel = make_jit(fn)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            first = kernel._get_signature()
            self.assertIs(kernel._get_signature(), first)
            self.assertIs(kernel._get_signature(), first)
        self.assertEqual(parse.call_count, 1)

    def test_binding_results_and_errors_match_inspect(self):

        def positional(a, /, b=2, *, flag=False):
            pass

        def variadic(a, *args, **kwargs):
            pass

        cases = (((1, ), {}), ((1, 2), {"flag":
                                        True}), ((), {}), ((), {"a":
                                                                1}), ((1, 2, 3), {}), ((1, ), {"unknown":
                                                                                               3}), ((1, 2), {"b": 3}))
        for fn in (positional, variadic):
            kernel = make_jit(fn)
            for args, kwargs in cases:
                with self.subTest(fn=fn.__name__, args=args, kwargs=kwargs):
                    self.assertEqual(binding_result(kernel._get_signature(), args, kwargs),
                                     binding_result(inspect.signature(fn), args, kwargs))
        # Signature.bind omits defaults; the current JIT entry explicitly adds them.
        self.assertEqual(make_jit(positional)._get_signature().bind(1).arguments, {"a": 1})

    def test_metadata_invalidation_reparses_once_then_reuses(self):
        for change in ("function", "code", "defaults", "kwdefaults", "annotations"):
            with self.subTest(change=change):

                def fn(value: int = 1, *, flag=False):
                    pass

                def replacement(value: int = 1, extra=2, *, flag=False):
                    pass

                kernel = make_jit(fn)
                with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
                    first = kernel._get_signature()
                    self.assertIs(kernel._get_signature(), first)
                    self.assertEqual(parse.call_count, 1)
                    if change == "function":
                        kernel.fn = replacement
                    elif change == "code":
                        fn.__code__ = replacement.__code__
                    elif change == "defaults":
                        fn.__defaults__ = (9, )
                    elif change == "kwdefaults":
                        fn.__kwdefaults__["flag"] = True
                    else:
                        fn.__annotations__["value"] = float
                    rebuilt = kernel._get_signature()
                    self.assertEqual(parse.call_count, 2)
                    self.assertIs(kernel._get_signature(), rebuilt)
                    self.assertEqual(parse.call_count, 2)
                self.assertEqual(rebuilt, inspect.signature(kernel.fn))

    def test_custom_signature_fallback_then_plain_function_reuse(self):

        def fn(value=1):
            pass

        kernel = make_jit(fn)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            kernel._get_signature()
            fn.__signature__ = inspect.Signature([inspect.Parameter("other", inspect.Parameter.KEYWORD_ONLY)])
            for _ in range(2):
                self.assertEqual(tuple(kernel._get_signature().parameters), ("other", ))
            self.assertEqual(parse.call_count, 3)
            del fn.__signature__
            fn.__defaults__ = (9, )
            rebuilt = kernel._get_signature()
            self.assertEqual(rebuilt.parameters["value"].default, 9)
            self.assertEqual(parse.call_count, 4)
            self.assertIs(kernel._get_signature(), rebuilt)
            self.assertEqual(parse.call_count, 4)

    def test_function_replacement_invalidates_cache(self):

        def first(a):
            pass

        def second(a, b):
            pass

        kernel = make_jit(first)
        kernel._get_signature()
        kernel.fn = second
        self.assert_matches_live(kernel)
        with self.assertRaises(TypeError):
            kernel._get_signature().bind(1)

    def test_code_replacement_invalidates_cache(self):

        def fn(a):
            pass

        def replacement(a, b):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        fn.__code__ = replacement.__code__
        self.assert_matches_live(kernel)
        self.assertEqual(tuple(kernel._get_signature().parameters), ("a", "b"))

    def test_positional_defaults_replaced_or_removed(self):

        def fn(a, b=1):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        for defaults in ((object(), ), None, (3, 4)):
            with self.subTest(defaults=defaults):
                fn.__defaults__ = defaults
                self.assert_matches_live(kernel)

    def test_mutable_default_retains_live_object(self):
        values = []

        def fn(a=values):
            pass

        kernel = make_jit(fn)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            first = kernel._get_signature()
            values.append("new")
            second = kernel._get_signature()
        self.assertIs(first, second)
        self.assertIs(second.parameters["a"].default, values)
        self.assertEqual(parse.call_count, 1)

    def test_defaults_tuple_subclass_uses_fallback(self):

        class ChangingLength(tuple):
            reported_length = 1

            def __len__(self):
                return self.reported_length

        def fn(a, b):
            pass

        defaults = ChangingLength((1, 2))
        fn.__defaults__ = defaults
        kernel = make_jit(fn)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            first = kernel._get_signature()
            defaults.reported_length = 2
            second = kernel._get_signature()
        self.assertEqual(parse.call_count, 2)
        self.assertIs(first.parameters["a"].default, inspect.Parameter.empty)
        self.assertEqual(second.parameters["a"].default, 1)
        self.assert_matches_live(kernel)

    def test_keyword_defaults_mutation_and_replacement(self):

        def fn(a, *, optional=1, required):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        fn.__kwdefaults__["required"] = 2
        self.assert_matches_live(kernel)
        fn.__kwdefaults__["optional"] = object()
        self.assert_matches_live(kernel)
        del fn.__kwdefaults__["optional"]
        self.assert_matches_live(kernel)
        fn.__kwdefaults__ = {"optional": 9}
        self.assert_matches_live(kernel)
        fn.__kwdefaults__ = None
        self.assert_matches_live(kernel)

    def test_annotations_mutation_and_replacement(self):

        def fn(a: int):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        fn.__annotations__["a"] = float
        self.assert_matches_live(kernel)
        fn.__annotations__["return"] = str
        self.assert_matches_live(kernel)
        del fn.__annotations__["a"]
        self.assert_matches_live(kernel)
        fn.__annotations__ = {"a": object}
        self.assert_matches_live(kernel)
        fn.__annotations__.clear()
        self.assert_matches_live(kernel)

    def test_metadata_values_are_compared_by_identity(self):

        class NoEquality:

            def __eq__(self, other):
                raise AssertionError("Cache guard must not call user equality")

        def fn(a):
            pass

        first, second = NoEquality(), NoEquality()
        fn.__annotations__["a"] = first
        kernel = make_jit(fn)
        kernel._get_signature()
        fn.__annotations__["a"] = second
        self.assertIs(kernel._get_signature().parameters["a"].annotation, second)

    def test_arbitrary_function_attributes_use_fallback(self):

        def fn(a):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        for attr, value in (("custom_attribute", object()), ("__text_signature__", None), ("_partialmethod", None)):
            with self.subTest(attr=attr):
                setattr(fn, attr, value)
                with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
                    kernel._get_signature()
                    kernel._get_signature()
                self.assertEqual(parse.call_count, 2)
                delattr(fn, attr)
                self.assert_matches_live(kernel)

    def test_function_attribute_dict_subclass_uses_fallback(self):

        class FalseDict(dict):

            def __bool__(self):
                return False

        def fn(a):
            pass

        first = inspect.Signature([inspect.Parameter("first", inspect.Parameter.POSITIONAL_ONLY)])
        second = inspect.Signature([inspect.Parameter("second", inspect.Parameter.KEYWORD_ONLY)])
        fn.__dict__ = FalseDict({"__signature__": first})
        kernel = make_jit(fn)
        with patch.object(inspect, "signature", wraps=inspect.signature) as parse:
            self.assertIs(kernel._get_signature(), first)
            fn.__signature__ = second
            self.assertIs(kernel._get_signature(), second)
        self.assertEqual(parse.call_count, 2)
        self.assert_matches_live(kernel)

    def test_metadata_changed_after_signature_parse_does_not_leave_stale_cache(self):
        for attribute, key, replacement in (("__kwdefaults__", "option", 2), ("__annotations__", "option", float)):
            with self.subTest(attribute=attribute):

                def fn(*, option: int = 1):
                    pass

                kernel = make_jit(fn)
                signature_code = inspect.signature.__code__
                mutations = []

                def mutate_after_parse(frame, event, result):
                    # Deterministically change live metadata after inspection
                    # returns, without replacing inspect.signature itself.
                    if not mutations and event == "return" and frame.f_code is signature_code:
                        getattr(fn, attribute)[key] = replacement
                        mutations.append(attribute)

                previous_profile = sys.getprofile()
                sys.setprofile(mutate_after_parse)
                try:
                    first = kernel._get_signature()
                finally:
                    sys.setprofile(previous_profile)
                self.assertEqual(mutations, [attribute])

                second = kernel._get_signature()
                self.assertEqual(second, inspect.signature(fn))
                if attribute == "__kwdefaults__":
                    self.assertEqual(first.parameters["option"].default, 1)
                    self.assertEqual(second.parameters["option"].default, replacement)
                else:
                    self.assertIs(first.parameters["option"].annotation, int)
                    self.assertIs(second.parameters["option"].annotation, replacement)

    def test_custom_signature_is_not_cached(self):

        def fn(a):
            pass

        kernel = make_jit(fn)
        fn.__signature__ = inspect.Signature([inspect.Parameter("first", inspect.Parameter.POSITIONAL_ONLY)])
        self.assert_matches_live(kernel)
        fn.__signature__ = inspect.Signature([inspect.Parameter("second", inspect.Parameter.KEYWORD_ONLY)])
        self.assert_matches_live(kernel)
        del fn.__signature__
        self.assert_matches_live(kernel)

    def test_wrapped_signature_is_not_cached(self):

        def original(a):
            pass

        def changed(a, b):
            pass

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            pass

        kernel = make_jit(wrapper)
        self.assert_matches_live(kernel)
        wrapper.__wrapped__ = changed
        self.assert_matches_live(kernel)
        self.assertEqual(tuple(kernel._get_signature().parameters), ("a", "b"))

    def test_wrapped_function_live_code_and_defaults_use_fallback(self):

        def original(a, b=1):
            pass

        def replacement(a, b, c):
            pass

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            pass

        kernel = make_jit(wrapper)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            first = kernel._get_signature()
            original.__defaults__ = None
            second = kernel._get_signature()
            original.__code__ = replacement.__code__
            third = kernel._get_signature()
        self.assertEqual(parse.call_count, 3)
        self.assertEqual(first.parameters["b"].default, 1)
        self.assertIs(second.parameters["b"].default, inspect.Parameter.empty)
        self.assertEqual(tuple(third.parameters), ("a", "b", "c"))
        self.assert_matches_live(kernel)

    def test_text_signature_changes_use_fallback(self):

        def fn(*args):
            pass

        kernel = make_jit(fn)
        fn.__text_signature__ = "(a, /)"
        expected_first = inspect.signature(fn)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            first = kernel._get_signature()
            fn.__text_signature__ = "(a, b, /)"
            second = kernel._get_signature()
        self.assertEqual(parse.call_count, 2)
        self.assertEqual(first, expected_first)
        self.assertEqual(second, inspect.signature(fn))
        self.assert_matches_live(kernel)

    def test_dict_subclasses_use_fallback(self):

        class MetadataDict(dict):
            pass

        for attribute in ("__annotations__", "__kwdefaults__"):
            with self.subTest(attribute=attribute):

                def fn(a=1, *, option=2):
                    pass

                setattr(fn, attribute, MetadataDict(getattr(fn, attribute)))
                kernel = make_jit(fn)
                with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
                    kernel._get_signature()
                    kernel._get_signature()
                self.assertEqual(parse.call_count, 2)

    def test_non_exact_string_metadata_keys_use_fallback(self):

        class StringKey(str):
            pass

        for attribute, parameter in (("__annotations__", "a"), ("__kwdefaults__", "option")):
            for key in (1, StringKey(parameter)):
                with self.subTest(attribute=attribute, key_type=type(key).__name__):

                    def fn(a, *, option=2):
                        pass

                    setattr(fn, attribute, {key: int})
                    kernel = make_jit(fn)
                    with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
                        kernel._get_signature()
                        kernel._get_signature()
                    self.assertEqual(parse.call_count, 2)
                    self.assert_matches_live(kernel)

    def test_invalid_custom_signature_can_recover(self):

        def fn(a):
            pass

        kernel = make_jit(fn)
        kernel._get_signature()
        fn.__signature__ = object()
        with self.assertRaises(TypeError):
            kernel._get_signature()
        del fn.__signature__
        self.assert_matches_live(kernel)

    def test_non_function_callables_use_inspect_fallback(self):

        class Callable:

            def __call__(self, a, *, flag=False):
                pass

        for fn in (Callable(), functools.partial(lambda a, b: None, 1), len):
            with self.subTest(fn=type(fn).__name__):
                kernel = make_jit(fn)
                with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
                    kernel._get_signature()
                    kernel._get_signature()
                self.assertEqual(parse.call_count, 2)
                self.assert_matches_live(kernel)

    def test_run_recomputes_input_types_constexprs_and_options(self):

        def fn(x, tile: ConstExpr[int], optional=1):
            pass

        kernel = make_jit(fn)
        kernel.default_options = {"always_compile": False}
        kernel.launch_options = object()
        prerequisites, launches = [], []
        token = object()

        def compile_boundary(prereqs):
            prerequisites.append(prereqs)
            return token, "memory-cache-key"

        def launch_boundary(binary, options, values, key):
            launches.append((binary, options, values, key))

        kernel._compile_and_cache = compile_boundary
        kernel._run_launcher = launch_boundary
        half = np.zeros(8, dtype=np.float16)
        single = np.zeros(8, dtype=np.float32)
        with patch("asc.runtime.jit.inspect.signature", wraps=inspect.signature) as parse:
            kernel._run(half, 4, debug=False, ir_multithreading=False)
            kernel._run(single, 8, debug=True, ir_multithreading=True)
        self.assertEqual(parse.call_count, 1)
        self.assertEqual(len(prerequisites), 2)
        self.assertEqual(JITFunction.get_arg_dtype(prerequisites[0].arg_types["x"]), "float16")
        self.assertEqual(JITFunction.get_arg_dtype(prerequisites[1].arg_types["x"]), "float32")
        self.assertEqual([p.constexprs["tile"].value for p in prerequisites], [4, 8])
        self.assertEqual([p.compile_options.debug for p in prerequisites], [False, True])
        self.assertEqual([p.codegen_options.ir_multithreading for p in prerequisites], [False, True])
        self.assertEqual(tuple(prerequisites[0].arg_types), ("x", "optional"))
        self.assertIs(launches[0][2][0], half)
        self.assertIs(launches[1][2][0], single)
        self.assertEqual(launches[0][2][1], 1)
        self.assertEqual(launches[1][2][1], 1)

        # A live annotation change must still alter argument grouping in _run.
        fn.__annotations__["tile"] = int
        kernel._run(single, 16)
        self.assertEqual(prerequisites[-1].constexprs, {})
        self.assertEqual(tuple(prerequisites[-1].arg_types), ("x", "tile", "optional"))
        self.assertEqual(launches[-1][2][1], 16)
        self.assertEqual(launches[-1][2][2], 1)

    def test_run_applies_live_positional_keyword_and_constexpr_defaults(self):

        def fn(value=7, *, flag: bool = False, tile: ConstExpr[int] = 4):
            pass

        kernel = make_jit(fn)
        kernel.default_options = {"always_compile": False}
        kernel.launch_options = object()
        prerequisites, launches = [], []

        def compile_boundary(prereqs):
            prerequisites.append(prereqs)
            return object(), "cache-key"

        kernel._compile_and_cache = compile_boundary
        kernel._run_launcher = lambda binary, options, values, key: launches.append(values)
        kernel._run()
        self.assertEqual(launches[-1], (7, False))
        self.assertEqual(prerequisites[-1].constexprs["tile"].value, 4)

        fn.__defaults__ = (9, )
        fn.__kwdefaults__["flag"] = True
        fn.__kwdefaults__["tile"] = 8
        kernel._run()
        self.assertEqual(launches[-1], (9, True))
        self.assertEqual(prerequisites[-1].constexprs["tile"].value, 8)
        self.assertEqual(tuple(prerequisites[-1].arg_types), ("value", "flag"))

    def test_getitem_closures_keep_independent_launch_options(self):

        def fn(value):
            pass

        kernel = make_jit(fn)
        kernel.default_options = {"always_compile": False}
        default_options = object()
        kernel.launch_options = default_options
        launches = []
        kernel._compile_and_cache = lambda prereqs: (object(), "cache-key")
        kernel._run_launcher = lambda binary, options, values, key: launches.append((options, values))
        first_stream, second_stream = object(), object()
        first = kernel[1, first_stream]
        second = kernel[2, second_stream]

        first(10)
        second(value=11)
        first(value=12)
        kernel._run(13)

        self.assertEqual([options.core_num for options, _ in launches[:3]], [1, 2, 1])
        self.assertIs(launches[0][0].stream, first_stream)
        self.assertIs(launches[1][0].stream, second_stream)
        self.assertIs(launches[2][0].stream, first_stream)
        self.assertEqual([values for _, values in launches], [(10, ), (11, ), (12, ), (13, )])
        self.assertIs(launches[-1][0], default_options)
        self.assertIs(kernel.launch_options, default_options)


if __name__ == "__main__":
    unittest.main()
