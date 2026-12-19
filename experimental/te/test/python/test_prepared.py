# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only dispatch tests. The fixtures replace the runtime at its API boundary."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asc.experimental.te.runtime import TeJITFunction, prepared as api
from asc.lib.runtime import interface, state


class _Tensor:
    device = SimpleNamespace(index=0)
    layout = 'strided'
    ndim = 2
    dtype = 'bf16'
    shape = (16, 16)

    def __init__(self, address):
        self.address = address
        self.record_stream = Mock()

    def data_ptr(self):
        return self.address

    def numel(self):
        return 256

    def is_contiguous(self):
        return True

    def storage_offset(self):
        return 0

    def stride(self):
        return (16, 1)

    def is_conj(self):
        return False

    def is_neg(self):
        return False


@pytest.fixture
def case(monkeypatch):
    stream = SimpleNamespace(npu_stream=1234)
    generation = object()
    npu = SimpleNamespace(current_device=lambda: 0, current_stream=lambda: stream,
                          is_current_stream_capturing=lambda: False)
    torch = SimpleNamespace(npu=npu, Tensor=_Tensor, strided='strided', device=lambda *args: _Tensor.device)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace(get_npu_format=lambda t: 2))
    send = Mock()
    rt = SimpleNamespace(is_model=lambda: False, current_device=lambda: 0, get_soc_version=lambda: 'target',
                         current_stream=lambda: generation, launch_kernel=send)
    monkeypatch.setattr(api, 'rt', rt)
    monkeypatch.delenv('PYASC_DRY_RUN', raising=False)
    binary = b'test'
    rt.is_function_live = lambda function, image: function == 7 and image is binary
    arg = api.ir.KernelArgument.Explicit
    meta = SimpleNamespace(kernel_args=[arg, arg], enable_debug=False)
    live = api.LaunchedKernel(binary=binary, meta=meta, handle=7)
    jit = object.__new__(TeJITFunction)
    pointer = api.PointerArgType(None)
    spec = SimpleNamespace(compile_options=SimpleNamespace(always_compile=False),
                           arg_types={'a': pointer, 'b': pointer})
    jit.create_compile_prereqs = lambda a, b, n: (spec, (a, b))
    jit._gen_cache_factors = lambda spec: 'test'
    jit.kernel_cache = {api.get_mem_cache_key('test'): live}
    samples = _Tensor(32), _Tensor(64)

    def prepare(**kwargs):
        return api.prepare_torch_launch(jit, 8, *samples, 16, **kwargs)

    token = api.launcher._batch_stream.set(stream)
    try:
        yield SimpleNamespace(jit=jit, live=live, rt=rt, stream=stream, prepare=prepare, args=samples,
                              npu=npu, send=send, spec=spec)
    finally:
        api.launcher._batch_stream.reset(token)


def test_rereads_addresses_and_records_stream(case):
    launch = case.prepare()
    case.send.assert_not_called()
    launch(*case.args)
    case.send.assert_called_once()
    assert case.send.call_args.args == (7, 8, [32, 64])
    assert case.send.call_args.kwargs['stream_handle'].value == 1234
    updated = _Tensor(96), _Tensor(128)
    launch(*updated)
    assert case.send.call_args.args == (7, 8, [96, 128])
    for t in case.args + updated:
        t.record_stream.assert_called_once_with(case.stream)


@pytest.mark.parametrize('invalid', ['cache', 'stream', 'capture', 'context', 'registration', 'dry_run'])
def test_execution_context(case, invalid, monkeypatch):
    launch = case.prepare()
    if invalid == 'cache':
        case.jit.kernel_cache.clear()
    elif invalid == 'stream':
        case.npu.current_stream = lambda: SimpleNamespace(npu_stream=9876)
    elif invalid == 'capture':
        case.npu.is_current_stream_capturing = lambda: True
    elif invalid == 'context':
        case.rt.current_stream = object
    elif invalid == 'registration':
        case.rt.is_function_live = lambda *_: False
    else:
        monkeypatch.setenv('PYASC_DRY_RUN', '1')
    with pytest.raises(RuntimeError):
        launch(*case.args)
    case.send.assert_not_called()


@pytest.mark.parametrize('invalid', ['debug', 'hidden', 'always_compile', 'scalar', 'cold'])
def test_refuses_unsupported_specializations(case, invalid):
    if invalid == 'debug':
        case.live.meta.enable_debug = True
    elif invalid == 'hidden':
        case.live.meta.kernel_args[1] = api.ir.KernelArgument.FftsAddr
    elif invalid == 'always_compile':
        case.spec.compile_options.always_compile = True
    elif invalid == 'scalar':
        case.spec.arg_types['a'] = object()
    else:
        case.jit.kernel_cache.clear()
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        case.prepare()
    case.send.assert_not_called()


def test_rejects_wrong_arguments_before_recording(case):
    launch = case.prepare()
    with pytest.raises(TypeError):
        launch(case.args[0])
    case.args[1].shape = (8, 32)
    with pytest.raises(ValueError):
        launch(*case.args)
    case.args[0].record_stream.assert_not_called()
    case.send.assert_not_called()


@pytest.mark.parametrize("count", [0, -1, True, 2**32])
def test_block_count(case, count):
    with pytest.raises(ValueError):
        api.prepare_torch_launch(case.jit, count, *case.args, 16)
    case.send.assert_not_called()


def test_rejects_unregistered_at_bind(case):
    case.rt.is_function_live = lambda *_: False
    with pytest.raises(RuntimeError):
        case.prepare()


def test_generic_stream_and_fallback(case):
    torch = sys.modules["torch"]
    original = SimpleNamespace(device=_Tensor.device, stream_id=1)
    current = Mock(return_value=original)
    torch.accelerator = SimpleNamespace(current_stream=current)
    case.stream.stream_id = 1
    launch = case.prepare()
    current.return_value = SimpleNamespace(device=_Tensor.device, stream_id=2)
    with pytest.raises(RuntimeError):
        launch(*case.args)
    case.send.assert_not_called()
    # If backends disagree at bind time, keep the original NPU query.
    fallback = case.prepare()
    case.npu.current_stream = lambda: SimpleNamespace(npu_stream=9876)
    with pytest.raises(RuntimeError):
        fallback(*case.args)
    case.send.assert_not_called()


def test_in_place_storage_replacement_and_format(case):
    launch = case.prepare()
    case.args[1].address = 192
    launch(*case.args)
    assert case.send.call_args.args == (7, 8, [32, 192])
    sys.modules["torch_npu"].get_npu_format = lambda _: 29
    with pytest.raises(ValueError):
        launch(*case.args)
    assert case.send.call_count == 1


@pytest.fixture
def native(case, monkeypatch):
    binding = Mock()
    load = Mock(return_value=SimpleNamespace(PreparedLaunch=binding))
    monkeypatch.setattr(api, "_load_guard", load)
    monkeypatch.setattr(state, "lib", SimpleNamespace(lib=object()))
    case.prepare()
    load.assert_not_called()
    launch = case.prepare(native_checks=True)
    binding.assert_called_once_with(_Tensor, 0, 1234, case.args, state.lib.lib, 7, 8)
    binding.return_value.submit.assert_not_called()
    return launch, binding.return_value.submit


def test_native_rechecks_context_before_dispatch(case, native):
    launch, submit = native
    case.rt.is_function_live = lambda *_: False
    with pytest.raises(RuntimeError):
        launch(*case.args)
    submit.assert_not_called()
    case.send.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("bad shape"), RuntimeError("failed")])
def test_native_never_retries(case, native, error):
    launch, submit = native
    submit.side_effect = error
    with pytest.raises(type(error), match=str(error)):
        launch(*case.args)
    submit.assert_called_once_with(case.args)
    case.send.assert_not_called()


def test_native_forwards_replacements_only_once(case, native):
    launch, submit = native
    updated = _Tensor(96), _Tensor(128)
    launch(*updated)
    submit.assert_called_once_with(updated)
    case.send.assert_not_called()


def test_registration_reuse_and_reset(monkeypatch):
    import ctypes

    monkeypatch.setattr(interface, "_lazy_init", lambda *a, **kw: None)
    monkeypatch.setattr(state, "lib", Mock())
    monkeypatch.setattr(state, "device_id", 0)
    monkeypatch.setattr(state, "streams", {})
    monkeypatch.setattr(state, "kernels", {})
    monkeypatch.setattr(state, "registrations", {})
    image = b"binary"

    def register(name, *args):
        if name == "DevBinaryRegisterWrapper":
            ctypes.cast(args[1], ctypes.POINTER(ctypes.c_void_p))[0] = 123

    state.lib.call.side_effect = register
    module = interface.register_device_binary_kernel(image, 0)
    old = interface.register_function(module, "kernel", 0)
    assert interface.is_function_live(old, image)
    assert not interface.is_function_live(old, b"other")
    interface.unregister_device_binary_kernel(module)
    module2 = interface.register_device_binary_kernel(image, 0)
    new = interface.register_function(module2, "kernel", 0)
    assert not interface.is_function_live(old, image)
    assert interface.is_function_live(new, image)
    interface.reset_device()
    assert not interface.is_function_live(new, image)
