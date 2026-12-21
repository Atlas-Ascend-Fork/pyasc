/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Only torch.utils.cpp_extension builds this optional adapter. The base
// pyasc build does not depend on the ATen or torch_npu development headers.
#ifdef TORCH_EXTENSION_NAME
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#if __has_include("runtime/rt.h")
#include "runtime/rt.h"
#else
#include "experiment/runtime/runtime/rt.h"
#endif

#include <c10/util/SmallVector.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {
struct TensorSpec {
    c10::ScalarType dtype;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    int64_t format;
};

// Retain value metadata only. A tensor can change shape or storage in place.
class PreparedLaunch {
public:
    PreparedLaunch(
        py::type tensorType, c10::DeviceIndex device, uintptr_t handle, const py::tuple& examples, py::object library,
        py::object function, uint32_t blocks)
        : expectedTensorType(std::move(tensorType)),
          boundDevice(device),
          streamHandle(handle),
          runtimeLibrary(std::move(library)),
          kernelFunction(std::move(function)),
          blockCount(blocks)
    {
        if (examples.empty() || examples.size() > std::numeric_limits<uint32_t>::max() / sizeof(uint64_t)) {
            throw py::value_error("Invalid argument buffer size");
        }
        // Resolve the already loaded wrapper, never a second copy of the runtime.
        auto ctypes = py::module_::import("ctypes");
        auto address = ctypes.attr("cast")(runtimeLibrary.attr("KernelLaunchWrapper"), ctypes.attr("c_void_p"));
        launchKernel = reinterpret_cast<decltype(launchKernel)>(address.attr("value").cast<uintptr_t>());
        kernelStub = reinterpret_cast<const void*>(kernelFunction.attr("value").cast<uintptr_t>());
        if (!launchKernel || !kernelStub || !blockCount) {
            throw py::value_error("Invalid kernel binding");
        }
        checkStream();
        for (auto item : examples) {
            auto t = checkedTensor(item);
            specs.push_back({t.scalar_type(), t.sizes().vec(), t.strides().vec(), at_npu::native::get_npu_format(t)});
        }
    }

    void submit(const py::tuple& args) const
    {
        if (args.size() != specs.size()) {
            throw py::type_error("Expected one tensor per pointer argument");
        }
        auto stream = checkStream();
        // Use fresh, call-local slots even when the same Python tensors recur.
        c10::SmallVector<uint64_t, 8> addresses;
        c10::SmallVector<at::Tensor, 8> tensors;
        addresses.reserve(args.size());
        tensors.reserve(args.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            auto t = checkedTensor(args[i]);
            const auto& spec = specs[i];
            if (t.scalar_type() != spec.dtype || !t.sizes().equals(spec.sizes) || !t.strides().equals(spec.strides) ||
                at_npu::native::get_npu_format(t) != spec.format) {
                throw py::value_error("Tensor metadata changed, prepare the matching specialization");
            }
            addresses.push_back(reinterpret_cast<uintptr_t>(t.data_ptr()));
            tensors.push_back(std::move(t));
        }
        // Do not record any stream use until all arguments have passed.
        for (const auto& t : tensors) {
            t.record_stream(stream.unwrap());
        }
        const auto bytes = static_cast<uint32_t>(addresses.size() * sizeof(uint64_t));
        const auto rc = launchKernel(kernelStub, blockCount, addresses.data(), bytes, nullptr, stream.stream());
        if (rc != 0) {
            throw std::runtime_error("Function KernelLaunchWrapper returned " + std::to_string(rc));
        }
    }

private:
    at::Tensor checkedTensor(py::handle item) const
    {
        if (!py::type::of(item).is(expectedTensorType)) {
            throw py::type_error("Expected a plain torch.Tensor");
        }
        auto t = item.cast<at::Tensor>();
        if (t.device().type() != c10::DeviceType::PrivateUse1 || t.device().index() != boundDevice ||
            t.layout() != at::kStrided || !t.dim() || !t.numel() || !t.is_contiguous() || t.storage_offset() ||
            t.is_conj() || t.is_neg()) {
            throw py::type_error("Expected a dense, nonempty, zero-offset tensor on the bound NPU");
        }
        return t;
    }

    c10_npu::NPUStream checkStream() const
    {
        auto stream = c10_npu::getCurrentNPUStream(boundDevice);
        if (reinterpret_cast<uintptr_t>(stream.stream()) != streamHandle) {
            throw std::runtime_error("The current NPU stream changed");
        }
        return stream;
    }

    py::type expectedTensorType;
    c10::DeviceIndex boundDevice;
    uintptr_t streamHandle;
    // Keep both the shared object and ctypes-owned function-name storage alive.
    py::object runtimeLibrary;
    py::object kernelFunction;
    uint32_t blockCount;
    decltype(&rtKernelLaunch) launchKernel;
    const void* kernelStub;
    std::vector<TensorSpec> specs;
};
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    py::class_<PreparedLaunch>(m, "PreparedLaunch", py::module_local())
        .def(py::init<py::type, c10::DeviceIndex, uintptr_t, const py::tuple&, py::object, py::object, uint32_t>())
        .def("submit", &PreparedLaunch::submit);
}
#endif // TORCH_EXTENSION_NAME
