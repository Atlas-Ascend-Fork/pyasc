/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include <string>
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
        py::type tensorType, int device, uintptr_t handle, const py::tuple& examples, py::object library,
        py::object function, uint32_t blocks)
        : tensorType_(std::move(tensorType)),
          device_(device),
          handle_(handle),
          library_(std::move(library)),
          function_(std::move(function)),
          blocks_(blocks)
    {
        if (examples.empty() || examples.size() > std::numeric_limits<uint32_t>::max() / sizeof(uint64_t)) {
            throw py::value_error("Invalid argument buffer size");
        }
        // Resolve the already loaded wrapper, never a second copy of the runtime.
        auto ctypes = py::module_::import("ctypes");
        auto address = ctypes.attr("cast")(library_.attr("KernelLaunchWrapper"), ctypes.attr("c_void_p"));
        launch_ = reinterpret_cast<decltype(launch_)>(address.attr("value").cast<uintptr_t>());
        stub_ = reinterpret_cast<const void*>(function_.attr("value").cast<uintptr_t>());
        if (!launch_ || !stub_ || !blocks_) {
            throw py::value_error("Invalid kernel binding");
        }
        CheckStream();
        for (auto item : examples) {
            auto t = CheckedTensor(item);
            specs_.push_back({t.scalar_type(), t.sizes().vec(), t.strides().vec(), at_npu::native::get_npu_format(t)});
        }
    }

    void Submit(const py::tuple& args) const
    {
        if (args.size() != specs_.size()) {
            throw py::type_error("Expected one tensor per pointer argument");
        }
        auto stream = CheckStream();
        // Use fresh, call-local slots even when the same Python tensors recur.
        c10::SmallVector<uint64_t, 8> addresses;
        c10::SmallVector<at::Tensor, 8> tensors;
        addresses.reserve(args.size());
        tensors.reserve(args.size());
        for (size_t i = 0; i < specs_.size(); ++i) {
            auto t = CheckedTensor(args[i]);
            const auto& spec = specs_[i];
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
        const auto rc = launch_(stub_, blocks_, addresses.data(), bytes, nullptr, stream.stream());
        if (rc != 0) {
            throw std::runtime_error("Function KernelLaunchWrapper returned " + std::to_string(rc));
        }
    }

private:
    at::Tensor CheckedTensor(py::handle item) const
    {
        if (!py::type::of(item).is(tensorType_)) {
            throw py::type_error("Expected a plain torch.Tensor");
        }
        auto t = item.cast<at::Tensor>();
        if (t.device().type() != c10::DeviceType::PrivateUse1 || t.device().index() != device_ ||
            t.layout() != at::kStrided || !t.dim() || !t.numel() || !t.is_contiguous() || t.storage_offset() ||
            t.is_conj() || t.is_neg()) {
            throw py::type_error("Expected a dense, nonempty, zero-offset tensor on the bound NPU");
        }
        return t;
    }

    c10_npu::NPUStream CheckStream() const
    {
        auto stream = c10_npu::getCurrentNPUStream(device_);
        if (reinterpret_cast<uintptr_t>(stream.stream()) != handle_) {
            throw std::runtime_error("The current NPU stream changed");
        }
        return stream;
    }

    py::type tensorType_;
    int device_;
    uintptr_t handle_;
    // Keep both the shared object and ctypes-owned function-name storage alive.
    py::object library_;
    py::object function_;
    uint32_t blocks_;
    decltype(&rtKernelLaunch) launch_;
    const void* stub_;
    std::vector<TensorSpec> specs_;
};
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    py::class_<PreparedLaunch>(m, "PreparedLaunch", py::module_local())
        .def(py::init<py::type, int, uintptr_t, const py::tuple&, py::object, py::object, uint32_t>())
        .def("submit", &PreparedLaunch::Submit);
}
