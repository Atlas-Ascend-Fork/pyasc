/*
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <vector>

// torch.utils.cpp_extension defines TORCH_EXTENSION_NAME for the NPU adapter.
#ifdef TORCH_EXTENSION_NAME
#include <runtime/rt.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

namespace {
// PyAsc places consecutive int32 arguments immediately after the pointer slots.
[[maybe_unused]] void appendDimensions(std::vector<uintptr_t>& args, const std::vector<int32_t>& dimensions)
{
    static_assert(sizeof(uintptr_t) == sizeof(uint64_t));
    for (std::size_t i = 0; i < dimensions.size(); i += 2) {
        uint64_t pair = static_cast<uint32_t>(dimensions[i]);
        if (i + 1 < dimensions.size()) {
            pair |= static_cast<uint64_t>(static_cast<uint32_t>(dimensions[i + 1])) << 32;
        }
        args.push_back(pair);
    }
}

#ifdef TORCH_EXTENSION_NAME
// Stream ids key the per-stream tiling and workspace caches. The Python accessor costs microseconds per call.
int64_t streamId(int64_t device) { return c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(device)).id(); }

// Host submission only. The function handle names a kernel compiled by PyAsc.
// As with native operators, buffers must be allocated on the launching stream or be
// registered by their owner with record_stream(); recording here defers every reuse behind an event.
void submit(
    uintptr_t function, uint32_t blocks, const std::vector<at::Tensor>& tensors, const std::vector<int32_t>& dimensions,
    bool has_tail = false, uintptr_t tail_ptr = 0)
{
    TORCH_CHECK(function && blocks && blocks <= 65535 && !tensors.empty(), "Invalid PyAsc launch");
    const auto device = tensors.front().device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected NPU buffers");
    c10::OptionalDeviceGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    std::vector<uintptr_t> args;
    args.reserve(tensors.size() + (dimensions.size() + 1) / 2 + (has_tail ? 1 : 0));
    for (const auto& tensor : tensors) {
        TORCH_CHECK(tensor.device() == device, "PyAsc buffers must share a device");
        args.push_back(reinterpret_cast<uintptr_t>(tensor.data_ptr()));
    }
    appendDimensions(args, dimensions);
    if (has_tail) {
        args.push_back(tail_ptr);
    }
    // Flush pending framework submissions to this stream before inserting our launch.
    const auto result = rtKernelLaunch(
        reinterpret_cast<const void*>(function), blocks, args.data(),
        static_cast<uint32_t>(args.size() * sizeof(uintptr_t)), nullptr, stream.stream());
    TORCH_CHECK(result == 0, "PyAsc rtKernelLaunch returned ", result);
}
#endif
} // namespace

#ifdef TORCH_EXTENSION_NAME
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("submit", [](uintptr_t function, uint32_t blocks, const std::vector<at::Tensor>& tensors) {
        submit(function, blocks, tensors, {});
    });
    module.def(
        "submit_with_ints",
        [](uintptr_t function, uint32_t blocks, const std::vector<at::Tensor>& tensors,
           const std::vector<int32_t>& dimensions) { submit(function, blocks, tensors, dimensions); });
    module.def(
        "submit_mix", [](uintptr_t function, uint32_t blocks, const std::vector<at::Tensor>& tensors,
                         const std::vector<int32_t>& dimensions, bool has_ffts,
                         uintptr_t ffts_ptr) { submit(function, blocks, tensors, dimensions, has_ffts, ffts_ptr); });
    module.def("stream_id", &streamId);
}
#endif
