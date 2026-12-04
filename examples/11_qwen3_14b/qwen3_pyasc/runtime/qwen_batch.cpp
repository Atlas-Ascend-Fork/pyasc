/*
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cerrno>

#ifdef SEPARATE_PKG_ARCH
#include "runtime/rt.h"
#else
#include "experiment/runtime/runtime/rt.h"
#endif

extern "C" {
/** Host-owned descriptors for a prepared, same-stream kernel sequence. */
struct PreparedKernelLaunch {
    const void* function;
    uint32_t blockNum;
    void* args;
    uint32_t argsSize;
    rtSmDesc_t* smDesc;
};

/**
 * Submit a complete prepared sequence without a Python transition per kernel.
 * failedIndex is count for the final synchronization, or the first failed
 * launch's index. A launch failure still drains already submitted work; the
 * first launch error takes precedence over an error returned while draining.
 * Descriptors, argument payloads and their device storage remain caller-owned.
 */
RTS_API rtError_t submitPreparedKernelBatch(
    const PreparedKernelLaunch* commands, uint32_t count, rtStream_t stream, uint32_t* failedIndex)
{
    if (failedIndex != nullptr) {
        *failedIndex = count;
    }
    if (count != 0 && commands == nullptr) {
        return EINVAL;
    }
    rtError_t firstError = RT_ERROR_NONE;
    for (uint32_t index = 0; index < count; ++index) {
        const auto& command = commands[index];
        firstError =
            rtKernelLaunch(command.function, command.blockNum, command.args, command.argsSize, command.smDesc, stream);
        if (firstError != RT_ERROR_NONE) {
            if (failedIndex != nullptr) {
                *failedIndex = index;
            }
            break;
        }
    }
    const rtError_t syncError = rtStreamSynchronize(stream);
    return firstError != RT_ERROR_NONE ? firstError : syncError;
}
}
