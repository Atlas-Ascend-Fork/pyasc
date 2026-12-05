# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Interleaved T/H/W rotary factors for the checkpoint's default BF16 text RoPE."""
import ctypes
from types import MethodType

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def gather_text_phases(table: asc.GlobalAddress, positions: asc.GlobalAddress, cosine: asc.GlobalAddress,
                       sine: asc.GlobalAddress, status: asc.GlobalAddress, rows: int, extent: int, start: int,
                       shared: asc.ConstExpr[bool]):
    tile = start + asc.get_block_idx()
    bank, pos, cos, sin, ok = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    bank.set_global_buffer(table)
    pos.set_global_buffer(positions)
    cos.set_global_buffer(cosine)
    sin.set_global_buffer(sine)
    ok.set_global_buffer(status + tile * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 704)
    data = buf.get(asc.int16)
    c, s = data[192:], data[256:]
    flag = buf.get(asc.int32)[160:]
    flag.set_value(0, 1)
    for i in asc.range(16):
        row = tile * 16 + i
        if row < rows:
            for axis in asc.range(3):
                if shared:
                    coordinate = pos.get_value(row)
                else:
                    coordinate = pos.get_value(axis * rows + row)
                if coordinate < 0 or coordinate >= extent:
                    flag.set_value(0, 0)
                    asc.data_copy(data[axis * 64:], bank, count=64)
                else:
                    asc.data_copy(data[axis * 64:], bank[coordinate * 64:], count=64)
            asc.set_flag(asc.HardEvent.MTE2_S, 0)
            asc.wait_flag(asc.HardEvent.MTE2_S, 0)
            for lane in asc.range(32):
                offset = (lane % 3) * 64 + lane
                c.set_value(lane, data.get_value(offset))
                c.set_value(lane + 32, data.get_value(offset))
                s.set_value(lane, data.get_value(offset + 32))
                s.set_value(lane + 32, data.get_value(offset + 32))
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy(cos[row * 64:], c, count=64)
            asc.data_copy(sin[row * 64:], s, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(ok, flag, count=8)


def text_factors(self, x, position_ids):
    pos = position_ids.expand(3, -1, -1)
    shared = pos.stride(0) == 0
    indices = (pos[0] if shared else pos).contiguous()
    batch, length = pos.shape[-2:]
    rows = batch * length
    cos = x.new_empty((batch, length, 64))
    sin = torch.empty_like(cos)
    tiles = (rows + 15) // 16
    status = x.new_empty((tiles, 8), dtype=torch.int32)
    bank = self.pyasc_text_phases
    if x.dtype != torch.bfloat16:
        return self.pyasc_reference_factors(x, position_ids)
    stream = ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)
    for start in range(0, tiles, 65535):
        gather_text_phases[min(tiles - start, 65535),
                           stream](bank, indices, cos.view(torch.int16), sin.view(torch.int16), status, rows, len(bank),
                                   start, shared)
    if not all(status[:, 0].tolist()):
        # Explicit positions outside the checkpoint context still have a reference implementation.
        return self.pyasc_reference_factors(x, position_ids)
    return cos, sin


def install_text_rope(module):
    if module.rope_type != "default" or module.inv_freq.numel() != 32 or list(module.mrope_section) != [11, 11, 10]:
        raise ValueError("Expected Qwen4 default interleaved 32-frequency text RoPE")
    if not hasattr(module, "pyasc_reference_factors"):
        module.pyasc_reference_factors = module.forward
    extent = module.config.max_position_embeddings
    bank = module.inv_freq.new_empty((extent, 2, 32), dtype=torch.bfloat16)
    for start in range(0, extent, 16384):
        stop = min(start + 16384, extent)
        angles = torch.arange(start, stop, device=bank.device, dtype=torch.float32)[:, None] * module.inv_freq.float()
        bank[start:stop, 0] = angles.cos() * module.attention_scaling
        bank[start:stop, 1] = angles.sin() * module.attention_scaling
    module.register_buffer("pyasc_text_phases", bank.view(torch.int16), persistent=False)
    module.forward = MethodType(text_factors, module)
