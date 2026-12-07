# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream fixed-length greedy generation from the public paged model."""

import torch


def generate_greedy(runner, pool, prompts, max_new_tokens):
    """Yield batches of (request index, readable token ID) in arrival order.

    The page pool grants exclusive slots for every request until the iterator
    is exhausted or closed. EOS is treated as an ordinary vocabulary token.
    """
    if not prompts or any(len(prompt) == 0 for prompt in prompts):
        raise ValueError('provide at least one token for every request')
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    lengths = [len(prompt) for prompt in prompts]
    capacities = [n + max_new_tokens - 1 for n in lengths]
    if max(capacities) > runner.max_context:
        raise ValueError('generation exceeds the configured context')
    vocab = runner.config.vocab_size
    if any(type(token) is not int or not 0 <= token < vocab for prompt in prompts for token in prompt):
        raise ValueError('prompt token outside the vocabulary')

    def integers(values, device):
        return torch.tensor(values, device=device, dtype=torch.int32)

    batch = len(prompts)
    limit = 1
    if runner.numerics == 'hf' and runner.device.type == 'npu':
        limit = min(4, runner.prefill_group_rows // 1024)
    with pool.reserve(capacities) as leased:
        stride = max(map(len, leased))
        tables = [list(row) + [-1] * (stride - len(row)) for row in leased]
        scores = []
        start = 0
        while start < batch:
            count = 1
            if lengths[start] == 1024:
                for size in (4, 2):
                    if size <= limit and lengths[start:start + size] == [1024] * size:
                        count = size
                        break
            stop = start + count
            prompt_lengths = lengths[start:stop]
            offsets = [i * lengths[start] for i in range(count)]
            tokens = [t for row in prompts[start:stop] for t in row]
            slots = [tables[i][p // 128] * 128 + p % 128 for i in range(start, stop) for p in range(lengths[i])]
            lens = integers(prompt_lengths, runner.device)
            logits = runner.prefill(integers(tokens, runner.device), lens, lens, integers(offsets, runner.device),
                                    integers(tables[start:stop], runner.device), integers(slots, runner.device))
            first = runner.compute.greedy(logits, vocab)[:, 0].cpu().tolist()
            scores.extend(first)
            yield list(zip(range(start, stop), first))
            start = stop

        if (runner.numerics == 'hf' and runner.device.type == 'npu' and batch <= 8 and min(lengths) >= 2048
                and max_new_tokens >= 16 and runner.prefill_group_rows >= 4096):
            from qwen3_pyasc.model.verified_greedy import verified_suffix
            yield from verified_suffix(runner, tables, lengths, scores, max_new_tokens)
            return

        cpu = torch.device('cpu')
        table = integers(tables, cpu)
        for step in range(1, max_new_tokens):
            positions = [n + step - 1 for n in lengths]
            slots = [row[p // 128] * 128 + p % 128 for row, p in zip(tables, positions)]
            _, selected, _ = runner.decode(integers([[token] + [0] * 7 for token in scores], cpu),
                                           integers([p + 1 for p in positions], cpu), table, integers(slots, cpu),
                                           host_inputs=True)
            scores = selected[:, 0].cpu().tolist()
            yield list(enumerate(scores))
