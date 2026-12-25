# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stream scheduling IR and lifetime analysis for the C310 mixed-core target."""

from dataclasses import dataclass, replace
from typing import Tuple

from .graph import Expr, Reduction, fuse


@dataclass(frozen=True)
class Options:
    score_pages: int = 3
    sink_wait: bool = False
    pair_rows: bool = False
    reuse_query: bool = False
    share_key: bool = False
    share_value: bool = False


@dataclass(frozen=True)
class Read:
    """One dependence from an L1 fill to its last MTE1 use."""
    operand: str
    base: int
    width: int
    event: int
    lifetime: str = "job"

    def access(self, job, row, start, stop):
        """Return generation, first use, last use. Works with integers or symbolic expressions."""
        if self.lifetime == "row":
            return row, start == 0, start + 2 >= stop
        if self.lifetime == "pair":
            return job // 2, job % 2 == 0, job % 2 == 1
        return job, True, True


@dataclass(frozen=True)
class Ring:
    capacity: int
    stride: int = 2

    @property
    def distance(self):
        return self.capacity // self.stride

    def page(self, iteration, slot):
        return (iteration * self.stride + slot) % self.capacity

    def conflict(self, count):
        # Compare physical pages with the most recent generation that can alias.
        owner = {self.page(-self.distance, i) for i in range(self.stride)}
        return next((i for i in range(count) if self.page(0, i) in owner), 0)


@dataclass(frozen=True)
class Schedule:
    expr: Expr
    reduction: Reduction
    scores: Ring
    wait_at: Tuple[int, ...]
    row_step: int
    query: Read
    key: Read
    value: Read
    pack_banks: int
    output_banks: int

    @property
    def returns_to_vector(self):
        return self.reduction.normalized or self.reduction.divide_by_length

    def legal(self, f, g):
        if any(type(x) is not int or not 0 <= x < 4 for x in (f, g)):
            return False
        if not self.returns_to_vector and g != max(0, f - 2):
            return False
        s, p, o = self.scores.distance, 2, 1
        return f < s + p and g < p + o and f <= g + s and g <= f + o

    def check(self, pages, groups, f, g):
        if any(type(x) is not int or x < 1 for x in (pages, groups)):
            raise ValueError("positive page and group counts required")
        rows = groups if self.reduction.broadcast else groups * pages
        if rows < 2 or pages < 2 or pages > 512 or groups > 64 or 32 * rows * 16384 >= 2**31:
            raise ValueError("unsupported tile count for double buffering or int32 addressing")
        if self.reduction.broadcast and pages % 2:
            raise ValueError("broadcast products require an even reduction width")
        if self.row_step == 2 and (rows % 2 or pages % 2):
            raise ValueError("interleaving requires complete row and reduction pairs")
        if not self.legal(f, g):
            raise ValueError("illegal or noncanonical issue lags")


def _sink(schedule):
    slots = tuple(schedule.scores.conflict(n) for n in range(1, schedule.scores.stride + 1))
    return replace(schedule, wait_at=slots)


def _interleave(schedule):
    if schedule.reduction.normalized:
        raise ValueError("interleaving would alias the running softmax state")
    return replace(schedule, row_step=2)


def _coalesce(schedule, operand):
    read = getattr(schedule, operand)
    if operand == "query":
        return replace(schedule, query=replace(read, lifetime="row"))
    if schedule.row_step != 2:
        raise ValueError("no adjacent reader with the same reduction index")
    # An even causal row can end with a singleton. Its partner always needs both pages.
    # The fill must cover their union even when the first consumer reads only one.
    if read.width != schedule.scores.stride:
        raise ValueError("incompatible sharing footprint")
    return replace(schedule, **{operand: replace(read, lifetime="pair")})


def lower(expr, options=Options()):
    if type(options.score_pages) is not int or options.score_pages not in (3, 4):
        raise ValueError("supported score rings hold three or four pages")
    if any(type(v) is not bool for k, v in vars(options).items() if k != "score_pages"):
        raise TypeError("schedule switches must be bool")
    reduction = fuse(expr)
    ring = Ring(options.score_pages)
    output = 2 if reduction.normalized else int(reduction.divide_by_length)
    # 32 KiB per score or partial, two padded BF16 pack buffers if they fit.
    # Reserve a separate destination tile, online statistics and four delayed factors.
    budget = 248 * 1024 - 16384 - 5 * 512 - (ring.capacity + output) * 32768
    banks = min(2, budget // 33280)
    if banks < 1:
        raise ValueError("insufficient Vector storage")
    sched = Schedule(expr, reduction, ring, (0, 0), 1, Read("query", 0, 1, 4),
                     Read("key", 2, 2, 0), Read("value", 10, 2, 2), banks, output)
    if options.sink_wait:
        sched = _sink(sched)
    if options.pair_rows:
        sched = _interleave(sched)
    for name, enabled in (("query", options.reuse_query), ("key", options.share_key),
                          ("value", options.share_value)):
        if enabled:
            sched = _coalesce(sched, name)
    return sched
