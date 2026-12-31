# SPDX-License-Identifier: MIT
"""Rate-driven 2-user hand-over: may a DRAFTING lone lane give up its draft to batch with the one queued request?
It does when two lanes batched emit at least as many tok/s as the lone lane does now. Both rates are measured on this engine's
own decode rounds; the pair rate is probed once (hand over) while it is unknown. A lane that does not draft never asks.
Whatever the rates say, the queued request waits WAIT_MAX_S at most: a lone run holds the engine until its reply ends."""
from __future__ import annotations

import time

LONE_MIN_TOK = 32          # tokens of the current lone run before its rate counts
PAIR_SKIP = 2              # first two-lane rounds (graph captures) are not measured
PAIR_MIN = 8               # two-lane rounds before the pair rate counts
DECAY = 0.98               # per two-lane round: the pair rate follows the context
WAIT_MAX_S = 5.0           # seconds a queued request waits for a drafting lone run before it is handed over anyway


class Handover:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.clear()

    def clear(self) -> None:
        """forget both rates (warm-up rounds, a changed flag)"""
        self._skipped = self._pair_n = 0
        self._pair_tok = self._pair_s = 0.0
        self.lone_reset()

    def lone_reset(self) -> None:
        """a lone run starts or ends: its rate is its own request's, at its own acceptance and context"""
        self._t = None
        self._tok = self._s = 0.0

    def lone_round(self, n: int) -> None:
        """the lone run emitted n tokens; the first call only starts the clock (arming, captures)"""
        t = self.clock()
        if self._t is not None:
            self._tok += n
            self._s += t - self._t
        self._t = t

    def pair_round(self, n: int, seconds: float) -> None:
        """one decode round of exactly two lanes emitted n tokens in `seconds`"""
        if self._skipped < PAIR_SKIP:
            self._skipped += 1
            return
        self._pair_n += 1
        self._pair_tok = self._pair_tok * DECAY + n
        self._pair_s = self._pair_s * DECAY + seconds

    def overdue(self, queued_at: float) -> bool:
        """has a request submitted at `queued_at` (this clock) waited WAIT_MAX_S?"""
        return self.clock() - queued_at >= WAIT_MAX_S

    @property
    def lone_tok_s(self):
        return self._tok / self._s if self._tok >= LONE_MIN_TOK and self._s > 0 else None

    @property
    def pair_tok_s(self):
        return self._pair_tok / self._pair_s if self._pair_n >= PAIR_MIN and self._pair_s > 0 else None

    def pays(self) -> bool:
        lone = self.lone_tok_s
        if lone is None:
            return False
        pair = self.pair_tok_s
        return pair is None or pair >= lone
