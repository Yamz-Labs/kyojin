# SPDX-License-Identifier: MIT
"""What is left of the warm-up once the port is open, for any backend: jobs made of small pieces, run by the serving loop while no request is in flight.

A job is a function that returns a generator: every `next` runs one piece, and closing it (a request arrived) puts back what it holds, in its `finally`.
A job that was closed is started again at the next idle time: it keeps by itself the list of what it still has to do. A request waits for the piece in
flight at most: the longest one, and the longest wait of a request, are in the log and in /health (`idle_warm`)."""
from __future__ import annotations

import collections
import time

from kyojin_core.engine.lanes import exc_summary

QUIET_S = 0.25                           # idle time before the pieces go on, after the port opens and after a request: a client that is there at once never meets one


class IdleWarm:
    def __init__(self, log=print):
        self.log, self.jobs, self.gen = log, collections.deque(), None
        self.opened = None                                      # when the port opened
        self.pieces, self.spent, self.longest, self.wait = 0, 0.0, (0.0, ""), 0.0

    def add(self, name: str, make) -> None:
        self.jobs.append((name, make))

    def clear(self) -> None:
        self.pause()
        self.jobs.clear()

    def due(self, idle_s: float) -> bool:
        return bool(self.jobs) and self.opened is not None and min(idle_s, time.perf_counter() - self.opened) >= QUIET_S

    def step(self) -> None:
        """one piece of the first job; a job that fails is dropped, never the server"""
        name, make = self.jobs[0]
        t0, done = time.perf_counter(), False
        try:
            if self.gen is None:
                self.gen = make()
            done = next(self.gen, self) is self
        except Exception as exc:                                       # noqa: BLE001
            self.log(f"idle warm-up: {name} skipped: {exc_summary(exc, 160)}")
            done = True
        if done:
            self.gen = None
            self.jobs.popleft()
        dt = time.perf_counter() - t0
        self.pieces, self.spent, self.longest = self.pieces + 1, self.spent + dt, max(self.longest, (dt, name))
        if not self.jobs:
            self.log(f"idle warm-up done: {self.pieces} pieces, {self.spent:.1f}s, longest {self.longest[0] * 1e3:.0f} ms ({self.longest[1]}), "
                     f"longest wait of a request {self.wait * 1e3:.0f} ms")

    def pause(self, since: float | None = None) -> None:
        """work arrived (`since` = when its request was queued): the job in flight puts back what it holds"""
        gen, self.gen = self.gen, None
        if gen is not None:
            try:
                gen.close()
            except Exception as exc:                                   # noqa: BLE001
                self.log(f"idle warm-up: {self.jobs[0][0]} not closed: {exc_summary(exc, 160)}")
        if since is not None and gen is not None:
            self.wait = max(self.wait, time.perf_counter() - since)

    def status(self) -> dict:
        return {"jobs_left": len(self.jobs), "pieces": self.pieces, "longest_ms": round(self.longest[0] * 1e3, 1), "longest_wait_ms": round(self.wait * 1e3, 1)}
