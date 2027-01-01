# SPDX-License-Identifier: MIT
"""What the server needs from an engine (WP A1 provides the real one; the server codes against this protocol only) and the errors it maps to HTTP codes.

Contract (taken from kyojin_mlx.serve.engine, which the public server runs today):
  engine.ctx                      context tokens one request may use (prompt + reply)
  engine.submit(ids, ...)         queue a request, return a Handle at once. Raises ValueError (400; ContextOverflow: longer than ctx), PromptTooLong (413), MemoryBudgetExceeded (503), SessionRefused (503).
                                  max_new=None means "as long as the context allows": the engine caps every request at the room left, ctx - len(ids) - 1.
  engine.status()                 dict with at least waiting / prefilling / decoding (merged into /health and /v1/stats)
  Optional: engine.stats (dict of numbers), engine.max_step_gap (s), engine.engage() (dict), engine.admin(method, path, body) -> (code, obj) | None,
            engine.request_scope(flags) (context manager), engine.wants_stages (bool).
Handle.events yields ("tok", id) per token, then exactly one ("done", reason, stats). reason: stop | length | cancelled | memory | error | shutdown.
stats: prompt_tokens, completion_tokens, cached_tokens, queue_s, ttft_s, total_s (+ optional draft_n, draft_n_accepted, spec_rounds, gate, spec, stages).
Handle.cancel() must free the slot within one engine tick and still queue the "done" event. Handle.session (optional) carries t_submit, t_start, t_first, cached, n_prompt, n_gen for live timings."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

VID_BASE = 1 << 30                  # token ids from here up are virtual image ids (never accepted in a /v1/completions prompt)


class SessionRefused(RuntimeError):
    """A one-session engine with its session live: HTTP 503."""


class MemoryBudgetExceeded(RuntimeError):
    """Stopped by the memory guard: HTTP 503."""


class ContextOverflow(ValueError):
    """The prompt is longer than the context window: HTTP 400, worded by server/api_errors.overflow in the shape of the route's API."""

    def __init__(self, n_tokens: int, ctx: int):
        super().__init__(f"prompt does not fit the context window ({n_tokens} tokens; this server was started with ctx={ctx})")
        self.n_tokens, self.ctx = n_tokens, ctx


class PromptTooLong(MemoryBudgetExceeded):
    """The prompt cannot fit the memory budget: HTTP 413, the server stays up."""


CONSTRAINT_ERROR = "output constraint failed"   # the start of Sampling.fault and of that reply's error (server/structured; server/http: HTTP 400)


@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    presence_penalty: float = 0.0                 # OpenAI: logit -= p for every token already generated (spec/sampler.penalize)
    frequency_penalty: float = 0.0                # OpenAI: logit -= f * (times generated)
    repetition_penalty: float = 1.0               # HF / llama.cpp repeat_penalty: a generated token's logit / r (> 0) or * r (< 0)
    repeat_last_n: int = 256                      # penalty window over the CONTEXT (prompt + generated; llama.cpp repeat_last_n): N > 0 last N, -1 all, 0 generated only
    ban: tuple = field(default=(), compare=False, repr=False)   # a continuation to exclude: the n-th new token may not be ban[n] while the new tokens equal ban[:n] (server/toolrepeat.py)
    base: int = field(default=0, compare=False, repr=False)      # len(seen) before the first generated token (the seeded prompt tail)
    seen: list = field(default_factory=list, compare=False, repr=False)   # the tokens this request generated (its picker appends) behind the prompt tail seeded by Engine.submit (penalties only)
    constraint: object | None = field(default=None, compare=False, repr=False)   # structured.Grammar of a response_format request (None = free text)
    fault: str | None = field(default=None, compare=False, repr=False)   # why this request's picker gave NO_TOKEN (Session.push: the reply's error)

    @property
    def penalized(self) -> bool:
        return bool(self.presence_penalty or self.frequency_penalty or self.repetition_penalty != 1.0 or self.ban)

    @property
    def numeric(self) -> bool:
        return bool(self.presence_penalty or self.frequency_penalty or self.repetition_penalty != 1.0)

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0 and not self.penalized      # a penalized request draws from the penalized row (temperature ~0: its argmax)


@runtime_checkable
class Handle(Protocol):
    events: "queue.Queue"
    cancelled: threading.Event
    session: Any

    def cancel(self) -> None: ...


@runtime_checkable
class EngineAPI(Protocol):
    ctx: int

    def submit(self, ids: list, *, max_new: int | None = None, sampling: Sampling | None = None, stop_ids=(), cuts=(), vl=None, real_ids=None,
               stages: dict | None = None) -> Handle: ...

    def status(self) -> dict: ...
