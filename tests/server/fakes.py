"""A fake engine, tokenizer and chat family: the server is tested without a model, without mlx, without torch."""
from __future__ import annotations

import queue
import threading
import time

from kyojin_core.chat import ChatError, Rendered
from kyojin_core.chat.events import ParserBase
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.server.engine_hooks import EngineHooks


class ByteTok:
    """One token per UTF-8 byte: a multi-byte character is always cut by a token boundary."""

    def __len__(self):
        return 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


class TextParser(ParserBase):
    def feed(self, text):
        return [("content", text)] if text else []

    def finish(self):
        return []


class FakeFamily(FamilyBase):
    name = "fake"
    vision = None

    def render(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ChatError("messages must be a non-empty array")
        if body.get("tools") and body.get("explode"):
            raise TypeError("template cannot take this schema")
        return Rendered("\n".join(str(m.get("content", "")) for m in msgs) + "\nA:", tools=body.get("tools"))

    def parser(self, rendered):
        return TextParser()


class FakeHandle:
    def __init__(self, engine):
        self.events = queue.Queue()
        self.cancelled = threading.Event()
        self.session = None
        self._engine = engine

    def cancel(self):
        self.cancelled.set()


class FakeEngine(EngineHooks):
    """Answers every request with `reply` (bytes, one token each), capped at max_new and at the room left. `slots` live requests at most;
    a cancelled request frees its slot on the next tick."""

    def __init__(self, ctx=256, reply="Hello, wörld! 日本語 🙂", delay=0.0, slots=2):
        self.ctx, self.reply, self.delay, self.slots = ctx, reply.encode("utf-8"), delay, slots
        self.live = 0
        self.lock = threading.Lock()
        self.submitted = []
        self.stats = {}

    def status(self):
        return {"sessions": self.slots, "waiting": 0, "prefilling": 0, "decoding": self.live}

    def submit(self, ids, *, max_new=None, sampling=None, stop_ids=(), cuts=(), vl=None, real_ids=None, stages=None):
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) >= self.ctx:
            raise ValueError("context length exceeded")
        room = self.ctx - len(ids) - 1
        limit = room if max_new is None else min(max_new, room)
        h = FakeHandle(self)
        self.submitted.append({"ids": list(ids), "limit": limit, "sampling": sampling})
        with self.lock:
            self.live += 1
        threading.Thread(target=self._run, args=(h, len(ids), limit), daemon=True).start()
        return h

    def _run(self, h, n_prompt, limit):
        n, reason, t0 = 0, "stop", time.perf_counter()
        for b in self.reply:
            if h.cancelled.is_set():
                reason = "cancelled"
                break
            if n >= limit:
                reason = "length"
                break
            h.events.put(("tok", b))
            n += 1
            if self.delay:
                time.sleep(self.delay)
        with self.lock:
            self.live -= 1
        t = time.perf_counter() - t0
        h.events.put(("done", reason, {"prompt_tokens": n_prompt, "completion_tokens": n, "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.001, "total_s": t + 0.001}))


class Gate(threading.Event):
    """holds the toy engine at one point (its first prefill piece, its first decode step) until set(). reached() returns once the engine is there:
    what is submitted next arrives while it is held, however slow the host is (a sleep only bets on it)"""

    def __init__(self):
        super().__init__()
        self._inside = threading.Event()

    def wait(self, timeout=None):
        self._inside.set()
        if not super().wait(120):
            raise RuntimeError("the gate was never opened")
        return True

    def rearm(self):
        self.clear()
        self._inside.clear()

    def reached(self):
        if not self._inside.wait(120):
            raise RuntimeError("the engine never reached the gate")
