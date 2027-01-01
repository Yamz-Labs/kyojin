"""the one request side of every engine: the Handle the HTTP thread holds, the Session the engine serves (and its stop rule), the mrope ids
of an image prompt"""
from __future__ import annotations

import functools
import queue
import threading
import time
from dataclasses import dataclass, field

from kyojin_core.graph.token_guard import NON_FINITE_ERROR, is_token
from kyojin_core.server.api import Sampling


@functools.cache
def relay() -> queue.SimpleQueue:
    """The way of the events of a served engine to their clients: waking a client thread is a system call, and a round has one per user. The engine
    thread drops (events, event) here, one wake at most, and goes on to its next forward; this thread wakes the clients meanwhile."""
    out = queue.SimpleQueue()

    def run():
        while True:
            events, ev = out.get()
            events.put(ev)
    threading.Thread(target=run, name="kyojin-relay", daemon=True).start()
    return out


SHOW_WAIT_S = 0.02           # the thread of a stream gets this long to go through a token it was just sent (0.1 to 1 ms when nothing holds it)


class Handle:
    """What the HTTP thread holds for one request (kyojin_core.server.api.Handle), for every engine: `engine` only needs wake().
    relayed: the events go through relay() (an engine with its own thread); else send() puts them at once (an engine stepped by its caller)."""

    def __init__(self, engine, relayed: bool = False):
        self._relay = relay() if relayed else None          # chosen once: the events of a request stay in order
        self.events: queue.Queue = queue.Queue()        # ("tok", id) per token, then ("done", reason, stats)
        self.cancelled = threading.Event()
        self._engine = engine
        self.session: "Session | None" = None
        self.shown: bool | None = None                  # False = a stream whose tokens gave its client nothing to read yet; None = nobody reads along
        self.read = 0                                   # tokens that stream went through

    def nothing_shown(self, sent: int) -> bool:
        """a stream went through its `sent` tokens and its client has nothing to read yet: they open the reply's format ([THINK], a message header)"""
        end = time.perf_counter() + SHOW_WAIT_S
        while self.shown is False and self.read < sent and time.perf_counter() < end:
            time.sleep(1e-4)
        return self.shown is False

    def send(self, ev: tuple) -> None:
        if self._relay is None:
            self.events.put(ev)
        else:
            self._relay.put((self.events, ev))

    def cancel(self) -> None:
        self.cancelled.set()
        self._engine.wake()


def mrope_of(ids, spans):
    """the PromptRope of an image prompt when its tower gives mrope ids (vision tower.positions), else None (1-D positions)"""
    v = getattr(spans[0], "vision", None) if spans else None
    got = v.positions(list(ids), spans) if v is not None else None
    if got is None:
        return None
    from kyojin_core.vision.mrope import PromptRope
    pr = PromptRope(got[0])
    if len(pr) != len(ids):
        raise ValueError(f"the tower's mrope ids cover {len(pr)} rows, the prompt has {len(ids)}")
    return pr


@dataclass(eq=False)
class Session:
    sid: int
    ids: list
    max_new: int
    sampling: Sampling
    stop_ids: frozenset
    handle: Handle
    cuts: tuple = ()
    yield_after: int | None = None
    seed: int = 0
    key: object = None
    cache: object = None
    pos: int = 0                    # prompt tokens already in the cache
    cached: int = 0                 # prompt tokens that came from a prefix snapshot
    hasher: object = None
    path: object = ()               # chunk ends of the prefill that built `cache`
    pc_parent: object = None        # prefix-cache key this session's snapshots extend
    n_gen: int = 0
    seg_gen: int = 0                # tokens since the session (re)joined the batch
    last: int = -1                  # last emitted token, not yet fed to the model
    out: list = field(default_factory=list)
    prefilled: bool = False
    kv_bytes: int = 0
    t_submit: float = field(default_factory=time.perf_counter)
    t_start: float = 0.0
    t_first: float = 0.0
    t_done: float = 0.0
    mem_abort: bool = False
    vl: object = None               # image spans of a prompt with images (`ids` holds virtual image ids there: the prefix cache keys on them)
    forks: tuple = ()               # learned divergence points (snapshot points beside the deepest turn cut), set by Engine.submit
    rids: object = None             # the ids the model reads (image token over the spans); None = `ids`
    rope: object = None             # vision.mrope.PromptRope of an image prompt on an mrope pack (3-axis ids, cut per chunk); None = 1-D
    tq_at: int | None = None        # depth where this session's KV turns TurboQuant (runner.tq_cross_at), None = never / done
    reason: str | None = None       # finish reason once decided (stop / length / cancelled), read by the engine that ends the request
    t_last: float = 0.0             # when the last token was emitted (an engine may move it to leave a non-decode pause out of `gap`)
    gap: float = 0.0                # seconds between the last two emitted tokens (0 for the first)
    done_sent: bool = False         # the terminal 'done' event went out (Engine._finish sends it once)
    error: str | None = None        # why the reply ended "error" (set by push), for its done stats
    decode_path: object = "auto"    # rate bucket the engine set ("plain" / None = no single-request rate); "auto": spec when it drafted (Engine._note_rates)
    admit_sid: int | None = None    # the pool session id the admit gave this request
    read_pace: tuple | None = None  # (prompt rows to read, passes, fastest seconds per row) beside decoders (scheduler.LongReadGate)
    spill_tries: int = 0            # expert-spill retries after an OOM (BatchGraphEngine._spill_more)
    oom_restarted: bool = False     # read again from its start after an OOM before its first token (BatchGraphEngine._lane_restart)

    @property
    def n_prompt(self) -> int:
        return len(self.ids)

    # engine.tick lane views (engine.Engine: the lane is the Session itself): no drafter, no lane sampler (Engine samples in its forwards)
    dr = None
    pick = None

    @property
    def s(self) -> Session:
        return self

    @property
    def nxt(self) -> int | None:
        return self.last if self.prefilled else None                 # the next input token once the prompt is in the cache

    @nxt.setter
    def nxt(self, tok: int) -> None:
        self.last = tok                                               # Tick sets it after push accepted the token (push already counted it)

    @property
    def off(self) -> int:
        return self.pos

    @off.setter
    def off(self, v: int) -> None:
        self.pos = v

    def push(self, tok: int, ctx: int = 0, bad_ids=frozenset()) -> str | None:
        """One sampled token of this request: the stop rule of every engine. Returns the finish reason that refuses it (cancelled / length / stop;
        a bad id ends the request like a stop id; NO_TOKEN ends it "error"), else hands it to the client and returns "length" when it was the last one allowed
        (max_new, or the context `ctx` when given), None to go on. The token was emitted iff n_gen grew."""
        if self.handle.cancelled.is_set():
            return "cancelled"
        if self.n_gen >= self.max_new:
            return "length"
        if not is_token(tok):                                          # graph/token_guard: a non-finite row ends its reply, the others go on
            self.error = getattr(self.sampling, "fault", None) or NON_FINITE_ERROR      # or the request's own picker failed
            return "error"
        if tok in self.stop_ids or tok in bad_ids:
            return "stop"
        now = time.perf_counter()
        self.gap = now - self.t_last if self.t_first and self.t_last else 0.0
        if not self.t_first:
            self.t_first = now
        self.t_last = now
        self.n_gen += 1
        self.out.append(tok)
        self.handle.send(("tok", tok))
        if self.n_gen >= self.max_new or (ctx and self.n_prompt + self.n_gen >= ctx):
            return "length"
        return None
