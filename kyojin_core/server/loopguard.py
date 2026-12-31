"""Loop guard for a served reply (flag loop_guard). Pure Python, CPU only, no model.

A sampled or greedy thinking block can fall into a loop that never ends by itself. A heading, an equation or a table row that only comes back now
and then is not one, so `ThinkGuard` cuts what repeats without end, read on the text every CHECK_CHARS new chars (`loops`):

  exact  the tail is one block of at most MAX_BLOCK chars repeated back to back, COPIES times or more and SPAN chars or more in all
  dense  the last WINDOW chars compress (zlib) to under RATIO of their size: a loop that drifts, with no exact period

The answer and the tool calls have their own rules (`ContentGuard`: valid code repeats lines).

`ThinkGuard.feed(tokens, text)` returns None or {"kind", "at" (chars of thinking text when it fired), "tokens"}.
`ReplyGuard` is the per-request state of the response: one forced close of the think block, a second loop ends the request."""
from __future__ import annotations

import zlib
from collections import Counter
from kyojin_core.ext.mlx import flags as _flags

MAX_PERIOD = 64
CONTENT_PERIOD_K, CONTENT_PERIOD_MIN_SPAN = 8, 128   # stricter threshold for runaway loops of the answer
SUSTAIN = 4096                             # tokens a loop must last in the answer or a tool call: both hold zero tables and equal rows, and half a file is worse than a late stop
CALL_SUSTAIN = SUSTAIN                     # former name
CONTENT_TEXT_WINDOW, CONTENT_TEXT_RATIO = 2000, 0.22
CONTENT_SPAN_TAIL, CONTENT_SPAN_LEN, CONTENT_SPAN_MIN = 4000, 60, 5
CHECK_EVERY = 16                           # tokens between two evaluations of the answer's text rule
CHECK_CHARS = 256                          # new chars of thinking text between two evaluations of `loops`
WINDOW, RATIO = 12000, 0.12                # dense: normal traces never went under 0.245 at this window
COPIES, SPAN, MAX_BLOCK, PROBE = 4, 4000, 8000, 64    # exact: the longest normal repeat with 4+ copies was 166 chars
KEEP = COPIES * MAX_BLOCK                  # thinking text the two rules can read back


def enabled() -> bool:
    """Flag loop_guard (KYOJIN_LOOP_GUARD, default on), read per request."""
    return _flags.value("loop_guard") not in ("0", "")


def loops(t: str) -> str | None:
    """"exact" / "dense" when the text ends in a loop, else None"""
    probe, end = t[-PROBE:], len(t) - 1
    for _ in range(4):
        i = t.rfind(probe, max(0, len(t) - MAX_BLOCK - PROBE), end)
        if i < 0:
            break
        period = len(t) - PROBE - i
        need = max(COPIES * period, SPAN)
        if len(t) >= need and t[-(need - period):] == t[-need:-period]:
            return "exact"
        end = i + PROBE - 1
    w = t[-WINDOW:]
    if len(w) == WINDOW and len(zlib.compress(b := w.encode())) < RATIO * len(b):
        return "dense"
    return None


class PeriodRuns:
    """The period rule of the answer guard: run[n] = how many tokens in a row equal the token n back. Only the periods whose run is alive are kept, so a
    token costs its matches in the last MAX_PERIOD tokens (none for most), not MAX_PERIOD comparisons on the HTTP thread of every user."""

    def __init__(self, k: int, min_span: int):
        self.need = [max(n * (k - 1), min_span - n) for n in range(MAX_PERIOD + 1)]
        self.n = 0                          # tokens seen
        self.at: dict = {}                  # token -> its positions, latest first, at most MAX_PERIOD back when it was last seen
        self.run: dict = {}                 # period -> run length (> 0), ascending

    def push(self, t: int) -> int | None:
        """the smallest period whose run is long enough after token t, else None"""
        i, old = self.n, self.run
        self.n = i + 1
        pos = self.at.get(t)
        if pos is None:
            self.at[t] = [i]
            if old:
                self.run = {}
            return None
        near = [j for j in pos if i - j <= MAX_PERIOD]
        run = self.run = {i - j: old.get(i - j, 0) + 1 for j in near}
        self.at[t] = [i, *near]
        need = self.need
        for n, r in run.items():
            if r >= need[n]:                # the longer periods are not looked at: they keep the run they had
                self.run = {**{m: v for m, v in run.items() if m <= n}, **{m: v for m, v in old.items() if m > n}}
                return n
        return None


class ThinkGuard:
    def __init__(self):
        self.tokens = 0
        self.text = ""                      # tail of the thinking text, at least KEEP chars
        self.chars = 0                      # chars of thinking text seen
        self.checked = 0                    # `chars` at the last evaluation

    def feed(self, tokens, text: str = "") -> dict | None:
        self.tokens += len(tokens)
        self.text += text
        self.chars += len(text)
        if len(self.text) > 2 * KEEP:
            self.text = self.text[-KEEP:]
        if self.chars - self.checked < CHECK_CHARS:
            return None
        self.checked = self.chars
        kind = loops(self.text[-KEEP:])
        return {"kind": kind, "at": self.chars, "tokens": self.tokens} if kind else None


THINK_CLOSE = "</think>"                   # the close tag of the ds41 / qwen / glm templates; the server closes with chat.think_tags(family)[1] (Hy4: </think:6124c78e>)


def in_think(parser) -> bool:
    """The reply parser is inside a think block (ds41 / glm parsers carry `mode`, the qwen one wraps a splitter that does)."""
    return parser.think_mode == "reasoning"


class ContentGuard:
    """High-threshold verbatim loop guard for non-thinking output (content / tool calls).
    Catches both short-period token loops (period <= 64) and long-period verbatim text loops (e.g. repeated multi-line blocks)
    without false-positiving on normal code or tables."""

    def __init__(self, min_span: int = CONTENT_PERIOD_MIN_SPAN, sustain: int = 0):
        self.ids: list = []
        self.runs = PeriodRuns(CONTENT_PERIOD_K, min_span)
        self.text = ""
        self.last_check = 0
        self.sustain = sustain              # tokens the text rule must hold before it fires
        self.since: int | None = None       # where it began to hold

    def feed(self, tokens, text: str = "") -> dict | None:
        if text:
            self.text += text
            if len(self.text) > 3 * CONTENT_SPAN_TAIL:
                self.text = self.text[-2 * CONTENT_SPAN_TAIL:]
        ids = self.ids
        for t in tokens:
            ids.append(int(t))
            if (n := self.runs.push(ids[-1])) is not None:
                return {"kind": "content_period", "tokens": len(ids), "period": n}
        if len(ids) - self.last_check >= CHECK_EVERY:
            self.last_check = len(ids)
            w, held = self.text[-CONTENT_TEXT_WINDOW:], False
            if len(w) >= CONTENT_TEXT_WINDOW and len(zlib.compress(w.encode())) / len(w.encode()) < CONTENT_TEXT_RATIO:
                t = self.text[-CONTENT_SPAN_TAIL:]
                if max(Counter(t[i:i + CONTENT_SPAN_LEN] for i in range(len(t) - CONTENT_SPAN_LEN + 1)).values(), default=0) >= CONTENT_SPAN_MIN:
                    held = True
                    self.since = len(ids) if self.since is None else self.since
                    if len(ids) - self.since >= self.sustain:
                        return {"kind": "content_text", "tokens": len(ids)}
            if not held:
                self.since = None
        return None


class ReplyGuard:
    """The guard of one served reply, driven by the HTTP thread that streams it.

    observe(toks, events, was_think) after every batch of tokens: "loop" when thinking loops (caller may force-close the think block once),
    "content_loop" when non-thinking output enters a sustained verbatim token loop (caller stops the reply cleanly)."""

    def __init__(self, parser):
        self.parser = parser
        self.on = enabled()
        self.think_on = self.on and parser.think_mode is not None
        self.mon = ThinkGuard()
        self.cmon = ContentGuard(SUSTAIN, SUSTAIN)
        self.tmon = ContentGuard(SUSTAIN, SUSTAIN)
        self.in_call = False                # the last text the parser gave was a tool call's
        self.gen: list = []                 # every token the reply produced so far (the prompt of a resumed request)
        self.used = False
        self.hit: dict | None = None

    def observe(self, toks, events, was_think: bool) -> str | None:
        self.gen.extend(int(t) for t in toks)
        if not self.on:
            return None
        if was_think and self.think_on:
            text = "".join(ev[1] for ev in events if ev[0] == "reasoning")
            self.hit = self.mon.feed(toks, text)
            if self.hit and not in_think(self.parser):           # the block closed inside this batch: nothing left to close
                self.hit = None
            return "loop" if self.hit else None
        if not was_think:
            ctext = "".join(ev[1] for ev in events if ev[0] == "content")
            if any(ev[0] in ("tool_start", "tool_args") for ev in events):
                self.in_call = True
            elif ctext.strip():
                self.in_call = False
            if self.in_call or self.parser.think_mode in ("tool", "call"):        # a family that holds the call's text to its end names the block
                self.hit = self.tmon.feed(toks, "".join(ev[2] for ev in events if ev[0] == "tool_args"))
            else:
                self.hit = self.cmon.feed(toks, ctext)
            return "content_loop" if self.hit else None
        return None

    def eos_open(self, reason: str) -> bool:
        """The engine ended the turn on a stop token while the think block is still open."""
        return self.think_on and reason == "stop" and in_think(self.parser)

    def closes(self) -> bool:
        """True once per request: the caller closes the think block and lets the model answer. False: the request ends."""
        if self.used:
            return False
        self.used = True
        return True
