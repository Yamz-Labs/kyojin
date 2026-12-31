"""engine.scheduler: the one tick (UnifiedRoundMixin), on a toy engine whose next token is a hash of the whole history (a lost / repeated /
misplaced token changes everything after it). Lone request, 8 lanes, fork wave, spec on / off, cancel."""
import threading

import pytest

from kyojin_core.engine.scheduler import UnifiedRoundMixin
from tests.engine.fakes import nxt

V = 97


class Row(list):
    def argmax(self):
        return max(range(len(self)), key=self.__getitem__)


def row(t):
    r = Row([0.0] * V)
    r[t] = 10.0
    return r


class S:
    def __init__(self, ids, max_new):
        self.ids, self.max_new, self.out = list(ids), max_new, []
        self.handle = type("H", (), {"cancelled": threading.Event()})()
        self.reason = None

    def push(self, t):
        self.out.append(t)
        return "length" if len(self.out) >= self.max_new else None


class L:
    def __init__(self, sid, s):
        self.sid, self.s, self.off, self.nxt, self.dr, self.pick, self.h = sid, s, 0, None, None, None, []


class Toy:
    """engine hooks: lanes with a history list; drafts = the true continuation (oracle) cut to `k`, or wrong ones when `bad`"""
    def __init__(self, spec=0, bad=False, chunk=16, budget=0):
        self.act, self.left, self.calls, self.spec, self.bad, self.chunk, self.budget = {}, [], [], spec, bad, chunk, budget

    def add(self, sid, ids, max_new=6):
        self.act[sid] = L(sid, S(ids, max_new))
        return self.act[sid]

    # kernels
    def lanes(self): return tuple(self.act.values())
    def leave(self, ln, reason, extra=None):
        self.act.pop(ln.sid); ln.s.reason = reason; self.left.append((ln.sid, reason))
    def push(self, s, t): return s.push(t)
    def feed(self, s): return s.ids
    def next_cut(self, ln): return 0
    def mix_budget(self): return self.budget
    def mix_rows(self, dec, budget): return max(0, budget - len(dec))
    def lone_rows(self, budget): return self.chunk

    def forward_prefill(self, ln, part, on_chunk):
        self.calls.append(("pf", ln.sid, len(part)))
        ln.h.extend(part)
        return row(nxt(ln.h))

    def forward_decode(self, dec):
        self.calls.append(("dec", len(dec)))
        out = []
        for ln in dec:
            ln.h.append(ln.nxt)
            out.append((ln, [nxt(ln.h)]))
        return out

    def forward_mixed(self, dec, packed):
        self.calls.append(("mix", len(dec), len(packed)))
        toks = []
        for ln in dec:
            ln.h.append(ln.nxt); toks.append(nxt(ln.h))
        out = {}
        for ln, part, _ in packed:
            ln.h.extend(part); out[ln.sid] = row(nxt(ln.h))
        return out, toks

    def lane_row(self, out, ln): return out[ln.sid]

    # speculation (optional)
    def draft(self, dec):
        if not self.spec:
            return None
        res = {}
        for ln in dec:
            h, d = list(ln.h) + [ln.nxt], []
            for _ in range(self.spec):
                t = nxt(h)
                d.append((t + 1) % V if self.bad else t)
                h.append(d[-1])
            res[ln] = d
        return res

    def verify(self, dec, drafts):
        self.calls.append(("ver", len(dec)))
        out = []
        for ln in dec:
            h, acc = list(ln.h), []
            h.append(ln.nxt)
            t = nxt(h)
            acc.append(t)
            for d in drafts[ln]:
                if d != t:
                    break
                h.append(d); t = nxt(h); acc.append(t)
            ln.h.extend([ln.nxt] + acc[:-1])
            out.append((ln, acc))
        return out

def ref(ids, n):
    h, out = list(ids), []
    for _ in range(n):
        t = nxt(h); out.append(t); h.append(t)
    return out


class Eng(UnifiedRoundMixin):
    """the toy as an engine: hook `_x` = its `x`; one speculative round per decode-only tick when it drafts"""
    def __init__(self, b):
        self.b, self.stats = b, {}
        for n in ("lanes", "leave", "push", "feed", "next_cut", "mix_budget", "mix_rows", "lone_rows", "forward_prefill",
                  "forward_decode", "forward_mixed", "lane_row"):
            setattr(self, "_" + n, getattr(b, n))

    def _slice_marks(self, ln, hn, last):
        pass

    def _spec_round(self, dec, prefilling=False):
        drafts = None if prefilling else self.b.draft(dec)
        return list(self.b.verify(dec, drafts)) if drafts else None


def run(b, cap=500):
    eng = Eng(b)
    for _ in range(cap):
        if not b.act:
            return eng
        eng._tick()
    raise AssertionError("did not finish")


def test_lone_request():
    b = Toy(); ids = list(range(1, 40)); ln = b.add(1, ids, 7)
    run(b)
    assert ln.s.out == ref(ids, 7) and b.left == [(1, "length")]
    assert [c for c in b.calls if c[0] == "pf"] == [("pf", 1, 16), ("pf", 1, 16), ("pf", 1, 7)]


@pytest.mark.parametrize("budget", [0, 64])
def test_eight_lanes(budget):
    b = Toy(budget=budget); want = {}
    for i in range(8):
        ids = [(i * 5 + j) % 90 + 1 for j in range(20 + 3 * i)]
        b.add(i, ids, 6 + i); want[i] = (ids, 6 + i)
    lanes = dict(b.act)
    run(b)
    for i, (ids, n) in want.items():
        assert lanes[i].s.out == ref(ids, n)
    assert len(b.left) == 8 and all(r == "length" for _, r in b.left)
    if budget:
        assert any(c[0] == "mix" for c in b.calls)
    assert any(c[0] == "dec" and c[1] > 1 for c in b.calls) or budget


def test_fork_wave_shared_prefix():
    base = list(range(1, 60)); b = Toy(budget=48); want = {}
    for i in range(8):
        ids = base + [70 + i, 71 + i]
        b.add(i, ids, 5); want[i] = ids
    lanes = dict(b.act)
    run(b)
    for i, ids in want.items():
        assert lanes[i].s.out == ref(ids, 5)


@pytest.mark.parametrize("bad", [False, True])
def test_spec_on_off_identical(bad):
    ids = list(range(3, 50))
    plain, spec = Toy(), Toy(spec=3, bad=bad)
    a, c = plain.add(1, ids, 12), spec.add(1, ids, 12)
    run(plain); run(spec)
    assert a.s.out == c.s.out == ref(ids, 12)
    n_ver = sum(1 for x in spec.calls if x[0] == "ver")
    assert n_ver > 0
    n_dec = sum(1 for x in plain.calls if x[0] == "dec")
    assert (n_ver < n_dec - 1) if not bad else (n_ver >= n_dec - 1)   # oracle drafts: fewer rounds; wrong drafts: one token a round


def test_spec_not_while_a_prompt_joins():
    b = Toy(spec=3, budget=0)
    b.add(1, list(range(1, 10)), 8)
    eng = Eng(b)
    for _ in range(2):
        eng._tick()                      # prompt, then the first decode rounds
    b.add(2, list(range(1, 80)), 3)     # joins: its prefill ticks are plain for lane 1
    pre = len(b.calls)
    eng._tick()
    assert b.calls[pre][0] == "pf"


def test_cancelled_lane_leaves():
    b = Toy(); ln = b.add(1, list(range(1, 30)), 50)
    eng = Eng(b); eng._tick()
    ln.s.handle.cancelled.set(); eng._tick()
    assert b.left == [(1, "cancelled")]
