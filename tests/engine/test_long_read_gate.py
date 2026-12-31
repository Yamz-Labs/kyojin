"""scheduler.LongReadGate over the one tick, with a simulated clock: a pass reads the rows its limit in seconds allows, a prompt of several passes leaves the
decoders their share of the time; a prompt one pass ends keeps its passes, its order and its tokens."""
import time

import pytest

from kyojin_core.engine import scheduler as S
from kyojin_core.engine.request import SHOW_WAIT_S, Handle
from kyojin_core.engine.scheduler import UnifiedRoundMixin
from tests.engine.test_tick import Fake, L, Row

ROWS, ROUND_S = 100, 0.1


class Clocked(Fake):
    """a pass of n prompt rows takes pass_s(n) seconds, a decode round ROUND_S; `ticks` = what ran, `at` = when each lane got its tokens"""
    _tick = UnifiedRoundMixin._tick

    def __init__(self, lanes, pass_s, gated=True, drafting=False, cap=ROWS, round_s=ROUND_S, room=10 ** 6):
        super().__init__(lanes, budget=ROWS, rows=ROWS)
        self.now, self.pass_s, self.ticks, self.at, self.drafts, self.cap, self.round_s = 0.0, pass_s, [], {}, drafting, cap, round_s
        self.room = room                                                             # rows the memory takes
        if gated:
            self._long_gate = S.LongReadGate()

    def _clock_now(self):
        return self.now

    def _mix_rows(self, dec, budget):
        if not dec or self._long_gate is None:
            return min(budget, self.room)
        self._long_gate.asked = min(self._long_gate.rows(budget, self.cap), self.room)
        return self._long_gate.asked

    def _push(self, s, t):
        self.at.setdefault(id(s), []).append(self.now)
        return s.push(t)

    def _drafting(self, dec):
        return self.drafts

    def _spec_round(self, dec, prefilling):
        return None

    def _forward_mixed(self, dec, packed):
        self.now += self.pass_s(sum(len(p) for _, p, _ in packed))
        self.ticks.append(("pass", len(dec), tuple((ln.sid, len(p)) for ln, p, _ in packed)))
        out, toks = super()._forward_mixed(dec, packed)
        return {k: Row([0, 1]) for k in out}, toks

    def _forward_decode(self, dec):
        self.now += self.round_s
        self.ticks.append(("round", len(dec)))
        return super()._forward_decode(dec)

    def until(self, stop, cap=100000):
        for _ in range(cap):
            if stop():
                return self
            self._tick()
        raise AssertionError("the read never ended")


def writers(n):
    out = [L(i + 1, 1, max_new=10 ** 9) for i in range(n)]
    for ln in out:
        ln.off, ln.nxt = 1, 5
    return out


def read(rows, n_writers=2, pass_s=lambda n: n * 0.01, **kw):
    r = L(50, rows, max_new=10 ** 9)
    e = Clocked([*writers(n_writers), r], pass_s, **kw)
    return e.until(lambda: r.nxt is not None), r


def passes(e):
    return [sum(n for _, n in t[2]) for t in e.ticks if t[0] == "pass"]


def longest_gap(e):
    at = e.at[id(e.act[1].s)]
    return max(b - a for a, b in zip(at, at[1:]))


@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("rows, share", [(20 * ROWS, S.PF_SHARE), (100 * ROWS, S.PF_LONG_SHARE)])
def test_a_read_of_several_passes_leaves_the_decoders_their_share(drafting, rows, share):
    free, _ = read(rows, gated=False, drafting=drafting)                             # passes of 1 s
    held, _ = read(rows, drafting=drafting)
    rounds = sum(t[0] == "round" for t in held.ticks)
    assert rounds * ROUND_S == pytest.approx(rows * 0.01 * (1 - share) / share, rel=0.2)      # paid in whole rounds
    assert passes(held) == passes(free)                                              # the same passes, rounds between them
    assert longest_gap(held) <= 1.0 + 2 * ROUND_S + 1e-6                             # never two passes without a token


def line(fixed, row):
    return lambda n: fixed + row * n


def test_a_fast_card_reads_full_passes():
    """0.1 s + 1 ms a row, 700 rows in memory: both sides win over passes of 100 rows"""
    small, _ = read(16000, pass_s=line(0.1, 0.001), gated=False, round_s=0.02)
    e, _ = read(16000, pass_s=line(0.1, 0.001), cap=700, round_s=0.02)
    assert passes(e)[0] == ROWS and set(passes(e)[1:-1]) == {700}                    # one pass timed is enough
    tok_s = lambda x: len(x.at[id(x.act[1].s)]) / x.now
    assert e.now < 0.8 * small.now and tok_s(e) > 1.5 * tok_s(small)


def test_a_slow_card_stops_at_the_longest_wait():
    e, _ = read(40000, pass_s=line(0.3, 0.01), cap=8000)
    assert longest_gap(e) <= S.PASS_GAP_S + 2 * ROUND_S
    assert min(passes(e)[8:-1]) >= 115                                               # 120 rows take 1.5 s: the estimate gets there from below
    assert all(a <= b for a, b in zip(passes(e), passes(e)[1:-1]))


def test_a_pass_already_over_the_limit_keeps_its_rows():
    assert set(passes(read(1000, pass_s=line(5.0, 0.01), cap=8000)[0])) == {ROWS}    # smaller ones would be nearly all fixed cost


def test_one_slow_pass_is_forgotten():
    seen = []
    e, _ = read(20000, pass_s=lambda n: 0.1 + 0.001 * n + (9.0 if len(seen) == 5 else 0.0) * (not seen.append(n)), cap=800)
    assert passes(e)[6] < 800 and set(passes(e)[7:-1]) == {800}


def test_no_room_in_memory_teaches_nothing():
    """slices the memory cuts short are nearly all fixed cost: the rows asked for stay what the full passes said"""
    g = S.LongReadGate()
    s = L(1, 5000)
    g.rows(100, 800); g.passed([(s.s, 100, 5000)], 0.1)
    assert g.rows(100, 800) == 800
    g.passed([(s.s, 16, 4900)], 1.0)
    assert g.rows(100, 800) == 800 and g.rows(100, 300) == 300


def test_a_prompt_of_one_pass_keeps_its_ticks():
    for rows in (50, ROWS):
        assert read(rows)[0].ticks == read(rows, gated=False)[0].ticks


def test_a_slow_first_pass_does_not_price_the_read():
    def slow_first():
        seen = []
        return lambda n: 20.0 if not seen and not seen.append(1) else n * 0.01
    alone = sum(t[0] == "round" for t in read(10 * ROWS, pass_s=slow_first())[0].ticks)
    assert alone * ROUND_S < 20 / 4 + 9 / 4 + 2                                      # the share of a read under PF_LONG_S, not the one of 200 s


def test_no_decoder_no_wait():
    assert read(100 * ROWS, n_writers=0)[0].ticks == read(100 * ROWS, n_writers=0, gated=False)[0].ticks


def _late(gated):
    long, short = L(50, 100 * ROWS, max_new=10 ** 9), L(51, ROWS, max_new=10 ** 9)
    e = Clocked([*writers(2), long], lambda n: n * 0.01, gated=gated)
    e.until(lambda: long.off >= 40 * ROWS)
    t0, e.act[51] = e.now, short
    e.until(lambda: short.nxt is not None)
    return e.now - t0, e, long, short


def test_a_short_prompt_is_not_held_by_the_long_one():
    held, free = _late(True)[0], _late(False)[0]
    assert held <= free + 1e-6


def test_short_prompts_without_end_do_not_stop_the_long_read():
    long = L(50, 60 * ROWS, max_new=10 ** 9)
    e = Clocked([*writers(1), long], lambda n: n * 0.01)
    e.until(lambda: long.off >= 10 * ROWS)
    sid = 100
    while long.nxt is None:
        if not any(ln.nxt is None and ln is not long for ln in e.act.values()):
            for k in [k for k in e.act if k >= 100]:
                e.act.pop(k)
            sid += 1
            e.act[sid] = L(sid, ROWS // 2, max_new=10 ** 9)
        e._tick()
        assert e.now < 300


def test_a_pass_with_nobody_decoding_does_not_size_the_ones_beside_decoders():
    g = S.LongReadGate()
    g.learn_alone(2400, 2.6)
    assert g.rows(2048, 8192) == 2048


@pytest.mark.parametrize("floor, cap, n, dt, then", [                                # passes recorded beside decoders, and the one that follows
    (511, 2047, 2047, 1.09, 2047), (511, 2047, 2047, 0.29, 2047),                    # a fast card keeps its full passes
    (2047, 8192, 2047, 3.3, 2047),                                                   # a slow one the fewest rows
    (2047, 8192, 5954, 3.06, 2918), (2047, 8192, 2047, 1.15, 2670)])                 # 3 s bought 5 % more rows a second
def test_a_pass_beside_decoders_aims_at_half_of_one_alone(floor, cap, n, dt, then):
    g = S.LongReadGate()
    g.passed([(L(1, 10 ** 5).s, n, 10 ** 5)], dt)
    g.learn_alone(n, dt)
    assert g.rows(floor, cap) == then and g.alone == pytest.approx(2 * g.fits)


def own_share(e):
    """the decoders' part of the time in ticks of their own"""
    return sum(t[0] == "round" for t in e.ticks) * e.round_s / e.now


@pytest.mark.parametrize("drafting", [False, True])
def test_a_prompt_the_memory_cuts_in_passes_is_a_long_read(drafting):
    """90 rows would be one pass of 100; 15 rows fit, so it takes 6"""
    e, _ = read(90, room=15, drafting=drafting)
    assert passes(e) == [15] * 6 and own_share(e) >= 0.9 * (1 - S.PF_SHARE)


def stream(rows, every, secs=60.0, first=(), **kw):
    """one prompt of `rows` rows every `every` seconds beside two decoders: (engine, longest wait of a prompt for its first pass)"""
    e = Clocked([*writers(2), *first], lambda n: 0.1 + n * 0.01, **kw)
    due, sid, came, waits = 0.0, 100, {}, []
    while e.now < secs:
        while due <= e.now:
            sid += 1; e.act[sid] = L(sid, rows, max_new=10 ** 9); came[sid] = due; due += every
        n = len(e.ticks); t0 = e.now
        e._tick()
        for t in e.ticks[n:]:
            waits += [t0 - came.pop(k) for k, _ in (t[2] if t[0] == "pass" else ()) if k in came]
        for k in [k for k, ln in e.act.items() if k > 100 and ln.nxt is not None]:
            e.act.pop(k)                                                             # it answered: only the first two decode
    return e, max(waits)


@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("rows, every", [(50, 0.4), (50, 0.65), (90, 1.05)])         # more than the card reads; just what it reads; one pass each
def test_short_prompts_without_end_leave_the_decoders_their_share(drafting, rows, every):
    assert own_share(stream(rows, every, drafting=drafting)[0]) >= 0.9 * (1 - S.PF_SHARE)


def test_a_short_prompt_alone_starts_at_once():
    e, wait = stream(50, 4.0)
    assert wait <= ROUND_S + 1e-6 and passes(e) == [50] * 15
    held = _late(True)[1]                                                            # beside a long read too: the tick after it came reads it
    i = next(i for i, t in enumerate(held.ticks) if t[0] == "pass" and any(k == 51 for k, _ in t[2]))
    before = [t for t in held.ticks[:i] if t[0] == "pass"]
    assert sum(n for t in before for _, n in t[2]) == 40 * ROWS


def test_short_prompts_beside_a_long_read_starve_nobody():
    long = L(50, 40 * ROWS, max_new=10 ** 9)
    e, wait = stream(30, 2.0, secs=120.0, first=[long])
    assert long.nxt is not None and own_share(e) >= 0.9 * (1 - S.PF_SHARE) and wait < 3.0


def first_reply(opening, **kw):
    """a short and a long prompt come together, nobody decodes; the short one's stream has something to show from its token number `opening` on (None: no stream)"""
    short, long = L(1, 50, max_new=10 ** 9), L(2, 30 * ROWS, max_new=10 ** 9)
    e = Clocked([short, long], lambda n: n * 0.01, **kw)
    s, push = short.s, short.s.push
    s.handle, s.n_gen, s.t_first = Handle(None), 0, 0.0
    s.handle.shown = None if opening is None else False

    def pushed(t):
        s.n_gen += 1
        s.t_first = s.t_first or e.now
        s.handle.read = s.n_gen
        if opening is not None:
            s.handle.shown = s.n_gen >= opening
        return push(t)
    s.push = pushed
    e.until(lambda: long.nxt is not None)
    kinds = [t[0] for t in e.ticks]
    return e, kinds.index("pass", 1) - 1                                             # rounds between the pass of the first token and the next one


@pytest.mark.parametrize("opening, rounds", [(None, 0), (1, 0), (2, 1), (4, 3)])
def test_the_text_of_a_new_reply_comes_before_the_next_prompt_pass(opening, rounds):
    e, n = first_reply(opening)
    assert n == rounds
    if not rounds:
        assert e.ticks == first_reply(None)[0].ticks                                 # shown with its first token: nothing moves


def test_a_reply_that_shows_nothing_holds_the_prompts_for_a_bounded_time():
    e, n = first_reply(10 ** 9)
    most = S.PASS_GAP_S * (1 - S.PF_SHARE) / S.PF_SHARE
    assert most <= n * ROUND_S <= most + ROUND_S


def test_a_stream_that_is_late_is_waited_for_a_moment_only():
    h = Handle(None)
    assert not h.nothing_shown(1)                                                    # nobody reads along
    h.shown = False
    t0 = time.perf_counter()
    assert h.nothing_shown(1) and time.perf_counter() - t0 >= SHOW_WAIT_S            # its thread did not get to the token
    h.read, h.shown = 1, True
    assert not h.nothing_shown(1)


def test_a_last_prompt_row_waits_for_no_share():
    """one row left is a decode round's work: held, the first token of a new request waited for the share of its own last long pass"""
    row, long = L(1, 100), L(2, 500)
    row.off = 99
    for gate in (S.LongReadGate(), S.PrefillShareGate()):
        gate.pf_debt = 1.0
        if isinstance(gate, S.LongReadGate):
            gate.in_a_row = True
            assert gate.ready([row, long], [object()]) == [row]
            gate.passed([(row.s, 1, 1)], 0.5)
            assert gate.pf_debt == 1.0 and gate.charged_s == 0.0        # a decode round, nothing owed for it
        else:
            assert gate.gate([row, long], [object()]) == [row]
            gate.ran()
            assert not gate.pf_ran                                      # charged as a decode tick
