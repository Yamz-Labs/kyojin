"""engine.tick: the one tick over a fake adapter (no backend): cancel -> leave, mixed packing (first come first served, MIN_SLICE, split points),
lone prefill chunk, drafter follow / drop, spec round first, plain decode, advance -> leave on a finish reason."""
from types import SimpleNamespace
import threading

from kyojin_core.engine.tick import MIN_SLICE, Tick, pack_slices, peak_line, row_cap, step_peak


class Row(list):
    def reshape(self, *_):
        return self

    def argmax(self):
        return max(range(len(self)), key=self.__getitem__)


class Taps:
    def __init__(self, n):
        self.shape = (n,)


class S:
    def __init__(self, n, max_new):
        self.ids, self.max_new, self.out = list(range(1, n + 1)), max_new, []
        self.handle = type("H", (), {"cancelled": threading.Event()})()

    def push(self, t):
        self.out.append(t)
        return "length" if len(self.out) >= self.max_new else None


class Dr:
    def __init__(self):
        self.log = []
        self.state = type("St", (), {"n_ctx": 0})()

    def prefill_chunk(self, hn, off):
        self.log.append(("chunk", hn.shape[0], off))

    def feed(self, hn):
        self.log.append(("feed", hn.shape[0], self.state.n_ctx))

    def push(self, t):
        self.log.append(("push", t))


class L:
    def __init__(self, sid, n, max_new=3, dr=None):
        self.sid, self.s, self.off, self.nxt, self.dr, self.pick = sid, S(n, max_new), 0, None, dr, None


class Fake(Tick):
    def __init__(self, lanes, budget=64, rows=32, spec=False, short_taps=()):
        self.act = {ln.sid: ln for ln in lanes}
        self.budget, self.rows, self.spec, self.short = budget, rows, spec, set(short_taps)
        self.calls, self.left, self.taps = [], [], {}

    def _lanes(self):
        return tuple(self.act.values())

    def _leave(self, ln, reason, extra=None):
        self.act.pop(ln.sid)
        self.left.append((ln.sid, reason))

    def _push(self, s, t):
        return s.push(t)

    def _next_cut(self, ln):
        return 0

    def _feed(self, s):
        return s.ids

    def _mix_budget(self):
        return self.budget

    def _mix_rows(self, dec, budget):
        return self.rows

    def _lone_rows(self, budget):
        return self.rows

    def _tok_of(self, ln):
        return 100 + ln.sid

    def _forward_mixed(self, dec, packed):
        self.calls.append(("mixed", [ln.sid for ln in dec], [(ln.sid, len(p), last) for ln, p, last in packed]))
        for ln in dec:
            self.taps[ln.sid] = Taps(1)
        for ln, p, _ in packed:
            self.taps[ln.sid] = Taps(len(p) - (ln.sid in self.short))
        out = {ln.sid: Row([0] * 200 + [1] if ln.sid else [1]) for ln, _, _ in packed}
        return out, [self._tok_of(ln) for ln in dec]

    def _lane_row(self, out, ln):
        return out[ln.sid]

    def _lane_taps(self, ln):
        return self.taps.pop(ln.sid, None)

    def _drafter_lost(self, ln):
        self.calls.append(("lost", ln.sid))

    def _slice_marks(self, ln, hn, last):
        self.calls.append(("mark", ln.sid, ln.off, last))

    def _mixed_end(self, dec, packed):
        self.calls.append(("end",))

    def _forward_prefill(self, ln, part, on_chunk):
        self.calls.append(("prefill", ln.sid, len(part)))
        self.taps[ln.sid] = Taps(len(part))
        return Row([0, 0, 1])

    def _spec_round(self, dec, prefilling):
        self.calls.append(("spec", [ln.sid for ln in dec], prefilling))
        return [(ln, [7, 8, 9, 10]) for ln in dec] if self.spec and not prefilling else None

    def _wait_prompts(self):
        self.calls.append(("settle",))

    def _spec_drop(self):
        self.calls.append(("drop",))

    def _forward_decode(self, dec):
        self.calls.append(("decode", [ln.sid for ln in dec]))
        for ln in dec:
            self.taps[ln.sid] = Taps(1)
        return [(ln, [self._tok_of(ln)]) for ln in dec]


def test_pack_slices_fcfs_min_slice_and_cuts():
    lanes = [L(i, 100) for i in range(4)]
    view = lambda packed: [(ln.sid, len(p), last) for ln, p, last in packed]
    assert view(pack_slices(lanes, 2 * MIN_SLICE, lambda ln: 0, lambda s: s.ids)) == [(0, 32, False)]   # the oldest lane takes it all
    lanes[0].off = 90                                                  # 10 rows left: it ends, the rest goes to the next lane
    assert view(pack_slices(lanes, 2 * MIN_SLICE, lambda ln: 0, lambda s: s.ids)) == [(0, 10, True), (1, 22, False)]
    lanes[3].off = 95                                                  # a leftover under MIN_SLICE: skipped unless it ends a prompt
    assert view(pack_slices(lanes, 20, lambda ln: 0, lambda s: s.ids)) == [(0, 10, True), (3, 5, True)]
    lanes[0].off = 0                                                   # cut at the lane's split point, the rest to the next lane
    assert view(pack_slices(lanes, 64, lambda ln: 5 if ln.sid == 0 else 0, lambda s: s.ids)) == [(0, 5, False), (1, 59, False)]
    assert view(pack_slices(lanes, 3, lambda ln: 0, lambda s: s.ids)) == [(0, 3, False)]                 # the first slice always moves
    lanes[1].st = SimpleNamespace(half_read=16)                        # half read state: its next forward has to read more rows than that
    assert view(pack_slices(lanes[1:], 3, lambda ln: 0, lambda s: s.ids)) == [(1, 17, False)]
    assert pack_slices([], 64, None, None) == [] and pack_slices(lanes, 0, None, None) == []


def test_pack_slices_short_slice_to_a_cut_does_not_serialize_the_lanes():
    lanes = [SimpleNamespace(off=0, s=SimpleNamespace(ids=list(range(60)))) for _ in range(8)]
    packed = pack_slices(lanes, 1024, lambda ln: 7, lambda s: s.ids)          # every lane's split is 7 rows ahead, the budget is free
    assert [(len(part), last) for _, part, last in packed] == [(7, False)] * 8
    assert len(pack_slices(lanes, 10, lambda ln: 7, lambda s: s.ids)) == 1    # 3 rows left of the budget: still no crumb


def test_mixed_tick_feeds_drafters_marks_and_advances():
    a, b, c = L(0, 4, dr=Dr()), L(1, 20, dr=Dr()), L(2, 40, dr=Dr())
    a.nxt, a.off = 5, 4
    eng = Fake([a, b, c], rows=40, short_taps={2})
    eng.stats = {}
    eng._tick()
    assert eng.stats == {"drafter_dropped_taps": 1}                  # a tap shortage is counted, never silent
    assert eng.calls == [("mixed", [0], [(1, 20, True), (2, 20, False)]), ("mark", 1, 20, True), ("lost", 2), ("mark", 2, 20, False), ("end",)]
    assert a.s.out == [100] and a.nxt == 100 and a.dr.log == [("feed", 1, 0), ("push", [100])]
    assert b.dr.log == [("feed", 20, 0), ("push", [200])] and b.nxt == 200 and b.s.out == [200]
    assert c.dr is None and c.nxt is None and c.off == 20


def test_lone_prefill_then_plain_decode_and_spec_first():
    a = L(0, 10)
    eng = Fake([a], budget=0, rows=6)
    eng._tick()
    assert eng.calls == [("prefill", 0, 6), ("mark", 0, 6, False)] and a.nxt is None
    eng._tick()
    assert eng.calls[2:] == [("prefill", 0, 4), ("mark", 0, 10, True), ("spec", [0], True), ("drop",), ("decode", [0])] and a.s.out == [2, 100]
    eng.calls.clear()
    eng._tick()
    assert eng.calls == [("spec", [0], False), ("drop",), ("decode", [0])] and eng.left == [(0, "length")]
    d = L(1, 3)
    d.nxt, d.off = 9, 3
    eng = Fake([d], spec=True)
    eng._tick()
    assert eng.calls == [("spec", [1], False)] and d.s.out == [7, 8, 9] and eng.left == [(1, "length")]   # tokens accepted up to the finish reason


def test_cancelled_lane_leaves_before_the_forward():
    a, b = L(0, 3), L(1, 3)
    a.nxt = b.nxt = 1
    a.s.handle.cancelled.set()
    eng = Fake([a, b])
    eng._tick()
    assert eng.left == [(0, "cancelled")] and eng.calls == [("spec", [1], False), ("drop",), ("decode", [1])]


def test_drafting_decoders_keep_their_round_while_prompts_are_read():
    a, b, c = L(0, 4, max_new=9, dr=Dr()), L(1, 20), L(2, 40)
    a.nxt, a.off = 5, 4
    eng = Fake([a, b, c], rows=40, spec=True)
    eng._drafting = lambda dec: True
    eng._tick()
    assert eng.calls == [("mixed", [], [(1, 20, True), (2, 20, False)]), ("mark", 1, 20, True), ("mark", 2, 20, False), ("end",),
                         ("settle",), ("spec", [0], False)]            # the prompts alone, then the decoder's drafted round; the joiner decodes next tick
    assert a.s.out == [7, 8, 9, 10] and b.nxt == 200 and b.s.out == [200] and c.off == 20


def test_two_prefillers_without_decoders_share_one_forward():
    a, b = L(0, 20), L(1, 30)                                          # first come first served: a ends, the rest moves b
    eng = Fake([a, b], rows=40)
    eng._tick()
    assert eng.calls[0] == ("mixed", [], [(0, 20, True), (1, 20, False)]) and (a.off, b.off) == (20, 20)


def test_step_peak_line_separates_the_fixed_part_from_the_rows():
    """a step costs a base (a dequantized weight tile) + bytes per row: a 64-row tail slice must not price a full step at base / 64 per row"""
    MIB = 1 << 20
    peaks = {}
    assert peak_line(peaks, 64, 264 * MIB) == (264 * MIB / 64, 0)                    # one row class: all of it per row
    per, base = peak_line(peaks, 512, 712 * MIB)
    assert per == MIB and base == 200 * MIB
    assert peak_line(peaks, 520, 300 * MIB) == (per, base)                           # a smaller peak of a known class changes nothing
    per, base = peak_line(peaks, 200, 500 * MIB)                                     # a sample above the line lifts it: never under a measured peak
    assert all(per * r + base >= p for r, p in ((64, 264 * MIB), (200, 500 * MIB), (512, 712 * MIB)))
    assert row_cap(512, 64, MIB, 1800 * MIB, 768 * MIB, base=200 * MIB) == (512, False)
    assert row_cap(512, 64, 264 * MIB / 64, 1800 * MIB, 768 * MIB)[0] < 256       # the same memory with the base read as a row cost
    assert row_cap(512, 0, 0.0, 900 * MIB, 768 * MIB, base=200 * MIB) == (MIN_SLICE, True)
    assert step_peak(0, 100 * MIB, 0, lambda: 500 * MIB) is None and step_peak(0, 8 * MIB, 0, lambda: 500 * MIB) == 492 * MIB


def test_a_full_card_still_reads_more_than_the_smallest_slice_while_room_is_left():
    from kyojin_core.engine.tick import CRAWL_ROWS, MIN_SLICE, row_cap
    MIB = 1 << 20
    row = 400 * 1024                                                    # 475 MiB free: under the 768 MiB margin, still room beside CRAWL_SPARE
    assert row_cap(2048, 0, row, 475 * MIB, 768 * MIB, base=13 * MIB) == (CRAWL_ROWS, True)
    assert row_cap(2048, 0, row, 100 * MIB, 768 * MIB) == (MIN_SLICE, True)       # nothing left beside them: the smallest
    assert row_cap(64, 0, row, 900 * MIB, 768 * MIB) == (64, False)                          # it fits under the margin: not capped
