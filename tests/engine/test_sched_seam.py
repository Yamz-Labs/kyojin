"""Tests for Tick._batch_prefill hook dispatch & fallback, and fail_lanes."""
import threading

from kyojin_core.engine.lanes import fail_lanes
from kyojin_core.engine.scheduler import UnifiedRoundMixin


class _Row(list):
    def argmax(self):
        return max(range(len(self)), key=self.__getitem__)


class _Sess:
    def __init__(self, n, max_new=3):
        self.ids, self.max_new, self.out = list(range(1, n + 1)), max_new, []
        self.handle = type("H", (), {"cancelled": threading.Event()})()

    def push(self, t):
        self.out.append(t)
        return "length" if len(self.out) >= self.max_new else None


class _Lane:
    def __init__(self, sid, n, nxt=None):
        self.sid, self.s, self.off, self.nxt, self.dr, self.pick = sid, _Sess(n), 0, nxt, None, None


class _BaseEngine(UnifiedRoundMixin):
    def __init__(self, lanes):
        self.act = {ln.sid: ln for ln in lanes}
        self.calls, self.left = [], []

    def _lanes(self):
        return tuple(self.act.values())

    def _leave(self, ln, reason, extra=None):
        self.act.pop(ln.sid)
        self.left.append((ln.sid, reason))

    def _push(self, s, t):
        return s.push(t)

    def _feed(self, s):
        return s.ids

    def _next_cut(self, ln):
        return 0

    def _mix_budget(self):
        return 0

    def _mix_rows(self, dec, budget):
        return 0

    def _lone_rows(self, budget):
        return 16

    def _slice_marks(self, ln, hn, last):
        pass

    def _spec_round(self, dec, prefilling=False):
        return None

    def _forward_prefill(self, ln, part, on_chunk):
        self.calls.append(("prefill", ln.sid, len(part)))
        return _Row([0, 1])

    def _forward_decode(self, dec):
        self.calls.append(("decode", [ln.sid for ln in dec]))
        return [(ln, [1]) for ln in dec]


def test_batch_prefill_hook_short_circuits_and_respects_cancel():
    cancelled = _Lane(0, 4)
    cancelled.s.handle.cancelled.set()
    pre = _Lane(1, 5)
    dec = _Lane(2, 3, nxt=9)
    seen = []

    class HookEngine(_BaseEngine):
        def _batch_prefill(self, pres, dec_lanes):
            seen.append(([ln.sid for ln in pres], [ln.sid for ln in dec_lanes]))
            return True

    eng = HookEngine([cancelled, pre, dec])
    eng._tick()

    assert eng.left == [(0, "cancelled")]
    assert seen == [([1], [2])]
    assert eng.calls == []


def test_batch_prefill_hook_false_and_default_fall_through():
    class FalseHookEngine(_BaseEngine):
        def _batch_prefill(self, pres, dec_lanes):
            self.calls.append(("hook_false", [ln.sid for ln in pres], [ln.sid for ln in dec_lanes]))
            return False

    eng_false = FalseHookEngine([_Lane(1, 4)])
    eng_false._tick()
    assert eng_false.calls == [("hook_false", [1], []), ("prefill", 1, 4), ("decode", [1])]

    eng_default = _BaseEngine([_Lane(1, 4)])
    eng_default._tick()
    assert eng_default.calls == [("prefill", 1, 4), ("decode", [1])]


def test_batch_prefill_hook_skipped_on_decode_only_tick():
    seen = []

    class HookEngine(_BaseEngine):
        def _batch_prefill(self, pres, dec_lanes):
            seen.append((pres, dec_lanes))
            return True

    eng = HookEngine([_Lane(2, 3, nxt=9)])
    eng._tick()
    assert seen == []
    assert eng.calls == [("decode", [2])]


def test_fail_lanes_isolates_cleanup_errors_and_preserves_updated_reason():
    lanes = [_Lane(1, 3), _Lane(2, 3), _Lane(3, 3)]
    errs, finished = [], []

    def on_lane(ln, reason):
        lanes.remove(ln)
        if ln.sid == 1:
            return "memory"
        if ln.sid == 2:
            raise RuntimeError("close boom")
        return None

    done = fail_lanes(
        lanes,
        "error",
        on_lane=on_lane,
        on_error=lambda ln, exc: errs.append((ln.sid, str(exc))),
        finish=lambda ln, r: finished.append((ln.sid, r)),
    )

    assert lanes == []
    assert errs == [(2, "close boom")]
    assert finished == [(1, "memory"), (2, "error"), (3, "error")]
    assert [(ln.sid, r) for ln, r in done] == finished


def test_waiting_heads_reads_a_lane_that_counts_its_rows_as_off():
    """a lone MLX lane has .off, no .pos: the memory-pressure pass asked for it while its prompt was read and failed every request in flight"""
    from types import SimpleNamespace
    from kyojin_core.engine.scheduler import waiting_heads, wanted_prefix_key
    lone = SimpleNamespace(s=SimpleNamespace(ids=list(range(10))), nxt=None, off=4)
    wave = SimpleNamespace(s=SimpleNamespace(ids=list(range(8))), nxt=None, pos=3)
    assert waiting_heads([lone, wave], [[1, 2]]) == [(lone.s.ids, 4), (wave.s.ids, 3), ([1, 2], 0)]
    assert wanted_prefix_key((6, "d"), [lone], [], digest_fn=lambda ids, at: [(at[0], "d")])
