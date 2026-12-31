"""engine.tick: an adapter whose prompt slices need no split at their marks (_sub_cuts instead of _next_cut: a pool that rewinds anywhere)
gives every lane the same drafter calls and the same marks, in the same order, as the split slices, with fewer forwards: mixed steps and the
lone prefiller (its pool calls on_chunk per internal chunk)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine.tick import Tick  # noqa: E402
from tests.engine.test_tick import L, Row  # noqa: E402


class Dr:
    def __init__(self):
        self.log = []
        self.state = type("St", (), {"n_ctx": 0})()

    def prefill_chunk(self, hn, off):
        self.log.append(("chunk", hn[:, 0].tolist(), off))

    def feed(self, hn):
        self.log.append(("feed", hn[:, 0].tolist(), self.state.n_ctx))

    def push(self, t):
        self.log.append(("push", t))


class F(Tick):
    """lanes prefill alone (budget 0) or in mixed steps; the forward taps of row p are [p]; the pool runs a lone part in `pool_chunk` rows"""

    def __init__(self, lanes, cuts, virtual, rows, budget=0, pool_chunk=None):
        self.act = {ln.sid: ln for ln in lanes}
        self.cuts, self.virtual, self.rows, self.budget, self.pool_chunk = cuts, virtual, rows, budget, pool_chunk or rows
        self.fwd, self.marks, self.taps, self.left = [], [], {}, []

    def _lanes(self):
        return tuple(self.act.values())

    def _leave(self, ln, reason, extra=None):
        self.act.pop(ln.sid)
        self.left.append((ln.sid, reason))

    def _push(self, s, t):
        return s.push(t)

    def _next_cut(self, ln):
        return 0 if self.virtual else min([c for c in self.cuts.get(ln.sid, ()) if c > ln.off], default=0)

    def _sub_cuts(self, ln, a, b):
        return [c for c in self.cuts.get(ln.sid, ()) if a < c < b] if self.virtual else []

    def _feed(self, s):
        return s.ids

    def _mix_budget(self):
        return self.budget

    def _mix_rows(self, dec, budget):
        return self.rows

    def _lone_rows(self, budget):
        return self.rows

    def _rows(self, a, n):
        return torch.arange(a, a + n, dtype=torch.float32)[:, None]

    def _forward_mixed(self, dec, packed):
        self.fwd.append(("mixed", [(ln.sid, ln.off, len(p)) for ln, p, _ in packed]))
        for ln in dec:
            self.taps[ln.sid] = self._rows(0, 1)
        for ln, p, _ in packed:
            self.taps[ln.sid] = self._rows(ln.off, len(p))
        return {ln.sid: Row([0, 1]) for ln, _, _ in packed}, [5 for _ in dec]

    def _forward_prefill(self, ln, part, on_chunk):
        self.fwd.append(("prefill", ln.sid, ln.off, len(part)))
        p0 = ln.off
        for a in range(0, len(part), self.pool_chunk):
            n = min(self.pool_chunk, len(part) - a)
            self.taps[ln.sid] = self._rows(p0 + a, n)
            if on_chunk is not None:
                on_chunk(self.taps[ln.sid], p0 + a, a + n >= len(part))
        return Row([0, 1])

    def _lane_row(self, out, ln):
        return out[ln.sid]

    def _lane_taps(self, ln):
        return self.taps.pop(ln.sid, None)

    def _drafter_lost(self, ln):
        pass

    def _slice_marks(self, ln, hn, last):
        if last or ln.off in self.cuts.get(ln.sid, ()):              # (a slice end that is no mark does nothing in an engine)
            took = sum(len(e[1]) for e in ln.dr.log if e[0] != "push") if ln.dr is not None else None
            self.marks.append((ln.sid, ln.off, last, None if hn is None or ln.dr is None else float(hn[-1, 0]), took))

    def _mixed_end(self, dec, packed):
        pass

    def _spec_round(self, dec, prefilling):
        return None

    def _forward_decode(self, dec):
        for ln in dec:
            self.taps[ln.sid] = self._rows(0, 1)
        return [(ln, [5]) for ln in dec]


def _run(virtual, n, cuts, drafter, rows, budget=0, lanes=1, ticks=12, pool_chunk=None):
    ls = [L(i, n, max_new=2, dr=Dr() if drafter else None) for i in range(lanes)]
    eng = F(ls, {i: cuts for i in range(lanes)}, virtual, rows, budget=budget, pool_chunk=pool_chunk)
    for _ in range(ticks):
        if not eng.act:
            break
        eng._tick()
    return eng, [ln.dr.log if ln.dr else None for ln in ls], [ln.s.out for ln in ls]


def _rows(log):
    return [(r, e[2] + i) for e in log if e[0] != "push" for i, r in enumerate(e[1])]      # (tap row, its position) of every drafter call


@pytest.mark.parametrize("cuts", [(17,), (20,), (8, 16)])
@pytest.mark.parametrize("drafter", [True, False])
def test_lone_prefiller_prompt_end_cut_same_calls(cuts, drafter):
    """a cut past the last chunk start (chat turn cut): the very calls of the split slices, one forward less"""
    sp, dlog_s, out_s = _run(False, 21, cuts, drafter, rows=8)
    vf, dlog_v, out_v = _run(True, 21, cuts, drafter, rows=8)
    assert out_v == out_s and dlog_v == dlog_s                 # same drafter calls (rows, positions, order), same tokens
    assert vf.marks == sp.marks                                # each mark: same place, same last tap row, the drafter at exactly the cut
    assert sum(f[3] for f in vf.fwd if f[0] == "prefill") == 21
    assert len(vf.fwd) == 3 < len(sp.fwd) or set(cuts) <= {8, 16}


@pytest.mark.parametrize("cuts", [(5, 18), (3, 9, 18)])
@pytest.mark.parametrize("drafter", [True, False])
def test_lone_prefiller_inner_cuts_same_rows_and_marks(cuts, drafter):
    """cuts inside the prompt: the split slices restart their chunk grid at every cut, the forward keeps its own (fewer forwards); the drafter
    reads the same rows at the same positions and every mark finds it at exactly its cut with the same tap row"""
    sp, dlog_s, out_s = _run(False, 21, cuts, drafter, rows=8)
    vf, dlog_v, out_v = _run(True, 21, cuts, drafter, rows=8)
    assert out_v == out_s and vf.marks == sp.marks
    if drafter:
        assert _rows(dlog_v[0]) == _rows(dlog_s[0]) and [r for r, p in _rows(dlog_v[0])][:21] == list(range(21))
    assert len(vf.fwd) == 3 < len(sp.fwd)


@pytest.mark.parametrize("cuts", [(17,), (5, 18), (3, 9, 18)])
def test_mixed_steps_follow_the_split_pieces(cuts):
    sp, dlog_s, out_s = _run(False, 21, cuts, True, rows=16, budget=64, lanes=2)
    vf, dlog_v, out_v = _run(True, 21, cuts, True, rows=16, budget=64, lanes=2)
    assert out_v == out_s and [_rows(d) for d in dlog_v] == [_rows(d) for d in dlog_s]
    if cuts == (17,):
        assert dlog_v == dlog_s                                 # a prompt-end cut: the very calls
    key = lambda m: (m[1], m[0])                                # noqa: E731  (per lane, by position: the lanes' marks interleave by step)
    assert sorted(vf.marks, key=key) == sorted(sp.marks, key=key)
    assert len([f for f in vf.fwd if f[0] == "mixed"]) < len([f for f in sp.fwd if f[0] == "mixed"])


def test_no_sub_cuts_is_the_former_tick():
    sp, dlog_s, out_s = _run(False, 21, (), True, rows=8)
    vf, dlog_v, out_v = _run(True, 21, (), True, rows=8)
    assert (vf.fwd, vf.marks, dlog_v, out_v) == (sp.fwd, sp.marks, dlog_s, out_s)


def test_lone_prefiller_pool_chunks_smaller_than_the_part():
    """the pool reads a part in smaller chunks: past a cut the drafter's chunks follow the forward's, the rows and marks stay the split ones"""
    sp, dlog_s, out_s = _run(False, 21, (5, 18), True, rows=8, pool_chunk=4)
    vf, dlog_v, out_v = _run(True, 21, (5, 18), True, rows=8, pool_chunk=4)
    assert out_v == out_s and _rows(dlog_v[0])[:21] == _rows(dlog_s[0])[:21] and [r for r, _ in _rows(dlog_v[0])][:21] == list(range(21))
    assert vf.marks == sp.marks
