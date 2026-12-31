"""A lone MLX prompt stops between two pieces when a request waits: it goes on as batch lane 0, the waiting one reads beside it, and both say what
they say alone. A real (toy, random weights) hybrid pack on CPU, then the fake steppers for drafting and for the points a read must not stop at."""
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

import numpy as np  # noqa: E402

from kyojin_core.engine.stepper_prefix import YIELDED  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from kyojin_core.engine.request import Handle, Session  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.mlx_lone import _Solo  # noqa: E402
from tests.server.schedule_fuzz import drain  # noqa: E402
from tests.server.test_mlx_batch_4u import C, G, Lane, ref  # noqa: E402
from tests.server.test_mlx_batch_4u import drain as fake_drain  # noqa: E402
from tests.server.test_mlx_batch_spec import SpecLane, pick, specs  # noqa: E402,F401
from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _fresh, _stepper  # noqa: E402

LONG, SHORT = [(7 * i + 3) % 96 for i in range(101)], [(11 * i + 5) % 96 for i in range(CHUNK - 2)]     # a chat no longer than one piece
ASKED_AT = 3 * CHUNK                                          # the short request arrives while the long prompt's third piece is read


def _make():
    st = _stepper()
    st.rebuild = _make
    return st


def _leaves(x, at="") -> dict:
    """the arrays of a stepper snapshot, by path"""
    if isinstance(x, mx.array):
        return {at: np.array(x.astype(mx.float32))}
    items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, (list, tuple)) else ()
    return {k: v for name, sub in items for k, v in _leaves(sub, f"{at}/{name}").items()}


def _serve(monkeypatch, slots: int, company: bool):
    """LONG served on an engine of `slots`; with `company`, SHORT is submitted during LONG's third piece -> what both said, the states LONG and its
    lane held at the prompt's end, and LONG's rows read when SHORT got its first token"""
    eng = ME.MlxEngine(_make, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK, slots=slots)
    eng._load()
    eng._warm_up()
    held, seen = [], {}
    slice_marks = MB.Wave._slice_marks

    def marks(wave, ln, hn, last):
        if last and list(ln.s.ids) == LONG:
            held.append((ln.st.n, _leaves(ln.st.snapshot()[0])))       # [0]: the states (the rest: kept rewind points)
        return slice_marks(wave, ln, hn, last)
    monkeypatch.setattr(MB.Wave, "_slice_marks", marks)
    asked = []
    a = eng.submit(LONG, max_new=12)
    prefill = eng.st.prefill

    def reading(ids, **kw):
        if company and not asked and eng.st.n + len(ids) >= ASKED_AT:
            b = eng.submit(SHORT, max_new=6)
            asked.append(b)
            push = b.session.push

            def pushed(tok):
                if "rows" not in seen:
                    seen["rows"] = next((ln.off for ln in eng._live_lanes() if ln.s is a.session), None)
                return push(tok)
            b.session.push = pushed
        return prefill(ids, **kw)
    eng.st.prefill = reading
    while eng.q or eng._busy():
        eng._guarded_step()
    r = drain(asked[0]) if asked else None
    return eng, drain(a)[0], r and r[0], held, seen.get("rows")


@pytest.mark.parametrize("shared", [False, True], ids=["a prompt per pass", "shared passes"])
def test_a_long_read_makes_way_and_says_what_it_says_alone(monkeypatch, shared):
    if not shared:
        monkeypatch.setattr(MB.Wave, "_batch_prefill", lambda wave, pres, dec: False)
        monkeypatch.setattr(MB.Wave, "_mix_budget", lambda wave: 0)
    want_long, want_short = _fresh(LONG, 12)[0], _fresh(SHORT, 6)[0]
    alone, out, _, state, _ = _serve(monkeypatch, 2, company=False)
    assert out == want_long and alone.stats["batch_promoted"] == 0 and len(state) == 1
    eng, out, short, held, rows = _serve(monkeypatch, 2, company=True)
    assert (out, short) == (want_long, want_short)
    assert eng.stats["batch_promoted"] == 1 and len(held) == 1          # the prompt ended once, in the wave
    assert ASKED_AT <= rows <= ASKED_AT + CHUNK, rows                   # the piece in flight and at most one more before the short chat's first token
    (n, got), (want_n, want) = held[0], state[0]
    assert n == want_n == len(LONG) and set(got) == set(want) and len(want) >= 4
    for k, v in want.items():
        if shared:                                            # a pass of two prompts sums its float32 rows in another order: the last bit
            np.testing.assert_allclose(got[k], v, rtol=0, atol=1e-6, err_msg=k)
        else:
            np.testing.assert_array_equal(got[k], v, err_msg=k)


def test_one_slot_never_yields(monkeypatch):
    eng, out, short, _, rows = _serve(monkeypatch, 1, company=True)
    assert (out, short) == (_fresh(LONG, 12)[0], _fresh(SHORT, 6)[0])
    assert eng.stats["batch_promoted"] == 0 and rows is None            # SHORT's first token: LONG had left


def test_a_prompt_that_yielded_still_drafts(specs):  # noqa: F811
    eng, st = specs()
    long, short = [5 + (i * 41 + i // 80) % 80 for i in range(9 * C + 5)], [5 + (i * 43) % 80 for i in range(20)]
    eng.batch_slots, eng._snap_budget_bytes = 2, None
    asked, prefill = [], st.prefill

    def reading(ids):
        if not asked and st.n >= C:
            asked.append(eng.submit(short, max_new=12))
        return prefill(ids)
    st.prefill = reading
    a = eng.submit(long, max_new=12)
    for h, ids in ((a, long), (None, short)):
        toks, reason, stats = fake_drain(h or asked[0])
        assert reason == "length" and toks == ref(ids, 12)
        assert stats.get("spec") == "batch" and stats["spec_accepted"] > 0, stats
    assert eng.stats["batch_promoted"] == 1 and eng.stats["batch_spec_no_taps"] == 0


class Halves(Lane):
    """a stepper that may leave the last rows of a piece half read (Stepper.half_ok): the next piece completes them"""
    half_ok, half_read = True, 0

    def __init__(self):
        super().__init__()
        self.follows, self.heard = [], None

    def prefill(self, ids, follow=0):
        self.follows.append(follow)
        self.half_read = 4 if follow else 0
        if self.heard is not None:
            self.heard()
        return super().prefill(ids)


def _read(st, ids, **facts):
    """one lone read of `ids` over `st` -> (what _feed_prompt returned, the lane)"""
    eng = ME.MlxEngine(lambda: st, ctx=4096, log=lambda *a: None, pick=pick, chunk=C, slots=2)
    eng.st, eng.empty = st, st.snapshot()
    eng.pc_on = False
    s = Session(0, list(ids), 4, Sampling(), frozenset(), Handle(eng))
    for k, v in facts.items():
        setattr(s, k, v)
    st.waiting = False
    eng._promote_now = lambda s: st.waiting
    ln = _Solo(eng, s)
    return eng, ln, lambda: eng._feed_prompt(ln, lambda: None)


def test_the_read_stops_on_a_whole_state():
    st = Halves()
    _, ln, read = _read(st, range(5 * C))
    st.heard = lambda: setattr(st, "waiting", True)           # a request arrives during the first piece, planned to leave rows half read
    assert read() == YIELDED
    assert len(st.follows) == 2 and st.follows[0] > 0 and st.follows[1] == 0 and st.half_read == 0
    assert ln.off == st.n == 2 * C


def test_the_read_never_stops_inside_an_image():
    st = Lane()
    end = 2 * C + 3                                            # the image's rows end inside the third piece
    ids = list(range(5 * C))
    _, ln, read = _read(st, ids, vl=[SimpleNamespace(end=end)], rids=ids)
    st.waiting = True
    assert read() == YIELDED and ln.off == 3 * C


def test_a_cancelled_read_is_not_a_yield():
    st = Halves()
    eng, ln, read = _read(st, range(5 * C))
    st.heard = lambda: (setattr(st, "waiting", True), ln.s.handle.cancelled.set())
    assert read() is None
