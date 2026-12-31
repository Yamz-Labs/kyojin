# SPDX-License-Identifier: MIT
"""Copy-only + pipelined plain decode on a K>=2 Wave == the lone lane (Wave lone lane), on the five boundary cases of the unification:
EOS (stop id) mid-pipeline, max_new=1, max_new=2, a stop string mid-pipeline (the server cancels the handle), a copy hit right after the prefill.
ONE model: the toy graph's greedy next token (tests/mlx/test_mlx_spec_rewind), run by the real compiled Stepper for the lone lane and as the
fake lanes' model for the Wave (batch_step / batch_verify fakes, tests/server). Every case: lone == wave == plain greedy, token for token."""
import threading
from functools import lru_cache

import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from kyojin_core.backends import mlx_memory
from kyojin_core.spec import state_iface as SI  # noqa: E402
from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402
from tests.mlx import test_mlx_be_pipelined as BP  # noqa: E402
from tests.mlx import test_mlx_spec_rewind as TR  # noqa: E402
from tests.mlx.test_mlx_copy_only import copy_stepper  # noqa: E402,F401  (fixture: the lone engine's copy-only drafter)
from tests.server import test_mlx_batch_4u as T4  # noqa: E402
from tests.server import test_mlx_batch_spec as TS  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402


@lru_cache(maxsize=None)
def _next(hist):
    return TR.plain(True, list(hist), 1)[0]


def toy_model(hist):
    return _next(tuple(int(t) % TR.V for t in hist))                # the engine's warm-up probes feed ids past the toy vocabulary


def greedy(ids, n):
    h, out = list(ids), []
    for _ in range(n):
        out.append(toy_model(h))
        h.append(out[-1])
    return out


LOGS = []
P_PLAIN = list(BP.IDS)                                              # no repeat: plain pipelined decode
P_COPY = BP.IDS + TR.plain(True, BP.IDS, 40)                         # the toy's own continuation fed back: a copy right after the prefill


def _cases():
    """(name, ids, kwargs, cancel_after) -> expected (tokens, reason) from plain greedy"""
    out = []
    for tag, ids in (("copy", P_COPY), ("plain", P_PLAIN)):
        ref = greedy(ids, 30)
        stop = ref[9]
        k = ref.index(stop)
        out += [(f"eos-{tag}", ids, dict(max_new=30, stop_ids=[stop]), None, (ref[:k], "stop")),
                (f"max1-{tag}", ids, dict(max_new=1), None, (ref[:1], "length")),
                (f"max2-{tag}", ids, dict(max_new=2), None, (ref[:2], "length")),
                (f"stopstr-{tag}", ids, dict(max_new=30), 7, (None, "cancelled")),
                (f"full-{tag}", ids, dict(max_new=24), None, (ref[:24], "length"))]
    return out


def _drain(h, cancel_after):
    toks = []
    while True:
        ev = h.events.get(timeout=60)
        if ev[0] != "tok":
            return toks, ev[1]
        toks.append(ev[1])
        if cancel_after is not None and len(toks) == cancel_after:
            h.cancelled.set()                                       # what the server's stop-string matcher does mid-stream


def _lone(monkeypatch, copy_only_case):
    ids, kw, cancel = copy_only_case
    st = BP._stepper()
    eng = ME.MlxEngine(lambda: st, ctx=300, log=lambda *a: None)
    eng.start()
    try:
        assert eng.ready.wait(60) and eng.load_error is None
        res = _drain(eng.submit(list(ids), **kw), cancel)
        h2 = eng.submit(list(P_PLAIN), max_new=6)                   # the engine goes on, its state exact
        assert _drain(h2, None)[0] == greedy(P_PLAIN, 6)
        return res, dict(eng.stats)
    finally:
        eng.stop()


class CopyLane(TS.SpecLane):
    """fake lane with the copy-only drafter of the headless MLX engine (no taps)"""

    def __init__(self, gate=None):
        T4.Lane.__init__(self, gate)
        self.aux, self.aux_rows, self.tap_window = (), [], 1 << 20
        self.drafter, self.spec_depth = CopyDrafter(copy_only=True), 3

    def rebuild(self):
        return CopyLane()

    def step(self, ids, rows=None, return_argmax=False, **kw):
        """Stepper.step surface the engine's solo paths call (rows=\"all\", return_argmax): the argmax of each fed row"""
        out = []
        for t in ids:
            out.append(T4.Lane.step(self, [t]))
        return out if (return_argmax or rows == "all") else out[-1]


@pytest.fixture
def wave_eng(monkeypatch):
    made = []

    def patch():                                                    # applied when the wave starts: the lone engine above runs on the real pick
        for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
            monkeypatch.delenv(k, raising=False)
        for mod in (T4, TS):
            monkeypatch.setattr(mod, "model", toy_model)
        TS.VERIFY_CALLS.clear()
        monkeypatch.setattr(BD, "batch_step", T4.fake_batch_step)
        monkeypatch.setattr(BD, "batch_prefill", T4.fake_batch_prefill, raising=False)
        monkeypatch.setattr(BD, "batch_verify", TS.fake_batch_verify)
        monkeypatch.setattr(MB, "BATCH_PREFILL", "1")
        monkeypatch.setattr(MB, "PF_CHUNK", T4.G)
        monkeypatch.setattr(ME, "mx_argmax", TS.pick)
        monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
        monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", None)
        monkeypatch.setattr(SI, "snapshot_states", lambda st, light=False: len(st["h"]))
        monkeypatch.setattr(SI, "restore_states", lambda st, snap: st.__setitem__("h", st["h"][:snap]))
        monkeypatch.setattr(SI, "rewind_states", lambda st, snap, keep, rows=None: (st.__setitem__("h", st["h"][:snap + keep]), True)[1])

    def build():
        patch()
        st = CopyLane()
        eng = ME.MlxEngine(lambda: st, ctx=4096, log=LOGS.append, pick=TS.pick, chunk=T4.C, slots=4)
        eng.start()
        assert eng.ready.wait(5) and eng.load_error is None
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes, eng.batch_pf_full = 4, 8, None, True
        assert MB.batch_spec_on(eng) and eng.spec_depth == 3
        made.append(eng)
        return eng, st
    yield build
    for e in made:
        e.stop()


def _wave(build, cases):
    """cases[0] is served solo then promoted; the others arrive while it reads its prompt: ONE wave of len(cases) lanes"""
    eng, st = build()
    gate = Gate()
    st.gate = gate
    hs = [eng.submit(list(cases[0][0]), **cases[0][1])]
    gate.reached()
    hs += [eng.submit(list(c[0]), **c[1]) for c in cases[1:]]
    gate.set()
    res = [None] * len(hs)
    th = [threading.Thread(target=lambda i=i, h=h: res.__setitem__(i, _drain(h, cases[i][2]))) for i, h in enumerate(hs)]
    [t.start() for t in th]
    [t.join(60) for t in th]
    return res, eng


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_lone_and_wave_equal_plain_greedy(monkeypatch, copy_stepper, wave_eng, case):
    name, ids, kw, cancel, (want, why) = case
    lone, _ = _lone(monkeypatch, (ids, kw, cancel))
    other = (P_PLAIN if ids is P_COPY else P_COPY, dict(max_new=20), None)
    (wv, ov), eng = _wave(wave_eng, [(ids, kw, cancel), other])
    ref = greedy(ids, 30)
    for toks, reason in (lone, wv):
        assert reason == why, (name, reason)
        if want is None:                                            # cancelled mid-stream: a greedy prefix, at least what was read
            assert cancel <= len(toks) <= 30 and toks == ref[:len(toks)]
        else:
            assert toks == want
    if want is not None:
        assert lone[0] == wv[0]                                     # lone lane == wave lane, token for token
    assert ov == (greedy(other[0], 20), "length"), LOGS[-3:]                  # the neighbour lane is untouched
    assert eng.stats["batch_spec_dropped"] == 0                     # copy lanes keep their controller across plain rounds


def test_wave_copies_after_prefill_and_stays_pipelined(wave_eng):
    """the copy-rich lane verifies copies as multi-row rounds, the copy-less lane's plain rounds run pipelined"""
    (a, b), eng = _wave(wave_eng, [(P_COPY, dict(max_new=24), None), (P_PLAIN, dict(max_new=24), None)])
    assert a == (greedy(P_COPY, 24), "length") and b == (greedy(P_PLAIN, 24), "length")
    S = eng.stats
    assert S["batch_spec_drafted"] > 0 and S["batch_spec_accepted"] > 0, dict(S)       # copies were drafted and accepted
    assert S["batch_pipe_ahead"] > 0 or S["batch_step_rounds"] > 0


def test_wave_copies_of_unseeded_sampled_lanes(wave_eng, monkeypatch):
    """three lanes of one wave, logits so peaked that a draw is the best token: both sampled lanes (with and without a seed) copy like the greedy one, and every text is the plain one"""
    import numpy as np
    from kyojin_core.server.app import Sampling
    from kyojin_core.spec import arm

    def row(tok):
        lg = np.full(TR.V, -40.0, dtype=np.float32)
        lg[tok] = 40.0
        return lg

    def verify(lanes, rows, prof=None, greedy=True):
        ams, taps = TS.fake_batch_verify(lanes, rows)
        return (ams if greedy else [np.stack([row(t) for t in am]) for am in ams]), taps

    def prefill(lanes, parts, head="none", return_logits=False):
        am, taps = T4.fake_batch_prefill(lanes, parts, head)
        am = am if am is None else [int(np.argmax(a)) if np.ndim(a) else int(a) for a in am]
        return (np.stack([row(t) for t in am]) if return_logits and am else am), taps

    def step(lanes, toks, prof=None, sample=None):                    # the device sampler of so peaked a row is its argmax
        am, out = T4.fake_batch_step(lanes, toks)
        return am, [row(t) for t in out]
    made = []
    real = arm.spec_controller

    def controller(dr, cap, cost, key, pick=None, **kw):
        c = real(dr, cap, cost, key, pick, **kw)
        made.append((getattr(getattr(pick, "sp", None), "seed", None), pick is None, c))
        return c
    monkeypatch.setattr("kyojin_core.spec.stepper_spec.spec_controller", controller)
    build, best = wave_eng, lambda lg: int(np.argmax(lg)) if np.ndim(lg) else int(lg)

    def built():
        eng, st = build()
        monkeypatch.setattr(BD, "batch_verify", verify)
        monkeypatch.setattr(BD, "batch_prefill", prefill)
        monkeypatch.setattr(BD, "batch_step", step)
        monkeypatch.setattr(T4.Lane, "prefill", lambda self, ids, f=T4.Lane.prefill: row(int(f(self, ids)))[None])
        monkeypatch.setattr(ME, "mx_argmax", best)
        eng.pick = best
        return eng, st
    laws = dict(sampling=Sampling(temperature=1.0)), dict(sampling=Sampling(temperature=1.0, seed=4)), {}
    res, eng = _wave(built, [(P_COPY, dict(max_new=24, **kw), None) for kw in laws])
    assert res == [(greedy(P_COPY, 24), "length")] * 3
    of = {("greedy" if g else "seeded" if s is not None else "sampled"): c for s, g, c in made}
    assert all(of[k].n["ng_acc"] > 0 for k in ("sampled", "seeded", "greedy")), {k: c.n for k, c in of.items()}
