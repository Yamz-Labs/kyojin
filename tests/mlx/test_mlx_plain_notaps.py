# SPDX-License-Identifier: MIT
"""Plain decode on a drafter-bound MLX engine costs what plain costs (KRN-MLX gate a85d3756: the speculative path with the gate off, drafted 0,
ran 3-14 % under the plain server: taps + drafter feed + pushes per token).
- Stepper.launch_plain: the one-row program WITHOUT the aux taps, pipelined; same tokens and state as synced plain steps.
- a BreakEven plain run that is the rest of the request is bare: launch_plain, no taps / drafter pushes; the text stays exact.
- a request the engine's BreakEven prior keeps plain whole skips the speculative path (stats spec_prior_plain), its tokens run the prior's
  cooldown down (spend), and the next request probes again when it ran out."""
import pytest

mx = pytest.importorskip("mlx.core")

from tests.mlx import test_mlx_be_pipelined as BP  # noqa: E402
from tests.mlx import test_mlx_spec_rewind as TR  # noqa: E402

IDS = BP.IDS


def test_launch_plain_chain_equals_synced_plain_steps():
    a, b = BP._stepper(taps=True), BP._stepper(taps=True)
    a.prefill(IDS)
    b.prefill(IDS)
    t, ref = 4, []
    for _ in range(12):
        t = a.step_argmax([t])
        ref.append(t)
    got, cur = [], b.launch_plain(4)
    for k in range(12):
        nxt = b.launch_plain(cur) if k < 11 else None
        got.append(int(cur.item()))
        cur = nxt
    assert got == ref and a.n == b.n == len(IDS) + 12
    keys = [k for k in b.progs if k[-1] == "plain"]
    assert keys and b.stats["traced"] >= 1                           # its own program (one per live bucket), traced once


def test_launch_plain_captures_no_taps():
    st = BP._stepper(taps=True)
    st.prefill(IDS)
    seen = []
    run0 = st.ex.run

    def run(*a, **k):
        seen.append(set(st.ex.capture))
        return run0(*a, **k)
    st.ex.run = run
    st.launch_plain(4)
    assert seen and all(not c for c in seen)                          # traced with an empty capture set: no aux rows computed


def _bare_runs(monkeypatch):
    from kyojin_core.backends.mlx_stepper import Stepper
    n = []
    orig = Stepper.launch_plain
    monkeypatch.setattr(Stepper, "launch_plain", lambda self, tok: (n.append(1), orig(self, tok))[1])
    keep = []
    got, stats, _ = BP._serve(monkeypatch, [(IDS, dict(max_new=70)), (IDS[:-1] + [9, 4], dict(max_new=20))], taps=True, keep=keep)
    return got, stats, n, keep[0].drafter.pushed


def test_bare_tail_is_exact_and_skips_the_drafter(monkeypatch):
    got, stats, n, pushed = _bare_runs(monkeypatch)
    assert got[0][0] == TR.plain(True, IDS, 70)
    assert got[1][0] == TR.plain(True, IDS[:-1] + [9, 4], 20)
    for toks, why, fed, n_ in got:
        assert n_ == len(fed)                                         # the state the next request reuses is exactly what was fed
    assert n                                                          # the last run of a request went bare


def test_prior_keeps_a_request_plain_whole_and_spends_its_cooldown(monkeypatch):
    monkeypatch.setattr("kyojin_core.spec.policy.BE_COOL", 200)       # one lost verdict covers the next requests
    eng = []
    reqs = [(IDS, dict(max_new=60)), (IDS[:-1] + [9], dict(max_new=30)), (IDS[:-2] + [9, 4], dict(max_new=30))]
    got, stats, _ = BP._serve(monkeypatch, reqs, taps=True, engine=eng)
    for (ids, kw), (toks, why, fed, n) in zip(reqs, got):
        assert toks == TR.plain(True, ids, kw["max_new"]) and n == len(fed)
    assert stats["be_off"] >= 1 and stats.get("spec_prior_plain", 0) == 2, stats
    e = eng[0]
    key, _ = e._be_key(type("S", (), {"ids": IDS})(), None, False)
    rec = e._be_prior.get(key)
    assert rec["state"] == "off" and 0 < rec["left"] < 200 - 2 * 30 + 1  # both skipped requests ran the cooldown down


def test_prior_cooldown_runs_out_then_probes():
    from kyojin_core.spec.policy import BreakEven, BreakEvenPrior
    p = BreakEvenPrior()
    p.put("k", dict(state="off", left=50, cool=64, pms=20.0))
    assert p.plain_left("k") == 50 and p.plain_left("other") == 0
    p.spend("k", 30)
    assert p.plain_left("k") == 20
    p.spend("k", 30)
    assert p.plain_left("k") == 0
    be = BreakEven(prior=p, key="k")
    assert be.state == "probe" and be.go() and be.pms == 20.0         # the next request probes the drafter again
    p.put("on", dict(state="on", left=0, cool=32, pms=18.0))
    p.spend("on", 10)
    assert p.plain_left("on") == 0


def test_eager_plain_step_without_taps_captures_none_and_keeps_the_token():
    """an eager (compile=False) engine's plain step of a request that will not draft again reads no aux rows (the synced path of Hy4 Mac: taps were captured and evaluated on every plain token)"""
    a, b = BP._stepper(taps=True), BP._stepper(taps=True)
    for st in (a, b):
        st.compile = False
        st.prefill(IDS)
    seen = []
    run0 = b.ex.run

    def run(*x, **k):
        seen.append(set(b.ex.capture))
        return run0(*x, **k)
    b.ex.run = run
    t, u, ra, rb = 4, 4, [], []
    for _ in range(6):
        t = a.step_argmax([t])
        u = b.step_argmax([u], taps=False)
        ra.append(t)
        rb.append(u)
    assert ra == rb and a.n == b.n
    assert seen and all(not c for c in seen)


def test_be_sig_follows_the_shared_document_prefix():
    """the gate's workload signature (policy.workload_sig) of two follow-ups on one cached 1024-token document is the same whatever
    their tail (a bench rep line / a new question): the second request inherits the first one's plain verdict"""
    from kyojin_core.server.mlx_engine import MlxEngine
    doc = list(range(1024))
    S = lambda ids: type("S", (), {"ids": ids})()  # noqa: E731
    a = MlxEngine._be_sig(None, S(doc + [1, 2, 3]))
    b = MlxEngine._be_sig(None, S(doc + [9, 8]))
    c = MlxEngine._be_sig(None, S([x + 7 for x in doc] + [1, 2, 3]))
    assert a == b and a != c and MlxEngine._be_sig(None, S([])) is not None
