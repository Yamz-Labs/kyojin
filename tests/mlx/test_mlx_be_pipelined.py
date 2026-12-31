# SPDX-License-Identifier: MIT
"""BreakEven's plain stretches pipelined on MLX (mlx_batch.Wave.lone_arm / lone_round + Stepper.launch_rows1): when the measured gate stops drafting (a drafter
below break-even, ERNIE story prose on the Mac), its plain tokens run one step ahead, as plain greedy decode does (the host builds step n + 1 on the
LAZY token of step n while the device runs step n), instead of one synced one-row round per token: the KRN-MLX gate measured prose at 0.93x the
pipelined plain floor with the gate on. Real compiled Stepper on the swa_pool + MLA toy (MLX CPU), virtual clock for the gate's decisions:
tokens == plain greedy, the state (fed / n) left for the next request is exact, stop / length ends inside a pipelined run, kill flag."""
from kyojin_core.engine.state_iface import DraftDiskState
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from tests.mlx import test_mlx_spec_rewind as TR  # noqa: E402

PLAIN_MS, SPEC_MS = 20.0, 46.0


class Wrong(DraftDiskState):
    """a drafter below break-even: proposes a token the toy never picks after the prompt (accepts ~0); records what it is told"""
    head, name = None, "wrong"

    def __init__(self, taps=False):
        self.needs_taps = taps
        self.pushed, self.fed = [], []

    def reset(self, ids):
        pass

    def push(self, toks):
        self.pushed.extend(int(t) for t in toks)

    def feed(self, taps, *a):
        self.fed.append(np.array(taps))

    def propose(self, k):
        return [TR.V - 1] * k


class WrongConf(Wrong):
    """the same drafter with confidences: the shared measured controller (SpecController) drives the rounds"""
    def propose_conf(self, k):
        return [TR.V - 1] * k, [0.9] * k

    def extend_conf(self, n):
        return [TR.V - 1] * n, [0.9] * n


class TapEx(TR.ToyEx):
    """the toy with an aux tap: the row's embedding + its position (a row read at the wrong position shows)"""
    def __init__(self):
        super().__init__(True)
        self.capture, self.captured = set(), {}

    def run(self, tokens, pos, head_rows="last"):
        o = super().run(tokens, pos, head_rows)
        if "tap" in self.capture:
            self.captured["tap"] = self.E[tokens] + pos.astype(mx.float32)[:, None]
        return o


def _stepper(depth=4, taps=False):
    st = Stepper(TapEx() if taps else TR.ToyEx(True), chunk=7, compile=True, aux=("tap",) if taps else ())
    st.drafter, st.spec_depth = Wrong(taps), depth
    return st


class Rec:
    """the BreakEven instances the engine made and the plain rounds they were told about: (ref,)"""
    def __init__(self, monkeypatch):
        from kyojin_core.spec import policy
        self.made, self.plain = [], []
        orig_init, orig_obs = policy.BreakEven.__init__, policy.BreakEven.observe
        rec = self

        def init(be, *a, **k):
            orig_init(be, *a, **k)
            rec.made.append(be)

        def obs(be, drafted, emitted, ms, ref=True, **note):
            if int(drafted) <= 0:
                rec.plain.append(bool(ref))
            return orig_obs(be, drafted, emitted, ms, ref=ref, **note)
        monkeypatch.setattr(policy.BreakEven, "__init__", init)
        monkeypatch.setattr(policy.BreakEven, "observe", obs)


def _serve(monkeypatch, reqs, pipeline="1", clocked=True, taps=False, keep=None, conf=False, one_ms=PLAIN_MS, engine=None):
    from kyojin_core.server import mlx_engine as ME
    assert all(0 <= i < TR.V for ids, _ in reqs for i in ids), "prompt id outside the toy vocabulary: MLX gather reads out of bounds"
    if pipeline == "0":
        from kyojin_core.backends.mlx_stepper import Stepper
        monkeypatch.setattr(Stepper, "pipeline_ok", lambda self: False)
        monkeypatch.setattr(Stepper, "pipeline_rows_ok", lambda self: False)
    clock = [0.0]
    launches = []
    st = _stepper(taps=taps)
    if conf:
        st.drafter = WrongConf(taps)
    if keep is not None:
        keep.append(st)
    if clocked:
        import time as _time
        ns = {k: getattr(_time, k) for k in dir(_time) if not k.startswith("_")}
        ns["perf_counter"] = lambda: clock[0]
        monkeypatch.setattr(ME, "time", types.SimpleNamespace(**ns))
        step, launch = st.step, st.launch_rows1

        def tstep(ids, *a, **k):
            clock[0] += (one_ms if len(ids) == 1 else SPEC_MS) * 1e-3
            return step(ids, *a, **k)

        def tlaunch(tok, fn=launch):
            launches.append(isinstance(tok, mx.array))
            clock[0] += PLAIN_MS * 0.9e-3                            # pipelined: the host no longer waits between steps
            return fn(tok)
        st.step, st.launch_rows1 = tstep, tlaunch
        st.launch_plain = lambda tok, fn=st.launch_plain: tlaunch(tok, fn)   # the bare (no taps) plain launches: same device time
    eng = ME.MlxEngine(lambda: st, ctx=200, log=lambda *a: None)
    if engine is not None:
        engine.append(eng)
    eng.start()
    out = []
    try:
        assert eng.ready.wait(60) and eng.load_error is None
        for ids, kw in reqs:
            h = eng.submit(list(ids), **kw)
            toks = []
            while True:
                ev = h.events.get(timeout=60)
                if ev[0] != "tok":
                    break
                toks.append(ev[1])
            out.append((toks, ev[1], list(eng.fed), eng.st.n))
        if keep is not None:
            keep.append(eng.tap_tail)
        return out, dict(eng.stats), launches
    finally:
        eng.stop()


IDS = [3, 5, 7, 11, 2, 9, 4, 13, 6, 1, 8, 12, 10, 14, 15]


def test_launch_rows1_chain_equals_synced_one_row_rounds():
    a, b = _stepper(), _stepper()
    a.prefill(IDS)
    b.prefill(IDS)
    t = 4
    ref = []
    for _ in range(12):
        t = a.step([t], rows="all", return_argmax=True)[0]
        ref.append(t)
    seen = []
    orig = mx.async_eval
    mx.async_eval = lambda *a: (seen.append(1), orig(*a))[1]
    try:
        got, cur = [], b.launch_rows1(4)
        for k in range(12):
            nxt = b.launch_rows1(cur[0]) if k < 11 else None
            got.append(int(cur[0].item()))
            assert cur[1] is None                                     # no aux taps on this toy
            cur = nxt
    finally:
        mx.async_eval = orig
    assert got == ref and a.n == b.n == len(IDS) + 12
    assert len(seen) >= 11                                            # every launch on a traced program is left running (async_eval), not waited for


def test_pipeline_rows_rules(monkeypatch):
    st = _stepper()
    assert st.pipeline_rows_ok() is True
    st.compile = False
    assert st.pipeline_rows_ok() is False
    st.compile, st._rt = True, ["a host row table"]
    assert st.pipeline_rows_ok() is False


def test_plain_run_rules_cover_eager_host_row_graphs():
    """an eager graph whose only host inputs are its engram row reads runs its plain stretches as its plain decode (step()): BreakEven keeps
    them under the pipelined-plain key, as when they ran on the deferred-rows path (a key change re-decided depth: other text, -27 % decode)"""
    st = _stepper()
    assert st.plain_run_ok() is True                                  # compiled: pipeline_rows_ok
    st.compile = False
    assert st.plain_run_ok() is False                                 # eager, no host-row block: not a plain-decode run
    st._engram = True
    assert st.plain_run_ok() is True
    st._rt = ["a host row table"]
    assert st.plain_run_ok() is False


def test_launch_plain_on_an_eager_graph_is_the_synchronous_step():
    a, b = _stepper(), _stepper()
    a.compile = b.compile = False
    a.prefill(IDS)
    b.prefill(IDS)
    got, cur = [], a.launch_plain(4)
    ref = [b.step_argmax([4])]
    for _ in range(6):
        got.append(int(cur.reshape(-1)[0].item()))
        cur = a.launch_plain(cur)
        ref.append(b.step_argmax([ref[-1]]))
    got.append(int(cur.reshape(-1)[0].item()))
    assert got == ref and a.n == b.n


def test_breakeven_plain_stretches_run_pipelined_and_exact(monkeypatch):
    ref = TR.plain(True, IDS, 60)
    reqs = [(IDS, dict(max_new=60)), (IDS + [3, 5], dict(max_new=25))]
    rec = Rec(monkeypatch)
    got, stats, launches = _serve(monkeypatch, reqs)
    assert [b.plain_n for b in rec.made] == [4, 4]                    # a pipelined plain measurement: 4 tokens, the first and last not references
    runs = sum(1 for a, b in zip([True] + rec.plain, rec.plain) if not b)
    assert 0 < runs < len(rec.plain) / 3 and not rec.plain[0] and not rec.plain[-1]     # the non-reference ends of the pipelined runs
    assert got[0][0] == ref and got[0][1] == "length"
    assert stats["be_off"] >= 1 and stats["spec_pipelined_plain"] > 30, stats
    assert sum(launches) > 0.5 * len(launches) and not all(launches)  # most launches take the previous launch's LAZY token: one step ahead
    for toks, why, fed, n in got:
        assert n == len(fed)                                          # the state the next request reuses is exactly what was fed
    ref2 = TR.plain(True, IDS + [3, 5], 25)
    assert got[1][0] == ref2
    rec.made.clear(); rec.plain.clear()
    base, bstats, blaunch = _serve(monkeypatch, reqs, pipeline="0")
    assert [g[:3] for g in got] == [b[:3] for b in base] and not blaunch and "spec_pipelined_plain" not in bstats
    assert [b.plain_n for b in rec.made] == [2, 2] and all(rec.plain)


class _Lazy:
    """a launched lazy token: records any view built on it (reshape / index) before its read"""

    def __init__(self, a, views):
        self.a, self.views = a, views

    def item(self):
        return self.a.item()

    def reshape(self, *s):
        self.views.append("reshape")
        return self.a.reshape(*s)

    def __getitem__(self, i):
        self.views.append("index")
        return self.a[i]

    def __getattr__(self, k):
        return getattr(self.a, k)


def test_pipelined_plain_tokens_count_their_wall_ms(monkeypatch):
    """every pipelined plain token adds its own wall ms to the engine's verify time (the reply log's verify+plain ms per round)"""
    from kyojin_core.engine import lone
    seen, orig = [], lone.record_plain_step
    monkeypatch.setattr(lone, "record_plain_step", lambda eng, ms: (seen.append(ms), orig(eng, ms))[1])
    ids = [int(x) for x in np.random.default_rng(3).integers(1, TR.V, 20)]
    _got, stats, _launches = _serve(monkeypatch, [(ids, dict(max_new=120))])
    assert len(seen) == stats["spec_pipelined_plain"] > 30
    assert sum(seen) > 0.5 * PLAIN_MS * len(seen), seen[:8]
    assert stats["spec_verify_ms"] >= sum(seen)


def test_plain_stretch_reads_the_launched_token_without_views(monkeypatch):
    """the stretch reads each token from the launched array itself: a view node (reshape / index) is evaluated in stream order, behind
    the next step already async_eval'd, and delayed the read by ~1.2 ms/token (ds41 Mac 8K)"""
    from kyojin_core.backends.mlx_stepper import Stepper as S
    views, wrapped = [], [0]
    for name in ("launch_rows1", "launch_plain"):
        orig = getattr(S, name)

        def launch(self, tok, orig=orig):
            out = orig(self, tok.a if isinstance(tok, _Lazy) else tok)
            wrapped[0] += 1
            return (_Lazy(out[0], views), out[1]) if isinstance(out, tuple) else _Lazy(out, views)
        monkeypatch.setattr(S, name, launch)
    ref = TR.plain(True, IDS, 60)
    got, stats, _ = _serve(monkeypatch, [(IDS, dict(max_new=60))])
    assert got[0][0] == ref and stats["spec_pipelined_plain"] > 30
    assert wrapped[0] > 30 and views == []


IDS_STOP = [26, 19, 15, 8, 9, 1, 2, 0, 5, 25, 20, 28, 15, 18, 30]     # its greedy text meets a new token in the middle of a pipelined run


def test_stop_and_length_inside_a_pipelined_run(monkeypatch):
    ref = TR.plain(True, IDS_STOP, 60)
    from kyojin_core.backends.mlx_stepper import Stepper as S
    pos = []
    orig = S.launch_rows1
    monkeypatch.setattr(S, "launch_rows1", lambda self, tok: (pos.append(self.n), orig(self, tok))[1])
    _serve(monkeypatch, [(IDS_STOP, dict(max_new=60))])
    piped = {p - len(IDS_STOP) + 1 for p in pos}                      # the launch at position p reads the generated token at index p - len + 1
    cand = [g for g in sorted(piped) if 12 < g < 58 and ref[g] not in ref[:g] and g - 1 in piped and g + 1 in piped]
    assert cand, (sorted(piped), ref)                                 # a token met first in the middle of a pipelined run
    g = cand[0]
    got, stats, _ = _serve(monkeypatch, [(IDS_STOP, dict(max_new=60, stop_ids=(ref[g],))), (IDS, dict(max_new=33))])
    (t1, why1, fed1, n1), (t2, why2, fed2, n2) = got
    assert why1 == "stop" and t1 == ref[:g] and n1 == len(fed1)
    assert why2 == "length" and t2 == TR.plain(True, IDS, 33) and n2 == len(fed2) == len(IDS) + 33 - 1   # no step launched past max_new


def test_sampled_requests_stay_on_synced_rounds(monkeypatch):
    from kyojin_core.server.api import Sampling
    got, stats, launches = _serve(monkeypatch, [(IDS, dict(max_new=40, sampling=Sampling(0.7, 1.0, 0, 0.0, seed=3)))])
    assert len(got[0][0]) == 40 and not launches and "spec_pipelined_plain" not in stats


def test_breakeven_reference_skips_the_first_token_of_a_run():
    from kyojin_core.spec.policy import BreakEven
    be = BreakEven(plain_n=3, min_rounds=2, margin=0.0)
    for _ in range(2):
        be.observe(4, 1, 46.0)
    assert be.plain_run() == 3 and not be.go()
    be.observe(0, 1, 30.0, ref=False)                                 # the run's first token waited for its launch
    assert be.pms is None and be.plain_run() == 2
    be.observe(0, 1, 18.0)
    be.observe(0, 1, 18.0)
    assert be.pms == pytest.approx(18.0) and be.plain_run() == 0
    assert be.state == "on"
    be.observe(4, 1, 46.0)                                            # 1 token / 46 ms < 1 / 18 ms: off for a cooldown
    assert be.state == "off" and be.plain_run() == be.cool and not be.go()
    assert BreakEven().plain_n == 2


def test_breakeven_remeasure_is_plain_n_minus_one():
    from kyojin_core.spec.policy import BreakEven
    for n in (2, 3, 4):
        be = BreakEven(plain_n=n, min_rounds=2, plain_every=5, margin=0.0)
        be.observe(4, 4, 46.0)
        be.observe(4, 4, 46.0)
        assert be.plain_run() == n
        for _ in range(n):
            be.observe(0, 1, 20.0)
        for _ in range(5):
            assert be.plain_run() == 0
            be.observe(4, 4, 46.0)
        assert be.state == "on" and be.plain_run() == n - 1            # the re-measure: the first token of the run is not a reference


def test_breakeven_probe_needs_the_margin():
    from kyojin_core.spec.policy import BreakEven

    def probe(margin, spec_ms, rounds=3):
        be = BreakEven(min_rounds=2, margin=margin, cool=4, probe=2)
        be.observe(4, 1, 46.0)
        be.observe(4, 1, 46.0)
        be.observe(0, 1, 20.0)
        be.observe(0, 1, 20.0)
        be.observe(4, 1, 46.0)
        assert be.state == "off"
        for _ in range(be.plain_run()):
            be.observe(0, 1, 20.0)
        assert be.state == "probe" and be.go()
        for _ in range(rounds):
            be.observe(4, 2, spec_ms)
        return be.state
    assert probe(0.0, 39.6) == "on"                                   # 2 tok / 39.6 ms = 1.0101x plain, above 0 % margin
    assert probe(0.02, 39.6, rounds=3) == "probe"                     # inside 2 % deadband: unclear extends the probe before giving up
    assert probe(0.02, 39.6, rounds=9) == "off"                       # probe gives up if it never clears the margin
    assert probe(0.02, 38.8) == "on"                                  # 1.031x plain: clears the 2 % margin


def test_breakeven_margin(monkeypatch):
    from kyojin_core.spec.policy import BreakEven, SPEC_BAND
    assert BreakEven().margin == pytest.approx(SPEC_BAND)
    assert BreakEven(margin=0.0).margin == 0.0

    def run(margin, spec_ms):
        be = BreakEven(min_rounds=2, margin=margin)
        be.observe(4, 2, spec_ms)
        be.observe(4, 2, spec_ms)
        be.observe(0, 1, 20.0)
        be.observe(0, 1, 20.0)
        be.observe(4, 2, spec_ms)
        return be.state
    assert run(0.0, 39.6) == "on" and run(0.02, 39.6) == "on"         # 1.0101x inside 2 % deadband: unclear keeps "on"
    assert run(0.02, 42.0) == "off"                                   # 0.952x below 1 - 2 %: clear loss turns off
    assert run(0.02, 38.8) == "on"                                    # 1.031x plain: clear win stays on


def test_breakeven_plain_reference_is_the_runs_cost_per_token(monkeypatch):
    """#126: the clocked harness (as the ERNIE Mac trace) pays a token's device time in the NEXT launch, so the last read of a run costs ~0 and
    the first launch waits; the plain reference BreakEven judges with must be what a plain token of a run costs (0.9 * PLAIN_MS here), not
    the mean of those intervals (the 0 ms ends made plain look ~30 % faster and turned spec off where it won)"""
    rec = Rec(monkeypatch)
    _serve(monkeypatch, [(IDS, dict(max_new=80))])
    be = rec.made[0]
    assert be.n["be_plain_measures"] > 0
    assert be.pms == pytest.approx(0.9 * PLAIN_MS, rel=0.02), be.pms


