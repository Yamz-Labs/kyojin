"""On-device batch sampler (engine/pick.WaveSampler): token frequencies match the host law (spec.sampler.target_probs), per-lane seeds are
reproducible, and a wave of sampled lanes runs the pipelined decode (batch_pipe_ahead > 0) while a grammar lane keeps the synchronous round."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.backends.mlx_sampler import wave_sampler  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec.sampler import target_probs  # noqa: E402
from tests.server.test_mlx_batch_4u import Arr, V, drain, eng4, model  # noqa: E402,F401

LOGITS = np.random.default_rng(0).normal(0, 2.0, 40).astype(np.float32)
CASES = [dict(temperature=1.0, top_p=1.0), dict(temperature=0.7, top_p=0.9), dict(temperature=1.0, top_k=20),
         dict(temperature=1.0, min_p=0.05), dict(temperature=0.8, top_k=15, top_p=0.95)]


@pytest.mark.parametrize("kw", CASES)
def test_frequencies_match_host_law(kw):
    n = 4000
    sp = Sampling(seed=1, **kw)
    ds = wave_sampler([sp] * n)
    lg = mx.array(np.tile(LOGITS, (n, 1)))
    toks = np.array(ds(lg, list(range(n))))                      # n lanes, one draw each: n independent keys (seed, position)
    want = np.asarray(target_probs(LOGITS, sp), dtype=np.float64)
    want = want / want.sum()
    got = np.bincount(toks, minlength=len(want)) / n
    assert (want[toks] > 0).all(), "drew a token the host law excludes"
    m = want * n >= 5
    chi2 = float((((got * n - want * n) ** 2) / (want * n))[m].sum())
    assert chi2 < int(m.sum()) + 6 * np.sqrt(2 * m.sum()), (chi2, int(m.sum()))


def test_min_p_and_top_p_together_keep_the_host_support():
    """the wave cuts top_p on the probabilities min_p left, not renormalised, as the one-lane law does"""
    x = (np.random.default_rng(3).standard_normal(40) * 0.8).astype(np.float32)
    n, sp = 20000, Sampling(temperature=1.0, top_p=0.9, min_p=0.3, seed=1)
    toks = np.array(wave_sampler([sp] * n)(mx.array(np.tile(x, (n, 1))), list(range(n))))
    assert sorted(set(toks.tolist())) == np.flatnonzero(target_probs(x, sp) > 0).tolist()


def test_seed_reproducible_and_lane_independent():
    sps = [Sampling(temperature=1.0, seed=7), Sampling(temperature=1.0, seed=7), Sampling(temperature=1.0, seed=8), None]
    lg = mx.array(np.tile(LOGITS, (4, 1)))
    ds = wave_sampler(sps)
    runs = [[int(x) for x in np.array(ds(lg, [p] * 4))] for p in range(40)]
    again = [[int(x) for x in np.array(wave_sampler(sps)(lg, [p] * 4))] for p in range(40)]
    assert runs == again
    assert [r[0] for r in runs] == [r[1] for r in runs] and [r[0] for r in runs] != [r[2] for r in runs]
    assert all(r[3] == int(LOGITS.argmax()) for r in runs)           # the greedy lane is argmax


def test_mixed_laws_draw_what_each_lane_draws_alone(monkeypatch):
    """lanes that differ by temperature / top_p share one target_probs call; every lane's token is the one its own law gives alone"""
    from kyojin_core.spec import sampler as S
    laws = [dict(temperature=0.6, top_p=0.8), dict(temperature=0.9, top_p=0.95), dict(temperature=1.0), dict(temperature=0.7), dict(temperature=0.8, top_p=0.9, top_k=15),
            dict(temperature=1.2, top_p=0.7, top_k=15), dict(temperature=1.0, top_p=0.9, min_p=0.05)]
    sps = [Sampling(seed=i, **kw) for i, kw in enumerate(laws)]
    calls, real = [], S.target_probs
    monkeypatch.setattr(S, "target_probs", lambda x, sp, **k: calls.append(x.shape[0]) or real(x, sp, **k))
    lg = mx.array(np.random.default_rng(5).normal(0, 2.0, (len(sps), 3000)).astype(np.float32))
    ds, alone = wave_sampler(sps), [wave_sampler([sp]) for sp in sps]
    for pos in range(20):
        calls.clear()
        got = np.array(ds(lg, [pos] * len(sps))).tolist()
        assert sorted(calls) == [1, 2, 2, 2]
        assert got == [int(f(lg[i:i + 1], [pos])[0]) for i, f in enumerate(alone)]


def test_host_state_lanes_are_refused():
    for sp in (Sampling(temperature=1.0, presence_penalty=0.5), Sampling(temperature=1.0, constraint=object())):
        with pytest.raises(ValueError):
            wave_sampler([sp])


def _fake_logits(toks_hist):
    lg = np.zeros((len(toks_hist), V), np.float32)
    for i, h in enumerate(toks_hist):
        lg[i, model(h)] = 60.0                                        # peaked: any temperature <= 1 draws the model's token
    return mx.array(lg)


def test_sampled_wave_pipelines(eng4, monkeypatch):
    log = {"launch": 0, "step_sample": 0}

    def step(lanes, toks, prof=None, sample=None):
        for ln, t in zip(lanes, toks):
            ln.hist.append(t)
            ln.n += 1
        lg = _fake_logits([ln.hist for ln in lanes])
        log["step_sample"] += sample is not None
        return Arr([model(ln.hist) for ln in lanes]), (lg if sample is not None else [model(ln.hist) for ln in lanes])

    def launch(lanes, toks, sample=None):
        toks = [int(t) for t in (toks.tolist() if hasattr(toks, "tolist") else toks)]
        poss = [ln.n for ln in lanes]
        for ln, t in zip(lanes, toks):
            ln.hist.append(t)
            ln.n += 1
        log["launch"] += 1
        assert sample is not None
        return sample(_fake_logits([ln.hist for ln in lanes]), poss)

    def prefill(lanes, parts, head="none", return_logits=False):
        toks = [ln.prefill(list(p)) for ln, p in zip(lanes, parts)]
        idx = list(head) if isinstance(head, (list, tuple)) else list(range(len(lanes)))
        if not return_logits:
            return [toks[i] for i in idx], None
        lg = np.zeros((len(idx), V), np.float32)
        for j, i in enumerate(idx):
            lg[j, toks[i]] = 60.0
        return mx.array(lg), None

    monkeypatch.setattr(BD, "batch_prefill", prefill, raising=False)
    monkeypatch.setattr(BD, "batch_step", step)
    monkeypatch.setattr(BD, "batch_launch", launch, raising=False)
    eng, st = eng4(budget=None, pf_full=False)
    ds = [[7 + k, 8, 9, 10 + k] for k in range(3)]
    with eng.cv:
        hs = [eng.submit(d, max_new=40, sampling=Sampling(temperature=1.0, seed=k)) for k, d in enumerate(ds)]
    res = [drain(h)[0] for h in hs]
    for d, r in zip(ds, res):
        h, want = list(d), []
        for _ in range(40):
            want.append(model(h))
            h.append(want[-1])
        assert r == want
    assert eng.stats["batch_pipe_ahead"] > 0 and log["launch"] > 0
