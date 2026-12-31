"""Torch-free sampled path of the MLX engine (kyojin_core/spec/sampler.py), CPU, with `torch` BLOCKED in sys.modules (Mac MLX venvs have no torch).
host_row follows plain sampling exactly (chi-square at p = 1e-5); MlxEngine serves sampled requests plain and speculative
(fake drafter + a stub mlx.core) with the analytic chain law."""
from kyojin_core.engine.stepper import StepperDefaults
import math
import sys
import types

import numpy as np
import pytest

from kyojin_core.server.api import Sampling
from kyojin_core.spec import sampler as rn

Z5 = 4.265


def _evict_since(before, prefix=""):
    for k in list(sys.modules):
        if k not in before and k not in ("mlx", "mlx.core", "torch") and (not prefix or k.startswith(prefix)):
            mod = sys.modules.pop(k, None)
            parent, _, leaf = k.rpartition(".")
            if parent and getattr(sys.modules.get(parent), leaf, None) is mod:
                delattr(sys.modules[parent], leaf)


@pytest.fixture(autouse=True)
def no_torch(monkeypatch):
    before = set(sys.modules)
    monkeypatch.setitem(sys.modules, "torch", None)                    # any `import torch` on these paths raises ImportError
    try:
        yield
    finally:
        _evict_since(before, "kyojin_core")


def chi2_crit(dof):
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + Z5 * math.sqrt(a)) ** 3


def check_dist(counts, p, label=""):
    counts, p = np.asarray(counts, dtype=np.float64), np.asarray(p, dtype=np.float64)
    n = counts.sum()
    assert counts[p <= 0].sum() == 0, f"{label}: a zero-probability token was emitted"
    e = p * n
    big = e >= 5
    c_b, e_b = list(counts[big]), list(e[big])
    if e[~big].sum() > 0:
        c_b.append(counts[~big].sum())
        e_b.append(e[~big].sum())
    stat = sum((c - x) ** 2 / x for c, x in zip(c_b, e_b) if x > 0)
    dof = max(1, len(e_b) - 1)
    tv = 0.5 * np.abs(counts / n - p).sum()
    assert stat < chi2_crit(dof), f"{label}: chi2 {stat:.1f} >= {chi2_crit(dof):.1f} (dof {dof}, tv {tv:.4f})"
    assert tv < 0.06, f"{label}: tv {tv:.4f}"


V, K, N = 48, 3, 12000
SAMPLINGS = {
    "t0.7": Sampling(temperature=0.7),
    "t1.0": Sampling(temperature=1.0),
    "top_p0.9": Sampling(temperature=1.0, top_p=0.9),
    "top_k40": Sampling(temperature=1.0, top_k=40),
    "min_p0.05": Sampling(temperature=0.8, min_p=0.05, top_k=30, top_p=0.95),
}


def rows(seed):
    return np.random.default_rng(seed).standard_normal((K + 1, V)).astype(np.float32) * 2.5


@pytest.mark.parametrize("name", list(SAMPLINGS))
@pytest.mark.parametrize("kind", ["bad", "medium", "good"])
def test_host_row_equals_plain_sampling(name, kind):
    sp = SAMPLINGS[name]
    L = rows(sum(map(ord, name + kind)))
    P = rn.target_probs(L, sp)
    pick = rn.make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=1))
    if kind == "good":
        d = [int(P[i].argmax()) for i in range(K)]
    elif kind == "medium":
        d = [int(np.argsort(-P[i])[2]) for i in range(K)]
    else:
        d = [int(P[i].argmin()) for i in range(K)]
    hist = np.zeros((K + 1, V))
    for _ in range(N):
        out = rn.host_row(L, d, pick)
        assert out[:-1] == d[:len(out) - 1] and (len(out) == K + 1 or out[-1] != d[len(out) - 1])
        pick.took(len(out))
        for i, tok in enumerate(out):
            hist[i, tok] += 1
    check_dist(hist[0], P[0], f"{name}/{kind} tok1")
    for i in range(1, K + 1):
        if hist[i].sum() >= 2000:
            check_dist(hist[i], P[i], f"{name}/{kind} tok{i + 1}")


def test_target_probs_masks():
    L = rows(3)
    assert ((rn.target_probs(L, Sampling(temperature=1.0, top_k=5)) > 0).sum(-1) <= 5).all()
    P = rn.target_probs(L, Sampling(temperature=1.0, top_p=0.5))
    full = rn.target_probs(L, Sampling(temperature=1.0))
    for i in range(K + 1):
        kept = np.sort(full[i][P[i] > 0])[::-1]
        assert kept[:-1].sum() <= 0.5 + 1e-6                          # the kept set is the smallest prefix reaching top_p
    assert np.allclose(P.sum(-1), 1.0, atol=1e-5)
    assert np.array_equal(rn.target_probs(L[0], SAMPLINGS["t0.7"]), rn.target_probs(L, SAMPLINGS["t0.7"])[0])


def test_np_pick_seeded_and_never_zero_probability():
    sp = Sampling(temperature=1.0, top_k=4, seed=11)
    L = rows(4)
    a, b = rn.make_pick(sp), rn.make_pick(sp)
    sa = [a(L) for _ in range(50)]
    assert sa == [b(L) for _ in range(50)]
    P = rn.target_probs(L[-1], sp)
    assert all(P[t] > 0 for t in sa)


# ---------------------------------------------------------------- MlxEngine end to end (numpy logits, no mlx, no torch)
TV_ = 4
BIGRAM = np.random.default_rng(42).standard_normal((TV_, TV_)).astype(np.float32) * 1.5


class NpStepper(StepperDefaults):
    """logits of row t = BIGRAM[tok[t]] (numpy); step(rows="all") returns every row; a drafter is optional (spec_depth)"""

    def __init__(self, drafter=None, depth=0):
        self.chunk, self.n = 64, 0
        self.drafter, self.spec_depth = drafter, depth
        self.ex = types.SimpleNamespace(state={})

    def snapshot(self):
        return self.n

    def restore(self, snap):
        self.n = snap

    def prefill(self, ids):
        self.n += len(ids)
        return BIGRAM[np.asarray(ids)]

    def step(self, ids, rows="last", return_argmax=False):
        assert not return_argmax, "a sampled request never asks the argmax"
        self.n += len(ids)
        return BIGRAM[np.asarray(ids)]


class CycleDrafter:
    needs_taps, head, name = False, None, "cycle"

    def __init__(self):
        self.last = 0

    def reset(self, ids):
        self.last = ids[-1]

    def push(self, toks):
        self.last = toks[-1]

    def feed(self, *a):
        pass

    def propose(self, k):
        return [(self.last + 1 + i) % TV_ for i in range(k)]


@pytest.fixture
def fake_mlx(monkeypatch):
    before = set(sys.modules)
    dev_mod = sys.modules.get("kyojin_core.device")
    prev_dev = getattr(dev_mod, "_dev", None) if dev_mod is not None else None
    core = types.ModuleType("mlx.core")
    core.concatenate = lambda xs, axis=0: np.concatenate(xs, axis)
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    try:
        yield
    finally:
        cur_dev_mod = sys.modules.get("kyojin_core.device")
        if cur_dev_mod is not None:
            setattr(cur_dev_mod, "_dev", prev_dev)                           # drop any MLXDevice installed with the stub mx
        # Modules imported while mlx.core was stubbed (e.g. kyojin_core.backends.mlx_device) bind `mx` to the stub at import time;
        # evict them (and detach from their parent package) so subsequent tests re-import against the real mlx.core.
        _evict_since(before)


def drain(h):
    toks = []
    while True:
        ev = h.events.get(timeout=10)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            assert ev[0] == "done" and ev[1] == "length", ev
            return toks


def run_engine(st, sp, n_req=1500, L=2):
    from kyojin_core.server.mlx_engine import MlxEngine
    eng = MlxEngine(lambda: st, ctx=64, log=lambda *a: None)
    eng.start()
    try:
        assert eng.ready.wait(5) and eng.load_error is None
        hist = np.zeros(TV_ ** L)
        for i in range(n_req):
            t = drain(eng.submit([1], max_new=L, sampling=Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=i)))
            hist[sum(x * TV_ ** (L - 1 - j) for j, x in enumerate(t))] += 1
        return hist, dict(eng.stats)
    finally:
        eng.stop()


def chain(sp, L):
    P = rn.target_probs(BIGRAM, sp)
    out = np.zeros(TV_ ** L)
    for idx in range(TV_ ** L):
        seq = [(idx // TV_ ** (L - 1 - j)) % TV_ for j in range(L)]
        pr, last = 1.0, 1
        for x in seq:
            pr *= P[last, x]
            last = x
        out[idx] = pr
    return out


def test_mlx_engine_plain_sampled_without_torch(fake_mlx):
    sp = Sampling(temperature=1.0)
    hist, _ = run_engine(NpStepper(), sp)
    check_dist(hist, chain(sp, 2), "mlx plain sampled")


def test_mlx_engine_rejection_spec_without_torch(fake_mlx, monkeypatch):
    sp = Sampling(temperature=0.8, top_p=0.95)
    hist, stats = run_engine(NpStepper(CycleDrafter(), depth=3), sp, n_req=1500, L=3)
    assert stats["spec_rounds"] > 0 and stats["spec_drafted"] > 0 and stats["spec_accepted"] > 0
    check_dist(hist, chain(sp, 3), "mlx rejection spec")
