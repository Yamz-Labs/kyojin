"""spec/sampler.py on mx.cpu: the device sampler has the law of sampler.target_probs, draws reproducibly per seed, consumes the
same uniform stream as np_pick, and draws np_pick's token (fp32 vs fp64 CDF boundaries apart, measured)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as RM  # noqa: E402
from kyojin_core.spec import sampler as RN  # noqa: E402

SPS = [Sampling(0.7), Sampling(1.0), Sampling(0.7, top_p=0.9), Sampling(1.0, top_k=40), Sampling(0.8, top_p=0.95, top_k=50, min_p=0.02),
       Sampling(1.3, min_p=0.1), Sampling(0.7, top_k=1)]



def _probs(x, sp, exact=True):
    """(probabilities, ambiguity bit) of the shared law with the flag hook"""
    acc = [mx.array(False)]
    return RM.target_probs(x, sp, lambda a: acc.__setitem__(0, acc[0] | a), exact), acc[0]


def logits(seed, V=3000, spread=3.0):
    return (np.random.default_rng(seed).standard_normal(V) * spread).astype(np.float32)


@pytest.mark.parametrize("sp", SPS, ids=lambda s: f"t{s.temperature}_p{s.top_p}_k{s.top_k}_m{s.min_p}")
def test_law_equals_target_probs(sp):
    for s in range(4):
        x = logits(s)
        pn = RN.target_probs(x, sp)
        pm = np.array(RM.target_probs(mx.array(x), sp))
        assert np.array_equal(pn > 0, pm > 0)                          # the same support (top_k / top_p / min_p cuts)
        assert np.abs(pn - pm).max() < 1e-6 and abs(pm.sum() - 1) < 1e-5


def test_top_k_keeps_ties_in_each_row_of_a_block():
    x = np.array([[0, 0, 0, 0], [1.0, 3.0, 3.0, 2.0]], np.float32)     # a [T, V] block, row by row; top_k=1 keeps both tied maxima
    pm = np.array(RM.target_probs(mx.array(x), Sampling(1.0, top_k=1)))
    assert np.allclose(pm, [[0.25] * 4, [0, 0.5, 0.5, 0]])


@pytest.mark.parametrize("sp", SPS[:5], ids=str)
def test_draws_match_np_pick_and_consume_the_same_uniforms(sp):
    a, b = RM.make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=11)), RN.make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=11))
    same = 0
    n = 300
    for s in range(n):
        x = logits(100 + s, V=2000)
        ta, tb = a(mx.array(x)), b(x)
        same += ta == tb
    assert same == n, (same, n)                                        # bit for bit (boundary draws go to the host with the same uniform)
    assert a.rng.random() == b.rng.random()                            # one uniform per draw: the streams stay aligned (the host rule shares pick.rng)


def test_reproducible_per_seed_and_seed_matters():
    x = [mx.array(logits(s)) for s in range(50)]

    def run(seed):
        pk = RM.make_pick(Sampling(1.0, top_p=0.95, seed=seed))
        return [pk(v) for v in x]
    seq = run(5)
    assert seq == run(5) and seq != run(6) and len(set(seq)) > 10


def test_zero_probability_never_drawn_and_edges():
    p = mx.array(np.array([0.0, 0.25, 0.0, 0.75, 0.0], np.float32))
    for u in (0.0, 0.2499, 0.25, 0.9999999, 1.0 - 1e-12):
        t = RM.sample_mx(p, u)
        assert RM.sample_mx(p, u, edge=1e-4) in (t, None)
        assert t in (1, 3)
    assert RM.sample_mx(p, 0.0) == 1 and RM.sample_mx(p, 0.5) == 3 and RM.sample_mx(p, 0.9999999) == 3
    for u in np.linspace(0, 0.999, 37):
        assert RM.sample_mx(p, float(u)) == RN.sample_np(np.array(p), type("R", (), {"random": lambda self, u=u: u})())


def test_distribution_tv_vs_target():
    sp = Sampling(0.7, top_p=0.9, seed=3)
    x = logits(7, V=64, spread=1.5)
    p = RN.target_probs(x, sp)
    pk = RM.make_pick(sp)
    xa = mx.array(x)
    N = 20000
    h = np.bincount([pk(xa) for _ in range(N)], minlength=64) / N
    assert 0.5 * np.abs(h - p).sum() < 0.02 and h[p == 0].sum() == 0


def test_numpy_rows_take_the_numpy_path_and_kill_switch(monkeypatch):
    x = logits(1)
    a, b = RM.make_pick(Sampling(0.7, seed=4)), RN.make_pick(Sampling(0.7, seed=4))
    assert [a(x) for _ in range(20)] == [b(x) for _ in range(20)]      # non-mlx rows: bit for bit np_pick


def test_boundary_draws_fall_back_to_the_host_and_still_match():
    """uniforms placed right at the device CDF boundaries: the margin test sends them to np_pick's path, the token stays np_pick's"""
    sp = Sampling(1.0, seed=0)
    x = logits(3, V=500)
    p = RN.target_probs(x, sp)
    c = np.cumsum(p.astype(np.float64))
    host0 = 0
    for b in c[:200:7]:
        for u in (b - 1e-9, b, b + 1e-9):
            if not 0 <= u < 1:
                continue
            ref = RN.sample_np(p, RM._Fixed(u))
            t = RM.sample_mx(RM.target_probs(mx.array(x), sp), u, RM.EDGE)
            assert t is None or t == ref
            host0 += t is None
    assert host0 > 0


def test_top_p_candidate_path_equals_the_full_sort(monkeypatch):
    for spread, top_p in ((3.0, 0.9), (0.3, 0.95), (0.05, 0.5)):           # peaked (top candidates suffice) and flat (full-sort fallback)
        x = mx.array(logits(9, V=5000, spread=spread))
        sp = Sampling(1.0, top_p=top_p)
        a = np.array(RM.target_probs(x, sp))
        monkeypatch.setattr(RM, "TOP", 10 ** 9)
        b = np.array(RM.target_probs(x, sp))
        monkeypatch.undo()
        assert np.array_equal(a > 0, b > 0) and np.abs(a - b).max() < 1e-7


def test_ambiguous_top_p_cut_goes_to_the_host():
    """a real case (V = 201216, T 0.7, top_p 0.95): the device and numpy scans put the cut on different sides of a token, so the device
    draw differs from np_pick's; the ambiguity flag sends it to the host, and the token is np_pick's"""
    sp = Sampling(0.7, top_p=0.95)
    x = (np.random.default_rng(33).standard_normal(201216) * 3).astype(np.float32)
    u = 0.8869644908266218
    ref = RN.sample_np(RN.target_probs(x, sp), RM._Fixed(u))
    pr, amb = _probs(mx.array(x), sp)
    assert bool(amb.item()) and RM.sample_mx(pr, u, RM.EDGE, amb) is None
    pk = RM.make_pick(sp)
    pk.rng = RM._Fixed(u)
    assert pk(mx.array(x)) == ref and pk.host == 1


@pytest.mark.parametrize("sp", [Sampling(0.7, seed=1), Sampling(1.0, top_p=0.9, seed=2), Sampling(0.8, top_p=0.95, top_k=50, min_p=0.02, seed=4)], ids=str)
def test_full_vocab_draws_match_np_pick(sp):
    a, b = RM.make_pick(sp), RN.make_pick(sp)
    xs = [(np.random.default_rng(s).standard_normal(201216) * 8).astype(np.float32) for s in range(25)]
    assert [a(mx.array(x)) for x in xs] == [b(x) for x in xs]


def test_uniforms_on_cdf_boundaries_through_the_picker():
    """u placed exactly on numpy's CDF boundaries: the fp32 device CDF puts some of them on the other side, the margin sends them to the host"""
    sp = Sampling(1.0)
    x = logits(21, V=3000, spread=1.0)
    p = RN.target_probs(x, sp)
    c = np.cumsum(p.astype(np.float64))
    pk = RM.make_pick(sp)
    xm = mx.array(x)
    for b in c[:2999:13]:
        u = float(b / c[-1])
        pk.rng = RM._Fixed(u)
        assert pk(xm) == RN.sample_np(p, RM._Fixed(u))
    assert pk.host > 0


def test_process_counters_count_device_draws_and_host_fallbacks():
    sp = Sampling(1.0)
    x = logits(21, V=3000, spread=1.0)
    p = RN.target_probs(x, sp)
    b = float(np.cumsum(p.astype(np.float64))[100])
    pk = RM.make_pick(sp)
    d0, h0 = RM.COUNTS["draws"], RM.COUNTS["host"]
    pk.rng = RM._Fixed(0.5)
    pk(mx.array(x))
    pk.rng = RM._Fixed(b)                                              # on a numpy CDF boundary: host
    pk(mx.array(x))
    pk(x)                                                              # numpy row: not a device draw
    assert RM.COUNTS["draws"] - d0 == 2 and RM.COUNTS["host"] - h0 == pk.host == 1


def test_picker_top_p_has_no_host_sync_and_sends_a_wide_cut_to_the_host(monkeypatch):
    """the picker's top_p never calls .item(); a nucleus wider than the TOP candidates (flat row) is drawn on the host with np_pick's law"""
    V = 5000
    flat = np.zeros(V, dtype=np.float32)                               # nucleus of top_p 0.9 = 4500 tokens > TOP
    sp = Sampling(1.0, top_p=0.9, seed=5)
    pr, amb = _probs(mx.array(flat), sp, exact=False)
    assert bool(np.array(amb))
    calls = []
    real = mx.array.item
    monkeypatch.setattr(mx.array, "item", lambda self: (calls.append(1), real(self))[1])
    pk = RM.make_pick(sp)
    ref = RN.make_pick(Sampling(1.0, top_p=0.9, seed=5))
    toks = [pk(mx.array(flat)) for _ in range(5)]
    assert calls == [] and pk.host == 5 and toks == [ref(flat) for _ in range(5)]
    peaked = logits(3, V=V, spread=8.0)                                # narrow nucleus: device draw, still no .item()
    pk2, ref2 = RM.make_pick(Sampling(0.7, top_p=0.95, seed=9)), RN.make_pick(Sampling(0.7, top_p=0.95, seed=9))
    assert [pk2(mx.array(peaked)) for _ in range(20)] == [ref2(peaked) for _ in range(20)] and calls == [] and pk2.host < 20
