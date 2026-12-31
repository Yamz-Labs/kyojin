"""Exact speculative rejection sampling (kyojin_core/spec/sampler.py), CPU.

Statistical proofs (chi-square at p = 1e-5 + total-variation bound) that the tokens a round emits (the target's own draw after each row, a draft kept
while it equals the draw) follow EXACTLY the plain-sampling distribution (temperature 0.7 / 1.0, top_p 0.9, top_k 40, min_p), for bad / medium / good
drafters; a negative control (a wrong residual) shows the test has the power to see a bias. A seed's text is the same with and without drafts.
End to end: GraphSpec.generate(pick=make_pick(sp)) over a stochastic toy executor drafts, and its 3-token sequences match the analytic
chain. Edge cases: temp 0 (greedy untouched), 0 accepted, all accepted + bonus, seeded reproducibility,
kill switch, make_pick == target_probs."""
from kyojin_core.engine.stepper import StepperDefaults
import math
import random
import zlib

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.graph_engine import make_pick  # noqa: E402
from kyojin_core.spec import sampler as rj  # noqa: E402

Z5 = 4.265                                                     # one-sided normal quantile of p = 1e-5


def chi2_crit(dof: int) -> float:
    """Wilson-Hilferty chi-square quantile at p = 1e-5"""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + Z5 * math.sqrt(a)) ** 3


def check_dist(counts, p, label=""):
    """counts [V] vs exact probabilities p [V]: zero-probability cells must be empty; chi-square over cells (expected < 5 merged)"""
    counts, p = torch.as_tensor(counts, dtype=torch.float64), torch.as_tensor(p, dtype=torch.float64)
    n = float(counts.sum())
    assert n > 0
    assert float(counts[p <= 0].sum()) == 0, f"{label}: a zero-probability token was emitted"
    e = p * n
    big = e >= 5
    c_b, e_b = list(counts[big].tolist()), list(e[big].tolist())
    if float(e[~big].sum()) > 0:
        c_b.append(float(counts[~big].sum()))
        e_b.append(float(e[~big].sum()))
    stat = sum((c - x) ** 2 / x for c, x in zip(c_b, e_b) if x > 0)
    dof = max(1, len(e_b) - 1)
    tv = 0.5 * float((counts / n - p).abs().sum())
    assert stat < chi2_crit(dof), f"{label}: chi2 {stat:.1f} >= {chi2_crit(dof):.1f} (dof {dof}, tv {tv:.4f}, n {n:.0f})"
    assert tv < 0.06, f"{label}: tv {tv:.4f}"
    return stat, tv


V, K, N = 64, 3, 40000
SAMPLINGS = {
    "t0.7": Sampling(temperature=0.7),
    "t1.0": Sampling(temperature=1.0),
    "top_p0.9": Sampling(temperature=1.0, top_p=0.9),
    "top_k40": Sampling(temperature=1.0, top_k=40),
    "min_p0.05": Sampling(temperature=0.8, min_p=0.05, top_k=50, top_p=0.95),
}


def rows(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(K + 1, V, generator=g) * 2.5


def drafts_for(kind, P):
    """bad = the least likely token (outside the support under top_k / top_p / min_p), medium = the 3rd most likely, good = the argmax"""
    if kind == "good":
        return [int(P[i].argmax()) for i in range(K)]
    if kind == "medium":
        return [int(P[i].argsort(descending=True)[2]) for i in range(K)]
    if kind == "bad":
        return [int(P[i].argmin()) for i in range(K)]
    raise KeyError(kind)


def histograms(d, na, nx):
    """[B, K] drafts, [B] accepted, [B] next -> [K + 1, V] token histogram per position of the round"""
    hist = torch.zeros(K + 1, V)
    for i in range(K + 1):
        toks = torch.cat([d[na > i, i] if i < K else d[:0, 0], nx[na == i]])
        hist[i] += torch.bincount(toks, minlength=V).float()
    return hist


def verify(logits, drafts, pick):
    """one request's round -> (n accepted, next token)"""
    row = rj.SampledRows([pick]).round([logits], [[0, *drafts]])[0]
    n = next((i for i, (x, y) in enumerate(zip(drafts, row)) if x != y), len(drafts))
    pick.took(n + 1)
    return n, row[n]


def by_race(L, sp, d, gen):
    """n rounds at once: [n, K] drafts -> (accepted [n], next token [n])"""
    n, m = d.shape[0], d.shape[1] + 1
    noise = torch.empty(n * m, V).exponential_(1.0, generator=gen)
    row = rj.race(L[:m].repeat(n, 1), noise, sp).reshape(n, m)
    na = (row[:, :-1] == d).long().cumprod(-1).sum(-1)
    return na, row.gather(1, na[:, None])[:, 0]


def run_rounds(L, sp, kind, n=N, seed=1, verify=by_race):
    """n verify rounds over fixed target rows (a target whose next-token law does not depend on the history):
    histograms of tok1, of tok2 | d1 accepted, of tok3 | d1 d2 accepted, of the bonus | all accepted"""
    P = rj.target_probs(L, sp)
    d = torch.as_tensor(drafts_for(kind, P)).expand(n, K).contiguous()
    na, nx = verify(L, sp, d, torch.Generator().manual_seed(seed))
    assert int(na.min()) >= 0 and int(na.max()) <= K
    return P, histograms(d, na, nx)


@pytest.mark.parametrize("name", list(SAMPLINGS))
@pytest.mark.parametrize("kind", ["bad", "medium", "good"])
def test_a_round_equals_plain_sampling(name, kind):
    sp = SAMPLINGS[name]
    P, hist = run_rounds(rows(zlib.crc32(f"{name}/{kind}".encode()) % 1000), sp, kind)
    check_dist(hist[0], P[0], f"{name}/{kind} tok1")
    for i in range(1, K + 1):                                  # deeper positions: tested where the accepted prefix is frequent enough
        if hist[i].sum() >= 2000:
            check_dist(hist[i], P[i], f"{name}/{kind} tok{i + 1}")


def test_negative_control_wrong_residual_is_detected():
    """a verify that draws the correction from p instead of the residual over-weights the draft: the test must reject it"""
    def wrong(L, sp, d, gen):
        B = d.shape[0]
        P = rj.target_probs(L, sp).expand(B, K + 1, V)
        pd = P[:, :K].gather(-1, d.unsqueeze(-1)).squeeze(-1)
        n = (torch.rand(B, K, generator=gen) < pd).long().cumprod(-1).sum(-1)
        cand = torch.multinomial(P.reshape(-1, V), 1, generator=gen).reshape(B, K + 1)
        return n, cand.gather(1, n.unsqueeze(1)).squeeze(1)
    P, hist = run_rounds(rows(5), SAMPLINGS["t1.0"], "good", verify=wrong)
    with pytest.raises(AssertionError):
        check_dist(hist[0], P[0], "wrong residual")


def test_single_round_verify_matches_the_batch_law():
    """the servers' path: one picker, its noise spent by what each round emitted"""
    sp = SAMPLINGS["top_p0.9"]
    L = rows(11)
    P = rj.target_probs(L, sp)
    d = drafts_for("medium", P)
    pk = make_pick(Sampling(sp.temperature, sp.top_p, seed=3))
    hist = torch.zeros(V)
    for _ in range(4000):
        n, t = verify(L, d, pk)
        hist[d[0] if n > 0 else t] += 1
    check_dist(hist, P[0], "single-round verify")


def test_target_probs_is_make_pick():
    """the batched transform draws the same token as make_pick from the same seed (same law, same RNG stream)"""
    L = rows(7)
    for sp in SAMPLINGS.values():
        P = rj.target_probs(L, sp)
        assert torch.allclose(P.sum(-1), torch.ones(K + 1), atol=1e-5)
        for i in range(K + 1):
            for seed in range(40):
                pk = make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=seed))
                g = torch.Generator().manual_seed(seed)
                assert pk(L[i]) == int(torch.multinomial(P[i], 1, generator=g))
    sp = SAMPLINGS["top_k40"]
    assert int((rj.target_probs(L, sp) > 0).sum(-1).max()) <= 40
    assert torch.equal(rj.target_probs(L[0], sp), rj.target_probs(L, sp)[0])     # 1-D row == the batched row


def test_zero_accepted_never_emits_the_rejected_draft():
    sp = Sampling(temperature=1.0, top_k=8)
    L = rows(3)
    P = rj.target_probs(L, sp)
    d = [int(P[i].argmin()) for i in range(K)]                 # p(d) = 0 under top_k: always rejected
    pk = make_pick(Sampling(temperature=1.0, top_k=8, seed=0))
    for _ in range(300):
        n, t = verify(L, d, pk)
        assert n == 0 and t != d[0] and float(P[0, t]) > 0


def test_all_accepted_then_bonus_from_the_last_row():
    sp = Sampling(temperature=1.0)
    L = rows(4)
    d = [int(L[i].argmax()) for i in range(K)]
    L[:K] = -1e4
    for i in range(K):
        L[i, d[i]] = 0.0                                       # p_i(d_i) = 1: every draft accepted
    P = rj.target_probs(L, sp)
    pk = make_pick(Sampling(temperature=1.0, seed=0))
    bonus = torch.zeros(V)
    for _ in range(4000):
        n, t = verify(L, d, pk)
        assert n == K
        bonus[t] += 1
    check_dist(bonus, P[K], "bonus")


@pytest.mark.parametrize("host", [False, True], ids=["torch", "numpy"])
def test_a_seed_has_one_text_whatever_is_drafted(host):
    """rounds of any length, trees and plain steps mixed: the tokens are those of plain steps alone"""
    from kyojin_core.spec.tree import DraftTree
    table = torch.randn(V, V, generator=torch.Generator().manual_seed(2)) * 2.0
    sp, rnd = Sampling(temperature=0.9, top_p=0.95, seed=17), random.Random(1)
    look = (lambda toks: table[torch.as_tensor(toks)].numpy()) if host else (lambda toks: table[torch.as_tensor(toks)])
    pk, plain = make_pick(sp), [3]
    while len(plain) < 200:
        plain.append(pk(look([plain[-1]])[0]))
    pk, out, kept = make_pick(sp), [3], 0
    while len(out) < 200:
        k = rnd.randrange(5)
        if k == 0:
            out.append(pk(look([out[-1]])[0]))
            continue
        good = plain[len(out):len(out) + k] if rnd.random() < .7 else [rnd.randrange(V) for _ in range(k)]
        t = [out[-1], *good]
        if rnd.random() < .5:
            t = DraftTree(out[-1])
            t.add(0, (good[0] + 1) % V, 0.0)
            at = 0
            for x in good:
                at = t.add(at, x, 0.0)
        draws = rj.SampledRows([pk])
        row = draws.round([look(list(t))], [t])[0]
        if isinstance(t, DraftTree):
            path = t.walk(row)
            em = [t[r] for r in path[1:]] + [row[path[-1]]]
        else:
            n = next((i for i, (x, y) in enumerate(zip(good, row)) if x != y), len(good))
            em = row[:n + 1]
        kept += len(em) - 1
        draws.took(0, len(em))
        out += em
    assert out[:200] == plain and kept > 50


def test_seeded_reproducibility():
    L = rows(10)

    def seq(seed):
        pk = make_pick(Sampling(temperature=0.7, top_p=0.9, seed=seed))
        P = rj.target_probs(L, pk.sp)
        d = [int(P[i].argmax()) for i in range(K)]
        return [rj.SampledRows([pk]).round([L], [[0, *d]])[0] for _ in range(50)]
    assert seq(123) == seq(123)
    assert seq(123) != seq(124)


def test_greedy_sampled_spec():
    assert rj.sampled_spec(None) is False                      # temperature 0: pick is None, the argmax path is untouched
    assert make_pick(Sampling(temperature=0.0, seed=1)).sp.greedy
    pk = make_pick(Sampling(temperature=0.7, seed=1))
    assert rj.sampled_spec(pk) is True
    assert rj.sampled_spec(lambda row: 0) is False             # a bare picker (no Sampling attached) never drafts


# ---------------------------------------------------------------- end to end: GraphSpec.generate(pick=...) over a stochastic toy target
TV_ = 4
_g = torch.Generator().manual_seed(42)
BIGRAM = torch.randn(TV_, TV_, generator=_g) * 1.5              # logits of the next token given the last one


class _Be:
    dev = "cpu"


class BigramEx:
    """target logits of row t = BIGRAM[tok[t]] over an AppendKV token buffer (rewinds in place)"""

    def __init__(self):
        self.be = _Be()
        self.state = {"s": {"spec": {"kind": "kv"}}}

    def run(self, tokens, pos, head_rows="last"):
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
        assert int(pos[0]) == st["n"], "rows must follow the live length (rewind bug)"
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        return {"logits": BIGRAM[tokens]}


class _St:
    n_ctx = 0


class CycleDrafter:
    """deterministic: drafts last+1, last+2, ... (mod V): a medium drafter for the bigram target"""

    def __init__(self):
        self.state, self.last = _St(), 0

    def reset(self, ids):
        self.last = ids[-1]

    def feed(self, taps):
        pass

    def push(self, toks):
        self.last = toks[-1]

    def propose(self, k):
        return [(self.last + 1 + i) % TV_ for i in range(k)]


@pytest.mark.parametrize("sp", [Sampling(temperature=1.0), Sampling(temperature=0.7, top_p=0.9)], ids=["t1.0", "t0.7_top_p0.9"])
def test_graph_spec_sampled_sequences_match_the_chain(sp, monkeypatch):
    from kyojin_core.spec import graph_spec as gsm
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")
    P = rj.target_probs(BIGRAM, sp)
    L3, prompt = 3, [0]
    exact = torch.zeros(TV_ ** L3)
    for a in range(TV_):
        for b in range(TV_):
            for c in range(TV_):
                exact[a * 16 + b * 4 + c] = P[prompt[-1], a] * P[a, b] * P[b, c]
    gs = gsm.GraphSpec(BigramEx(), CycleDrafter(), [], depth=3, graph=False)
    gs.min_rate = 0.0                                          # never cool down: every round drafts
    pk = make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=7))
    hist = torch.zeros(TV_ ** L3)
    for _ in range(2500):
        o = gs.generate(prompt, L3, pick=pk)
        assert len(o) == L3
        hist[o[0] * 16 + o[1] * 4 + o[2]] += 1
    assert gs.drafted > 0 and gs.acc > 0 and gs.replays == 0
    check_dist(hist, exact, f"graph_spec {sp}")


def test_graph_spec_greedy_unchanged_with_the_sampler_wired():
    from kyojin_core.spec import graph_spec as gsm
    ref = gsm.PlainDecode(BigramEx(), graph=False).generate([1], 12)
    assert gsm.GraphSpec(BigramEx(), CycleDrafter(), [], depth=3, graph=False).generate([1], 12) == ref


# ---------------------------------------------------------------- MLX engine sampled path (host rows, no mlx / no GPU: numpy logits)
class NpBigramStepper(StepperDefaults):
    """MlxEngine stepper whose logits are numpy rows BIGRAM[last token] (prefill / step return the [T, V] rows)"""

    def __init__(self):
        self.chunk, self.hist, self.n = 64, [], 0

    def snapshot(self):
        return (list(self.hist), self.n)

    def restore(self, snap):
        self.hist, self.n = list(snap[0]), snap[1]

    def _rows(self, ids):
        self.hist += list(ids)
        self.n += len(ids)
        return BIGRAM[torch.as_tensor(list(ids))].numpy()

    prefill = step = _rows


def test_mlx_engine_sampled_plain_path_matches_the_chain(monkeypatch):
    pytest.importorskip("mlx.core")                                   # the MLX engine needs the MLX runtime (it passed alone only after an MLX test)
    from kyojin_core.server.mlx_engine import MlxEngine
    st = NpBigramStepper()
    eng = MlxEngine(lambda: st, ctx=64, log=lambda *a: None, pick=lambda lg: int(lg[-1].argmax()))
    eng.start()
    try:
        assert eng.ready.wait(5) and eng.load_error is None
        sp = Sampling(temperature=1.0)
        P = rj.target_probs(BIGRAM, sp)
        exact = (P[1].unsqueeze(1) * P).reshape(-1)            # prompt [1]: P(a | 1) P(b | a)
        hist = torch.zeros(TV_ * TV_)
        for i in range(1500):
            h = eng.submit([1], max_new=2, sampling=Sampling(temperature=1.0, seed=i))
            toks = []
            while True:
                ev = h.events.get(timeout=10)
                if ev[0] == "tok":
                    toks.append(ev[1])
                else:
                    assert ev[0] == "done" and ev[1] == "length", ev
                    break
            hist[toks[0] * TV_ + toks[1]] += 1
        check_dist(hist, exact, "mlx engine sampled")
    finally:
        eng.stop()


def test_numpy_twin_has_the_torch_law():
    """spec/sampler.py (the MLX engine's torch-free path) gives the same probabilities as target_probs / make_pick"""
    from kyojin_core.spec import sampler as rn
    L = rows(12)
    for sp in SAMPLINGS.values():
        assert torch.allclose(torch.from_numpy(rn.target_probs(L.numpy(), sp)).float(), rj.target_probs(L, sp), atol=1e-5)
