"""MLX batch sessions + mixed prefill/decode step on mx.cpu with a toy graph run by the real Executor / SessionPool machinery (no pack, no GPU).
Graph: embed -> q/kv linears -> REAL attn_swa_pool (ring + pool state) -> add -> toy running-mean attention (second state kind) -> linear -> row_select -> lm_head.
Checks: N sessions stepped together == N solo runs (tokens exact, KL tiny); one prefill slice + k decode rows in ONE pass == the separate runs."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
from kyojin_core.backends import mlx_swa_pool as sp  # noqa: E402
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

V, D, H, HD, RD, W, RATIO = 24, 12, 2, 16, 4, 8, 8
A = dict(n_head=H, head_dim=HD, rope_dim=RD, window=W, ratio=RATIO, eps=1e-6, base=10000.0)
r = np.random.default_rng(5)
f = lambda *s, sc=1.0: mx.array((r.normal(size=s) * sc).astype(np.float32))
WT = {"emb": f(V, D), "wq": f(H * HD, D, sc=.3), "wkv": f(HD, D, sc=.3), "wo": f(D, H * HD, sc=.2), "w2": f(D, D, sc=.4), "head": f(V, D),
      "sinks": f(H), "ckv": f(HD, D, sc=.25), "cgate": f(HD, D, sc=.25), "cape": f(RATIO, HD), "cnorm": 1 + f(HD, sc=.1)}


class ToyBE(sp.MlxSwaPool):
    def embed(self, tok, *, norm_eps, table, norm=None):
        return table[tok]

    def linear(self, x, *, weight, bias=None):
        return x @ weight.T

    def add(self, a, b):
        return a + b

    def attn_gqa(self, x, *, state, **kw):                         # running mean over all earlier rows of the session
        cs = state["s"] + mx.cumsum(x, 0) if "s" in state else mx.cumsum(x, 0)
        n = (state["n"] if "n" in state else mx.array(0.0)) + mx.arange(1, x.shape[0] + 1, dtype=mx.float32)
        state["s"], state["n"] = cs[-1], n[-1]
        return cs / n[:, None]

    def row_select(self, x, rows):
        return x if rows == "all" else x[-1:]

    def lm_head(self, x, *, vocab, softcap, weight):
        return x @ weight.T


def graph(select=True):
    N = lambda i, b, ins, outs, p=None, w=None, st="": Node(i, b, tuple(ins), tuple(outs), p or {}, w or {}, st, {})
    nodes = [N("embed", "embed", ["tokens"], ["e"], {"norm_eps": 0.0}, {"table": "emb"}),
             N("q", "linear", ["e"], ["q"], {}, {"weight": "wq"}), N("kv", "linear", ["e"], ["kv"], {}, {"weight": "wkv"}),
             N("sw", "attn_swa_pool", ["q", "kv", "e", "pos"], ["a"], dict(A), {k: k for k in ("sinks", "ckv", "cgate", "cape", "cnorm")}, "kv0"),
             N("o", "linear", ["a"], ["ao"], {}, {"weight": "wo"}), N("r1", "add", ["e", "ao"], ["h1"]),
             N("m", "attn_gqa", ["h1"], ["h2"], {"n_head": 1, "n_kv": 1, "head_dim": D, "window": 0}, {}, "kv1"),
             N("l2", "linear", ["h2"], ["h3"], {}, {"weight": "w2"}), N("r2", "add", ["h1", "h3"], ["h4"])]
    ins = ("tokens", "pos", "head_rows")
    if select:
        nodes += [N("sel", "row_select", ["h4", "head_rows"], ["xr"]), N("head", "lm_head", ["xr"], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    else:
        nodes += [N("head", "lm_head", ["h4"], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    return Graph("toy", {"vocab_size": V}, ins, ("logits",), nodes, {"kv0": {"kind": "kv"}, "kv1": {"kind": "kv"}})


def pool(select=True, n=8, **kw):
    return SessionPool(graph(select), ToyBE(), lambda n_: WT[n_], lambda s, sp_: {}, max_ctx=256, max_sessions=n, chunk=kw.pop("chunk", 7), **kw, framework="mlx")


def kl(a, b):
    a, b = np.array(a, dtype=np.float64).reshape(-1), np.array(b, dtype=np.float64).reshape(-1)
    pa, pb = np.exp(a - a.max()), np.exp(b - b.max())
    pa, pb = pa / pa.sum(), pb / pb.sum()
    return float((pa * (np.log(pa) - np.log(pb))).sum())


def prompt(seed, n):
    return [int(t) for t in np.random.default_rng(seed).integers(0, V, n)]


PROMPTS = [prompt(1, 5), prompt(2, 19), prompt(3, 33), prompt(4, 12)]       # lengths below / above window and pool ratio, ragged
am = lambda l: int(mx.argmax(l).item())


@pytest.mark.parametrize("select", [True, False])
def test_batch_decode_equals_solo(select):
    n_new = 14
    solo = []
    for ids in PROMPTS:
        p = pool(select)
        s = p.open()
        t, lgs = [am(p.prefill(s, ids))], []
        for _ in range(n_new):
            l = p.decode_round({s: t[-1]})[s]
            lgs.append(np.array(l)); t.append(am(l))
        solo.append((t, lgs))
    p = pool(select)
    sids = [p.open() for _ in PROMPTS]
    toks = {s: [am(p.prefill(s, ids))] for s, ids in zip(sids, PROMPTS)}
    worst = 0.0
    for k in range(n_new):
        out = p.decode_batch({s: toks[s][-1] for s in sids})
        for i, s in enumerate(sids):
            worst = max(worst, kl(solo[i][1][k], out[s]))
            toks[s].append(am(out[s]))
    for i, s in enumerate(sids):
        assert toks[s] == solo[i][0], i                                   # greedy tokens identical
    assert worst < 1e-8, worst
    assert [p.sess[s]["pos"] for s in sids] == [len(x) + n_new for x in PROMPTS]


def test_generate_batched_equals_unbatched():
    a, b = pool(), pool()
    ia = {a.open(): ids for ids in PROMPTS}
    ib = {b.open(): ids for ids in PROMPTS}
    ra = a.generate(ia, 10, am, batched=True)
    rb = b.generate(ib, 10, am, batched=False)
    assert list(ra.values()) == list(rb.values())


@pytest.mark.parametrize("select", [True, False])
@pytest.mark.parametrize("k", [1, 3])
def test_mixed_step_equals_separate_runs(select, k):
    """k sessions decode while a joiner's 41-token prompt streams in 9-row slices, each slice in the SAME pass as the k decode rows"""
    join = prompt(9, 41)
    SL = 9
    ref, mix = pool(select), pool(select)
    out = []
    for p in (ref, mix):
        ds = [p.open() for _ in range(k)]
        nx = {s: am(p.prefill(s, PROMPTS[i])) for i, s in enumerate(ds)}
        out.append((ds, nx, p.open()))
    (rd, rn, rj), (md, mn, mj) = out
    assert rn == {a: b for a, b in zip(rd, mn.values())} or list(rn.values()) == list(mn.values())
    worst, off, steps = 0.0, 0, 0
    while off < len(join):
        part = join[off:off + SL]
        last = off + len(part) >= len(join)
        lr = ref.decode_round(rn)                                         # separate runs: one pass per decode session + one pass for the slice
        lj = ref.prefill(rj, part)
        lm = mix.step_mixed([(s, [mn[s]], True) for s in md] + [(mj, part, last)])
        assert set(lm) == set(md) | ({mj} if last else set())
        for a, b in zip(rd, md):
            worst = max(worst, kl(lr[a], lm[b]))
            assert am(lr[a]) == am(lm[b])
        if last:
            worst = max(worst, kl(lj, lm[mj]))
            assert am(lj) == am(lm[mj])
        rn = {s: am(lr[s]) for s in rd}
        mn = {s: am(lm[s]) for s in md}
        off += len(part); steps += 1
    assert steps == 5 and worst < 1e-8, (steps, worst)
    # the joiner now decodes in the batch with the others: still equal to the reference session
    for _ in range(6):
        tj_r, tj_m = am(ref.sess[rj]["logits"]), am(mix.sess[mj]["logits"])
        assert tj_r == tj_m
        lr = ref.decode_round({**rn, rj: tj_r})
        lm = mix.decode_batch({**mn, mj: tj_m})
        for a, b in zip(rd + [rj], md + [mj]):
            assert kl(lr[a], lm[b]) < 1e-8
        rn = {s: am(lr[s]) for s in rd}
        mn = {s: am(lm[s]) for s in md}


def test_mixed_two_prefill_slices_and_no_want():
    """a slice that does not end the prompt returns no logits; two slices of different sessions in one pass keep each session's state apart"""
    p, q = pool(), pool()
    a, b = p.open(), p.open()
    x, y = prompt(11, 20), prompt(12, 17)
    o = p.step_mixed([(a, x[:10], False), (b, y[:6], False)])
    assert o == {}
    o = p.step_mixed([(a, x[10:], True), (b, y[6:], True)])
    qa, qb = q.open(), q.open()
    assert kl(o[a], q.prefill(qa, x)) < 1e-8 and kl(o[b], q.prefill(qb, y)) < 1e-8
    assert p.sess[a]["pos"] == 20 and p.sess[b]["pos"] == 17


def test_guards():
    p = SessionPool(graph(), ToyBE(), lambda n_: WT[n_], lambda s, sp_: {}, max_ctx=16, max_sessions=2, framework="mlx")
    a = p.open()
    with pytest.raises(ValueError):
        p.step_mixed([(a, list(range(17)), True)])
    with pytest.raises(ValueError):
        p.step_mixed([(a, [V], True)])                                    # token id out of vocab
    assert p.sess[a]["pos"] == 0
    p.open()
    with pytest.raises(RuntimeError):
        p.open()
