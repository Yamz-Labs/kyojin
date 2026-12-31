"""2nd-family proof for MLX batch sessions: tiny Qwen3 (dense GQA) and Qwen3-MoE graphs from the core builder, real MLXBackend, mx.cpu, random fp32 weights.
N ragged sessions stepped together == N solo runs; one prefill slice + k decode rows in ONE pass == the separate runs (tokens exact, KL < 1e-6)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import qwen_tiny as Q  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402

FAM = [False, True]
ID = lambda moe: "qwen3moe" if moe else "qwen3"


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """these tests pin the batch/row-count LOGIC on fp32 toy weights at fp32 tolerances: the 16-bit default residual stream (V1 numerics, 4df15fcc1) has an
    fp16 rounding floor between a gemv and a gemm that is not what they check"""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


def pool(moe, n=8, chunk=7):
    g, be, w, ns = Q.make(moe)
    return SessionPool(g, be, w, ns, max_ctx=256, max_sessions=n, chunk=chunk, framework="mlx")


def kl(a, b):
    a, b = np.array(a, dtype=np.float64).reshape(-1), np.array(b, dtype=np.float64).reshape(-1)
    pa, pb = np.exp(a - a.max()), np.exp(b - b.max())
    pa, pb = pa / pa.sum(), pb / pb.sum()
    return float((pa * (np.log(pa) - np.log(pb))).sum())


prompt = lambda seed, n: [int(t) for t in np.random.default_rng(seed).integers(0, Q.V, n)]
PROMPTS = [prompt(1, 5), prompt(2, 19), prompt(3, 33), prompt(4, 12)]
am = lambda l: int(mx.argmax(l).item())


@pytest.mark.parametrize("moe", FAM, ids=ID)
def test_batch_decode_equals_solo(moe):
    n_new, solo = 12, []
    for ids in PROMPTS:
        p = pool(moe)
        s = p.open()
        t, lgs = [am(p.prefill(s, ids))], []
        for _ in range(n_new):
            l = p.decode_round({s: t[-1]})[s]
            lgs.append(np.array(l)); t.append(am(l))
        solo.append((t, lgs))
    p = pool(moe)
    sids = [p.open() for _ in PROMPTS]
    toks = {s: [am(p.prefill(s, ids))] for s, ids in zip(sids, PROMPTS)}
    worst = 0.0
    for k in range(n_new):
        out = p.decode_batch({s: toks[s][-1] for s in sids})
        for i, s in enumerate(sids):
            worst = max(worst, kl(solo[i][1][k], out[s]))
            toks[s].append(am(out[s]))
    for i, s in enumerate(sids):
        assert toks[s] == solo[i][0], i
    assert worst < 1e-6, worst
    assert [p.sess[s]["pos"] for s in sids] == [len(x) + n_new for x in PROMPTS]


@pytest.mark.parametrize("moe", FAM, ids=ID)
@pytest.mark.parametrize("k", [1, 3])
def test_mixed_step_equals_separate_runs(moe, k):
    join, SL = prompt(9, 41), 9
    ref, mix = pool(moe), pool(moe)
    out = []
    for p in (ref, mix):
        ds = [p.open() for _ in range(k)]
        nx = {s: am(p.prefill(s, PROMPTS[i])) for i, s in enumerate(ds)}
        out.append((ds, nx, p.open()))
    (rd, rn, rj), (md, mn, mj) = out
    worst, off, steps = 0.0, 0, 0
    while off < len(join):
        part = join[off:off + SL]
        last = off + len(part) >= len(join)
        lr = ref.decode_round(rn)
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
    assert steps == 5 and worst < 1e-6, (steps, worst)
    for _ in range(5):                                                       # the joiner now decodes in the batch
        tj_r, tj_m = am(ref.sess[rj]["logits"]), am(mix.sess[mj]["logits"])
        assert tj_r == tj_m
        lr = ref.decode_round({**rn, rj: tj_r})
        lm = mix.decode_batch({**mn, mj: tj_m})
        for a, b in zip(rd + [rj], md + [mj]):
            assert kl(lr[a], lm[b]) < 1e-6
        rn = {s: am(lr[s]) for s in rd}
        mn = {s: am(lm[s]) for s in md}


@pytest.mark.parametrize("moe", FAM, ids=ID)
def test_two_slices_no_want(moe):
    p, q = pool(moe), pool(moe)
    a, b = p.open(), p.open()
    x, y = prompt(11, 20), prompt(12, 17)
    assert p.step_mixed([(a, x[:10], False), (b, y[:6], False)]) == {}
    o = p.step_mixed([(a, x[10:], True), (b, y[6:], True)])
    qa, qb = q.open(), q.open()
    assert kl(o[a], q.prefill(qa, x)) < 1e-6 and kl(o[b], q.prefill(qb, y)) < 1e-6
