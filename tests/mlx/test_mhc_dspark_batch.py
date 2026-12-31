# SPDX-License-Identifier: MIT
"""spec/heads/mhc_dspark on Metal: one pass over N sessions drafts exactly what N passes of one session draft (tokens and confidences), on trellis
linears planned row-invariant (engine/exl3_route.row_invariant)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_exl3 import Exl3MlxLinear  # noqa: E402
from kyojin_core.engine.exl3_route import row_invariant  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec.sampler import make_pick  # noqa: E402
from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead  # noqa: E402

H, V, HC, NH, HD, W, BLOCK, NE, QA, R = 256, 512, 4, 4, 128, 16, 5, 4, 128, 128
CFG = dict(hidden_size=H, dspark_block_size=BLOCK, dspark_noise_token_id=1, sliding_window=W, hc_mult=HC, num_attention_heads=NH, head_dim=HD,
           qk_rope_head_dim=16, o_groups=2, vocab_size=V, dspark_n_routed_experts=NE, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[1, 2])


@pytest.fixture(autouse=True)
def _on_the_gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)


def _linear(rng, out, kin, K=4):
    """a trellis linear [kin] -> [out], as a pack binds it"""
    kt, nt = kin // 16, out // 16
    parts = dict(trellis=rng.integers(0, 2 ** 16, size=(kt, nt, 16 * K), dtype=np.uint16).view(np.int16),
                 suh=(rng.choice([-1.0, 1.0], kin) * 0.02).astype(np.float16), svh=(rng.choice([-1.0, 1.0], out) * 0.02).astype(np.float16))
    return Exl3MlxLinear(parts, out, kin)


@pytest.mark.parametrize("kin, out", [(256, 512), (512, 128)])
@pytest.mark.parametrize("fq8", [False, True])
def test_a_row_keeps_its_bits_whatever_the_launch_holds(kin, out, fq8):
    rng = np.random.default_rng(kin + out)
    f = _linear(rng, out, kin)
    assert f.inner.row_invariant_ok()
    x = mx.array(rng.standard_normal((20, kin)).astype(np.float16))
    with row_invariant():
        alone = np.concatenate([np.array(f.inner(x[a:a + 5], fq8=fq8)) for a in range(0, 20, 5)])
        for rows in (10, 15, 20):
            np.testing.assert_array_equal(np.array(f.inner(x[:rows], fq8=fq8)), alone[:rows])


def _head(seed=0):
    rng = np.random.default_rng(seed)
    r = lambda *s: mx.array((rng.normal(size=s) * 0.2).astype(np.float32))
    n = lambda k: mx.array((1 + 0.1 * rng.normal(size=k) * 0.2).astype(np.float32))
    w = {"embed.weight": r(V, H), "head.weight": _linear(rng, V, H), "mtp.0.main_proj.weight": _linear(rng, H, 2 * H), "mtp.0.main_norm.weight": n(H),
         "mtp.1.norm.weight": n(H), "mtp.1.markov_head.embed.weight": r(V, R), "mtp.1.markov_head.head.weight": r(V, R),
         "mtp.1.confidence_head.proj.weight": r(1, H + R)}
    for s in range(2):
        p = f"mtp.{s}."
        for a in ("attn", "ffn"):
            w.update({p + f"{a}_norm.weight": n(H), p + f"hc.{a}.fn": r(2 * HC + HC * HC, HC * H),
                      p + f"hc.{a}.base": r(2 * HC + HC * HC), p + f"hc.{a}.scale": mx.ones(3)})
        oa = r(R, NH // 2 * HD)
        w.update({p + "attn.sinks": r(NH), p + "attn.q_a.weight": _linear(rng, QA, H), p + "attn.q_a_norm.weight": n(QA),
                  p + "attn.q_b.weight": _linear(rng, NH * HD, QA), p + "attn.kv.weight": _linear(rng, HD, H), p + "attn.kv_a_norm.weight": n(HD),
                  p + "attn.o_a.weight": lambda x, m=oa: x.astype(m.dtype) @ m.T, p + "attn.o_b.weight": _linear(rng, H, 2 * R),
                  p + "moe.router.weight": r(NE, H), p + "moe.router.bias": r(NE), p + "moe.experts.gate.weight": r(NE, 32, H),
                  p + "moe.experts.up.weight": r(NE, 32, H), p + "moe.experts.down.weight": r(NE, H, 32), p + "moe.shared.gate.weight": r(32, H),
                  p + "moe.shared.up.weight": r(32, H), p + "moe.shared.down.weight": r(H, 32)})

    class Source(dict):
        def __call__(self, name):
            return self[name]
    return MhcDsparkHead("mlx", CFG, MLXBackend(), Source(w), conf_threshold=0.0)


def test_one_pass_over_n_sessions_drafts_what_each_session_drafts_alone():
    head = _head()
    assert head.row_invariant and head.draft_conf_many is not None
    rng = np.random.default_rng(1)
    sts = []
    for rows in (3, 9, 20, 16, 5, 12, 7, 33, 4, 18):
        st = head.new_state()
        head.observe(st, mx.array((rng.normal(size=(rows, 2 * H)) * 0.3).astype(np.float16)))
        sts.append(st)
    for trial in range(3):
        anchors = [int(t) for t in rng.integers(0, V, len(sts))]
        alone = [head.draft_conf(st, a, st.n_ctx) for st, a in zip(sts, anchors)]
        for N in (2, 3, 4, 5, 8, len(sts)):
            toks, conf = head.draft_conf_many(sts[:N], anchors[:N], [st.n_ctx for st in sts[:N]], BLOCK)
            assert toks == [t for t, _ in alone[:N]] and conf == [c for _, c in alone[:N]], (trial, N)
    toks, conf = head.draft_conf_many(sts[:2], anchors[:2], [sts[0].n_ctx, sts[1].n_ctx + 1], 3)
    assert len(toks[0]) == 3 and toks[1] == [] and conf[1] == []      # a session out of step drafts nothing


def test_the_switch_and_plain_weights_keep_one_pass_a_session(monkeypatch):
    monkeypatch.setenv("KYOJIN_DSPARK_BATCH", "0")
    head = _head()
    assert not head.row_invariant and head.draft_conf_many is None


def _sampled(seed):
    """a sampled request on this GPU: its rows are drawn by the Gumbel kernel over its key stream (replayable here)"""
    pk = make_pick(Sampling(temperature=1.0))
    pk.krng = np.random.default_rng(seed)
    pk.__dict__["gumbel"] = True
    return pk


def test_ranked_and_greedy_sessions_share_a_pass_and_each_drafts_as_alone():
    head = _head()
    rng = np.random.default_rng(2)
    sts = []
    for rows in (3, 9, 20, 16, 5, 12, 7, 33):
        st = head.new_state()
        head.observe(st, mx.array((rng.normal(size=(rows, 2 * H)) * 0.3).astype(np.float16)))
        sts.append(st)
    anchors, poss = [int(t) for t in rng.integers(0, V, len(sts))], [st.n_ctx for st in sts]
    plain = [head.draft_conf(st, a, st.n_ctx) for st, a in zip(sts, anchors)]
    picks = [None if i % 3 == 0 else _sampled(i) for i in range(len(sts))]        # one stream a request: its keys stay until a token is drawn

    def pass_of(who, ranks):
        head.rank_with(*ranks)
        try:
            toks, conf = head.draft_conf_many([sts[i] for i in who], [anchors[i] for i in who], [poss[i] for i in who], BLOCK)
            return toks, conf, [head.shown(j) for j in range(len(who))]
        finally:
            head.rank_with()

    alone = [pass_of([i], [picks[i]]) for i in range(len(sts))]
    moved = 0
    for N in (2, 4, 5, 8):
        toks, conf, shown = pass_of(list(range(N)), picks[:N])
        for i in range(N):
            assert toks[i] == alone[i][0][0], (N, i)
            np.testing.assert_allclose(conf[i], alone[i][1][0], rtol=1e-5)
            if picks[i] is None:                                           # a greedy lane keeps the head's draft and confidences, bit for bit
                assert (toks[i], conf[i]) == plain[i] and shown[i] is None
            else:
                ids, aux = shown[i]
                assert ids.shape == (BLOCK, head.candidates) and aux.shape == (BLOCK, head.candidates * (head.candidates + 1))
                moved += toks[i] != plain[i][0]
    assert moved
    head.trust.ab = np.array([1.0, 0.0])                                   # no weight on the noise: the table walks the head's own greedy chain
    toks, _, _ = pass_of(list(range(8)), [_sampled(50 + i) for i in range(8)])
    assert toks == [t for t, _ in plain]
