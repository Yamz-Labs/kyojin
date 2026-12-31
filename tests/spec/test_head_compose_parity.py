"""The draft / spec head bodies of spec/head_ops run on both OpTables: the same tiny random weights give the same drafts on MLX and torch
(block drafter in both pack formats: candidate selector + grouped convs, Markov bias; rnn_hidden block drafter's token chain)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402
from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from tests.mlx import test_mlx_block_drafter as MP  # noqa: E402
from tests.spec import test_dspark_rnn_gqa as RG  # noqa: E402
from tests.spec import test_torch_block_drafter as TP  # noqa: E402

SLOTS = [(23, 4), (7, 9), (40, 2)]                                    # (context rows, anchor): inside and past the sliding window


@pytest.fixture(autouse=True)
def _cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


@pytest.mark.parametrize("fmt", ["dflash", "speculators"])
def test_block_drafter_same_logits_and_drafts(tmp_path, monkeypatch, fmt):
    if fmt == "dflash":
        table, out = MP._dflash_pack(tmp_path, window=12)
    else:
        MP._speculators_pack(tmp_path, window=12)
        table, out = mx.zeros((MP.V, MP.D)), mx.zeros((MP.V, MP.D))
    g, be, W = MP._target(table, out)
    a = BlockDraftHead("mlx", str(tmp_path), g, be, W, cap=256, log=lambda *x: None)
    g, be, W = TP._target(np.array(table), np.array(out))
    b = TP.BlockDraftHead("torch", str(tmp_path), g, be, W, cap=256, dev="cpu", log=lambda *x: None)
    sa, sb = [], []
    for n, (rows, _) in enumerate(SLOTS):
        taps = np.random.default_rng(n).standard_normal((rows, 2 * MP.D)).astype(np.float32)
        sa.append(a.new_state())
        sb.append(b.new_state())
        a.observe(sa[n], mx.array(taps), 0)
        b.observe(sb[n], torch.from_numpy(taps), 0)
    anchors, poss = [s[1] for s in SLOTS], [s[0] for s in SLOTS]
    for n in range(len(SLOTS)):
        la = a.block_logits(sa[n], anchors[n], poss[n])[0]
        lb = b.block_logits(sb[n], anchors[n], poss[n])[0]
        np.testing.assert_allclose(np.array(la), lb.numpy(), atol=2e-3, rtol=2e-3)
    ta, pa = a.draft_conf_many(sa, anchors, poss, a.max_draft)
    tb, pb = b.draft_conf_many(sb, anchors, poss, b.max_draft)
    assert ta == tb and all(len(t) == a.max_draft for t in ta)
    np.testing.assert_allclose(np.array(pa), np.array(pb), atol=2e-3)
    assert a.draft_conf(sa[1], anchors[1], poss[1], 3)[0] == b.draft_conf(sb[1], anchors[1], poss[1], 3)[0] == ta[1][:3]


@pytest.mark.parametrize("kind", ["mlx", "torch"])
@pytest.mark.parametrize("embed, head, scale", [({"scale": 8.0}, {}, 8.0), ({"embed_norm": True, "norm_eps": 1e-5}, {}, 1.0),
                                                ({}, {"softcap": 0.5, "mult": 0.25}, 1.0)])
def test_target_embedding_and_head_are_read_raw(tmp_path, kind, embed, head, scale):
    """a drafter without its own embedding / lm_head reads the target's table with its scale, not the weightless norm of the target's forward,
    and the head's logits without softcap / output multiplier: the same logits as over the plain matrices"""
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.torch_ref import TorchRef
    table, out = MP._dflash_pack(tmp_path, window=12)
    taps = np.random.default_rng(0).standard_normal((9, 2 * MP.D)).astype(np.float32)
    arr, mod, be = (mx.array, MP, MLXBackend()) if kind == "mlx" else (torch.from_numpy, TP, TorchRef("cpu"))
    got = []
    for real in (True, False):
        g, fake, W = mod._target(*(m if kind == "mlx" else np.array(m) for m in (table if real else table * scale, out)))
        if real:
            nodes = {n.block: n for n in g.nodes}
            nodes["embed"].params = {"norm_eps": 0.0, **embed}
            nodes["lm_head"].params = {"vocab": MP.V, "softcap": 0.0, **head}
        h = BlockDraftHead(kind, str(tmp_path), g, be if real else fake, W, cap=256, dev=None if kind == "mlx" else "cpu", log=lambda *x: None)
        st = h.new_state()
        h.observe(st, arr(taps), 0)
        got.append((np.array(h.block_logits(st, 4, 9)[0]), h.draft_conf(st, 4, 9, h.max_draft)[0]))
    np.testing.assert_allclose(got[0][0], got[1][0], atol=2e-2, rtol=2e-2)          # the backend's residual stream may be bf16
    assert got[0][1] == got[1][1]


def _mlx_rnn(t):
    """the MLX rnn head over the torch toy head's weights"""
    def m(x):
        return mx.array(x.float().numpy()).astype(mx.bfloat16 if x.dtype == torch.bfloat16 else mx.float32)

    h = object.__new__(DsparkRnnHead)
    h.OPS, h.dev = "mlx", None
    h.H, h.L, h.NH, h.NKV, h.HD, h.ff, h.eps, h.theta = t.H, t.L, t.NH, t.NKV, t.HD, t.ff, t.eps, t.theta
    h.window, h.block, h.rank, h.n_taps, h.vocab, h.scale, h.cap = t.window, t.block, t.rank, t.n_taps, t.vocab, t.scale, 64
    h.kv_dtype, h.target_eps, h.embed_norm = mx.bfloat16, 1e-6, None
    h.embed_w = m(t._embed(torch.arange(t.vocab)))
    h.head_w = m(t._head_raw(torch.eye(t.H)).T)
    h.head_q = h.M_q = None
    for name in ("wts", "mask_embed", "norm_w", "mnorm", "w1", "wj", "bj", "M", "c0"):
        setattr(h, name, m(getattr(t, name)))
    h.layers = [{k: v if k == "local" else m(v) for k, v in y.items()} for y in t.layers]
    h._traced = {}
    return h


@pytest.mark.parametrize("nh,nkv,n_ctx", [(4, 2, 3), (4, 2, 20), (4, 4, 41)])
def test_rnn_head_same_drafts(nh, nkv, n_ctx):
    t = RG._head(nh, nkv, seed=n_ctx)
    d = RG._drafter(t, n_ctx)
    a = _mlx_rnn(t)
    st = a.new_state()
    a.observe(st, mx.array(torch.randn(n_ctx, 2 * RG.H, generator=torch.Generator().manual_seed(1)).numpy()), 0)
    want = d.propose(RG.BLOCK - 1)
    assert a.draft(st, d.ids[-1], len(d.ids) - 1, RG.BLOCK - 1) == want and len(want) == RG.BLOCK - 1


def test_draft_chain_steps_between_drafts_only():
    seen = []
    assert HO.draft_chain(lambda y: y * 10, lambda d, y, j: seen.append((d, y, j)) or y + 1, 1, 3) == [10, 20, 30]
    assert seen == [(10, 1, 0), (20, 2, 1)] and HO.draft_chain(None, None, 0, 0) == []


def test_df2p_pack_same_drafts(tmp_path):
    """one DF2P pack on DFlash2BlockHead, both frameworks, numerics in fp32 (bf16 activations round 0.16 away from fp32 on this pack)"""
    from kyojin_core.spec.heads.df2p_head import DFlash2BlockHead
    from tests.spec.test_dflash2 import _build_pack

    pack, table, _ = _build_pack(tmp_path / "tiny.pack", quant="q8_0")
    out = np.random.default_rng(9).normal(0, 0.1, size=table.shape).astype(np.float32)
    taps = np.random.default_rng(1).standard_normal((12, 5 * 64)).astype(np.float32) * 0.1
    try:
        got = []
        for kind in ("mlx", "torch"):
            h = DFlash2BlockHead(pack, table, out, kind=kind, dtype="float32", device="cpu" if kind == "torch" else None, cap=256)
            st = h.new_state()
            h.observe(st, taps)
            lg = h.block_logits(st, 3, 12)[0]
            got.append((np.array(lg), h.draft_conf(st, 3, 12, h.max_draft)[0]))
        np.testing.assert_allclose(got[0][0], got[1][0], atol=1e-4, rtol=1e-4)
        assert got[0][1] == got[1][1] and len(got[0][1]) == h.max_draft
    finally:
        pack.close()


def test_df2p_batched_pass_equals_one_slot_at_a_time(tmp_path):
    from kyojin_core.spec.heads.df2p_head import DFlash2BlockHead
    from tests.spec.test_dflash2 import _build_pack

    pack, table, _ = _build_pack(tmp_path / "tiny.pack", quant="q8_0")
    out = np.random.default_rng(9).normal(0, 0.1, size=table.shape).astype(np.float32)
    try:
        for kind in ("mlx", "torch"):
            h = DFlash2BlockHead(pack, table, out, kind=kind, dtype="float32", device="cpu" if kind == "torch" else None, cap=256)
            sts = [h.new_state() for _ in SLOTS]
            for n, (rows, _) in enumerate(SLOTS):
                h.observe(sts[n], np.random.default_rng(n).standard_normal((rows, 5 * 64)).astype(np.float32) * 0.1)
            toks, ps = h.draft_conf_many(sts, [s[1] for s in SLOTS], [s[0] for s in SLOTS], h.max_draft)
            for n, (rows, anchor) in enumerate(SLOTS):
                t, p = h.draft_conf(sts[n], anchor, rows, h.max_draft)
                assert t == toks[n]
                np.testing.assert_allclose(p, ps[n], atol=1e-5)
    finally:
        pack.close()


def test_one_catalogue_binds_a_directory_pack_on_both(tmp_path):
    from kyojin_core.spec.heads import pack_heads as PH
    table, out = MP._dflash_pack(tmp_path, window=12)
    taps = np.random.default_rng(3).standard_normal((9, 2 * MP.D)).astype(np.float32)
    got = []
    for kind, target, arr in (("mlx", MP._target(table, out), mx.array), ("torch", TP._target(np.array(table), np.array(out)), torch.from_numpy)):
        g, be, W = target
        logs = []
        b = PH.external_head(PH.Target(kind, g, be, W, cap=256), [str(tmp_path / "absent"), str(tmp_path)], log=logs.append)
        assert any("bind failed" in m for m in logs)                      # the first source is logged, the next one binds
        d = b.new()
        d.reset(list(range(10)))
        d.feed(arr(taps))
        got.append((b.taps, b.depth, b.window, d.propose(3)))
    assert got[0] == got[1] and len(got[0][3]) == 3
