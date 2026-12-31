"""Block (DFlash-family) drafter on torch (spec/heads/block_drafter + spec/block_draft): tiny numpy packs (tests/spec/block_pack.py).
  parity    == the MLX block drafter on the same bytes (fixture tests/fixtures/block_drafter_mlx_ref.npz, tools/gen_block_drafter_fixture.py):
            block logits and drafted tokens after every feed round, both formats; on CPU and, when present, on CUDA
  window    a sliding layer reads exactly the last W - 1 context rows
  chunking  one feed of N rows == the same rows fed in pieces (ring writes at pos % R)
  conf      propose_conf(1) + extend_conf(rest) == draft(block)
  markov    speculators format: tokens follow argmax(logits[r] + W2 W1[prev]) from the anchor, own embedding / lm_head
  reuse     reuse_prefix keeps the context before `cached` and drafts as a fresh feed of that prefix
  binder    KYOJIN_DRAFT_DIR binds the external pack first and adds its taps to the graph outputs"""
import dataclasses
import os
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from tests.spec import block_pack as BP  # noqa: E402
from kyojin_core.spec import block_draft as BD  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.heads.block_drafter import BlockDraftHead, load_draft_dir  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "block_drafter_mlx_ref.npz"
DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _target(table, head, dev="cpu"):
    T, H = torch.tensor(table, device=dev), torch.tensor(head, device=dev)
    g = types.SimpleNamespace(nodes=[types.SimpleNamespace(block="embed", weights={"table": "T"}, params={}, outs=("x0",)),
                                     *[types.SimpleNamespace(block="layer", weights={}, params={}, outs=(f"l{i}.out",)) for i in range(5)],
                                     types.SimpleNamespace(block="lm_head", weights={"weight": "H"}, params={}, outs=("logits",))])
    be = types.SimpleNamespace(embed=lambda ids, table, **_: table[ids], lm_head=lambda h, weight, **_: h.float() @ weight.T)
    return g, be, {"T": T, "H": H}.__getitem__


def _head(path, name, dev="cpu", window=None):
    mk, w, _ = BP.SCENARIOS[name]
    tw = mk(path, w if window is None else window)
    table, head = tw if tw is not None else (np.zeros((BP.V, BP.D), np.float32), np.zeros((BP.V, BP.D), np.float32))
    g, be, W = _target(table, head, dev)
    return BlockDraftHead("torch", str(path), g, be, W, cap=256, dev=dev, log=lambda *a: None)


def _ctx(rows, dev="cpu"):
    return torch.tensor(rows, device=dev)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_parity_vs_mlx_fixture(tmp_path, name, dev):
    if not FIX.exists():
        pytest.skip("no MLX fixture (tools/gen_block_drafter_fixture.py on a Mac)")
    ref = np.load(FIX)
    h = _head(tmp_path, name, dev)
    st, n = h.new_state(), 0
    for k, (ctx, anchor) in enumerate(BP.contexts(name)):
        h.observe(st, _ctx(ctx, dev), n)
        n += ctx.shape[0]
        lg, _ = h.block_logits(st, anchor, n)
        np.testing.assert_allclose(lg.cpu().numpy(), ref[f"logits_{name}_{k}"], atol=2e-4, rtol=2e-4)
        assert h.draft(st, anchor, n, h.max_draft) == ref[f"toks_{name}_{k}"].tolist()


def test_sliding_window_reads_last_w_minus_1_rows(tmp_path):
    h = _head(tmp_path, "dflash")
    ctx = np.random.default_rng(3).standard_normal((30, 2 * BP.D)).astype(np.float32)

    def lg(edit):
        c = ctx.copy()
        if edit is not None:
            c[edit] += 3.0
        st = h.new_state()
        h.observe(st, _ctx(c), 0)
        return h.block_logits(st, 5, 30)[0].numpy()

    assert [ly.window is None for ly in h.layers] == [False, True, False]
    assert not np.array_equal(lg(None), lg(18)), "the full-attention layer sees every row"
    h.layers[1].window, h.layers[1].R = 12, 11                               # every layer sliding: an out-of-window row then changes nothing
    base = lg(None)                                                           # (lg builds a fresh state: new_state reads ly.R)
    assert np.array_equal(base, lg(18)) and not np.allclose(base, lg(19))


@pytest.mark.parametrize("chunks", [(5, 1, 13, 8), (1,) * 27, (26, 1), (2, 25)])
def test_chunked_feed_equals_one_feed(tmp_path, chunks):
    """feeding the context in pieces writes the same ring rows at the same positions as one feed. The rows are equal up to fp32 GEMM noise:
    a BLAS may round a 1-row product differently from a 27-row one (Accelerate vs MKL / oneDNN), ~1e-7 relative on the K / V rows, which the
    block's layers amplify to ~1e-5 on logits of magnitude ~6 (the old 1e-5 logit bound passed or failed with the host BLAS). A wrong position
    or slot changes the rope / the ring: O(1)"""
    h = _head(tmp_path, "dflash")
    ctx = _ctx(np.random.default_rng(4).standard_normal((27, 2 * BP.D)).astype(np.float32))
    a = h.new_state()
    h.observe(a, ctx, 0)
    b = h.new_state()
    p = 0
    for n in chunks:
        h.observe(b, ctx[p:p + n], p)
        p += n
    assert a.n_ctx == b.n_ctx == 27
    for i in range(len(a.k)):
        assert torch.equal(a.p[i], b.p[i])                              # the same slots hold the same positions
        np.testing.assert_allclose(a.k[i].float().numpy(), b.k[i].float().numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(a.v[i].float().numpy(), b.v[i].float().numpy(), atol=1e-5, rtol=1e-5)
    la, lb = h.block_logits(a, 9, 27)[0], h.block_logits(b, 9, 27)[0]
    np.testing.assert_allclose(la.numpy(), lb.numpy(), atol=2e-4, rtol=1e-4)
    assert torch.equal(la.argmax(-1), lb.argmax(-1))


def test_conf_then_extend_equals_one_block(tmp_path):
    h = _head(tmp_path, "dflash")
    d = ContextDrafter(h)
    d.reset([3, 4, 5, 6])
    d.feed(_ctx(np.random.default_rng(5).standard_normal((3, 2 * BP.D)).astype(np.float32)), 0)
    full = h.draft(d.state, 6, 3, 5)
    t1, p1 = d.propose_conf(1)
    t2, p2 = d.extend_conf(10)
    assert t1 + t2 == full and len(p1 + p2) == 5 and all(0.0 < p <= 1.0 for p in p1 + p2)
    assert d.extend_conf(2) == ([], []) and d.propose(3) == full[:3]
    assert d.stats["calls"] == 2


def test_speculators_markov_chain_and_own_head(tmp_path):
    h = _head(tmp_path, "speculators")
    assert h.kind == "markov" and h.taps == ("l1.out", "l3.out") and h.sfa and h.max_draft == 5
    st = h.new_state()
    h.observe(st, _ctx(np.random.default_rng(6).standard_normal((9, 2 * BP.D)).astype(np.float32)), 0)
    lg = h.block_logits(st, 17, 9)[0].numpy()
    w1, w2 = h.mk_w1.numpy(), h.mk_w2.numpy()
    prev, want = 17, []
    for r in range(lg.shape[0]):
        prev = int(np.argmax(lg[r] + w2 @ w1[prev]))
        want.append(prev)
    assert h.draft(st, 17, 9, 5) == want


def test_reuse_prefix_equals_fresh_feed(tmp_path):
    h = _head(tmp_path, "dflash")
    ctx = _ctx(np.random.default_rng(8).standard_normal((10, 2 * BP.D)).astype(np.float32))
    ids = list(range(20, 30))
    d = ContextDrafter(h)
    d.reset(ids)
    d.feed(ctx, 0)
    assert d.reuse_prefix(ids[:6] + [99, 98], 6) and d.state.n_ctx == 6
    fresh = h.new_state()
    h.observe(fresh, ctx[:6], 0)
    np.testing.assert_allclose(h.block_logits(d.state, 7, 6)[0].numpy(), h.block_logits(fresh, 7, 6)[0].numpy(), atol=1e-4)   # emptied slots: sum order only
    assert h.draft(d.state, 7, 6, 5) == h.draft(fresh, 7, 6, 5)
    assert not d.reuse_prefix([1, 2, 3], 3)                                  # another prompt: no reuse


def test_binder_prefers_external_pack(tmp_path, monkeypatch):
    from kyojin_core.spec import binder
    table, head = BP.dflash_pack(tmp_path, 12)
    g, be, W = _target(table, head)
    graph = dataclasses.make_dataclass("G", [("nodes", list), ("outputs", tuple)])(g.nodes, ("logits",))
    pack = types.SimpleNamespace(graph=graph, backend=be, weights=W)
    monkeypatch.setenv("KYOJIN_DRAFT_DIR", str(tmp_path))
    r = binder.bind_pool_head(pack, {}, log=lambda *a: None)
    assert r is not None and r[1] == ["l1.out", "l3.out"]
    assert pack.graph.outputs == ("logits", "l1.out", "l3.out")
    d = r[0]()
    assert isinstance(d, ContextDrafter) and d.needs_taps and d.depth == BD.depth(d.head.desc)
    monkeypatch.setenv("KYOJIN_DRAFT_DIR", str(tmp_path / "missing"))
    pack.graph = graph
    assert binder.bind_pool_head(pack, {}, log=lambda *a: None) is None      # nothing binds: the pack's own (none here) / plain decode


def test_stream_target_taps_the_next_sites_hidden_width_mix():
    """a hyper-connection target (expand_streams): the tap of layer i is the first hc_gated_mix of l{i}.out (the next layer's attention
    input, [T, D]), not the [T, hc, D] stream; a plain target keeps l{i}.out; a stream graph with no known mix refuses"""
    from kyojin_core.graph.spec import Graph, Node
    from kyojin_core.spec.heads.block_drafter import tap_names

    def g(nodes):
        return Graph("t", {}, ("tokens",), ("logits",), nodes, {})
    desc = {"ids": [0, 1], "shift": 0}
    plain = [Node("l0", "add", ("x",), ("l0.out",)), Node("l1", "add", ("l0.out",), ("l1.out",))]
    assert tap_names(desc, g(plain)) == ("l0.out", "l1.out")
    st = [Node("streams", "expand_streams", ("e",), ("x0",)),
          Node("l0", "hc_residual", ("x0",), ("l0.out",)),
          Node("l1.hca", "hc_gated_mix", ("l0.out",), ("l1.xa", "l1.ia")),
          Node("l1", "hc_residual", ("l1.xa",), ("l1.out",)),
          Node("hc_final", "hc_gated_mix", ("l1.out",), ("hn",))]
    assert tap_names(desc, g(st)) == ("l1.xa", "hn")
    with pytest.raises(KeyError):
        tap_names(desc, g(st[:2] + [Node("l1", "hc_residual", ("l0.out",), ("l1.out",))]))


def test_gguf_drafter_equals_the_directory_pack(tmp_path):
    """the same drafter stored as one .gguf file: same description, same block logits, same drafts"""
    d = tmp_path / "d"
    d.mkdir()
    g, be, W = _target(*BP.dflash_pack(d, 12))
    f = tmp_path / "d.gguf"
    BP.dflash_gguf(d, f)
    raw = {k: v.bfloat16() for k, v in load_draft_dir(get_ops("torch"), str(d), "cpu").items()}          # published packs store bf16
    kw = dict(cap=256, dev="cpu", log=lambda *x: None)
    a = BlockDraftHead("torch", str(d), g, be, W, loaded=(BD.load_config(str(d)), raw), **kw)
    b = BlockDraftHead("torch", str(f), g, be, W, **kw)
    sa, sb, n = a.new_state(), b.new_state(), 0
    for ctx, anchor in BP.contexts("dflash"):
        a.observe(sa, _ctx(ctx), n)
        b.observe(sb, _ctx(ctx), n)
        n += ctx.shape[0]
        assert torch.equal(a.block_logits(sa, anchor, n)[0], b.block_logits(sb, anchor, n)[0])
        assert a.draft(sa, anchor, n, a.max_draft) == b.draft(sb, anchor, n, b.max_draft)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captured passes need an accelerator")
def test_captured_feed_leaves_the_eager_context(tmp_path, monkeypatch):
    """a feed replayed as one graph of FEED_ROWS rows writes the rows the eager feed writes, whatever the fed count, and the drafts are the same"""
    h = _head(tmp_path, "dflash", "cuda", window=24)             # rings of 23 slots: they wrap, and hold a whole feed graph
    ctx = np.random.default_rng(5).standard_normal((60, 2 * BP.D)).astype(np.float32)
    got = []
    for on in (False, True):
        monkeypatch.setattr(h, "_capt", on)
        st, n, drafts = h.new_state(), 0, []
        h.observe(st, _ctx(ctx[:7], "cuda"), 0)
        n = 7
        for k in (1, 3, 16, 2, 5, 1, 9, 4):
            h.observe(st, _ctx(ctx[n:n + k], "cuda"), n)
            n += k
            drafts.append(h.draft(st, 5, n, h.max_draft))
        got.append((drafts, [x.clone() for x in (*st.k, *st.v, *st.p)]))
    assert any(k[0][0] == "feed" for k in h._g if isinstance(k[0], tuple))
    assert got[0][0] == got[1][0]
    for a, b in zip(got[0][1], got[1][1]):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)
    small = _head(tmp_path, "dflash", "cuda", window=8)          # a ring shorter than the graph's rows would lose fed rows: eager
    monkeypatch.setattr(small, "_capt", True)
    small.observe(small.new_state(), _ctx(ctx[:3], "cuda"), 0)
    assert not small._g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captured passes need an accelerator")
def test_draft_launched_behind_the_verify_pass(tmp_path, monkeypatch):
    """rounds over chains and trees: the feed and the draft queued on device values give the context and the drafts of the round that reads first, bit for bit;
    a round that keeps something else, or drafts elsewhere, drafts as usual"""
    from kyojin_core.spec import tree as DT
    h = _head(tmp_path, "dflash", "cuda", window=24)
    monkeypatch.setattr(h, "_capt", True)
    rng = np.random.default_rng(9)
    taps = [rng.standard_normal((16, 2 * BP.D)).astype(np.float32) for _ in range(14)]
    seed = rng.standard_normal((9, 2 * BP.D)).astype(np.float32)
    got, used, trees = [], [], []

    def ahead(table, k, root, pos):                                # what the lone run launches the next verify pass from: the tree of this very draft
        s, p, a = get_ops("torch").draft_tree(table, root, k, DT.KIDS, 12)
        trees.append((pos, DT.read(s.tolist(), p.tolist()), a.cpu().numpy()))
    monkeypatch.setattr(h, "ahead", ahead)
    DT.tell(h, True)
    for on in (False, True):
        monkeypatch.setattr(h, "BEHIND", on)
        h._ran = h._behind = None
        st, n, last, out = h.new_state(), 9, 5, []
        h.observe(st, _ctx(seed, "cuda"), 0)
        for i, tp in enumerate(taps):
            mark = len(trees)
            d = [int(t) for t in h.draft(st, last, n, h.max_draft)]
            out.append(d)
            if on and i and len(trees) > mark:
                pos, dev, anc = trees[-1]
                host = DT.widen((types.SimpleNamespace(tree_sources=lambda depth: (h.tops[0], [])),), last, d, 12, choose=lambda gain, most, own: most)
                assert (dev[0] == last) == (i != 7)                # after round 6 another token follows: the launched tree has another root, the round drops it
                assert i == 7 or pos == n and list(dev) == list(host) and DT.shape(dev).tolist() == DT.shape(host).tolist() and (anc == host.ancestors()).all()
            t = DT.DraftTree(last)
            t.add_chain(d)
            side = t.add(0, (d[0] + 1) % BP.V, 0.5)
            t.add(side, 3, 0.4)
            toks = t.pad(len(t) + i % 3) if i % 2 else [last, *d]
            tgt = [(x + 1) % BP.V for x in range(len(toks))]
            keep = i % (len(d) + 1)
            for r in range(keep):
                tgt[r] = d[r]                                      # the target agrees with `keep` drafts of the chain
            if i % 4 == 3:
                tgt[0] = (d[0] + 1) % BP.V                         # and here with the branch beside it
            if h._ran is not None:
                h.draft_behind(DT.shape(toks), torch.tensor(tgt, device="cuda"), _ctx(tp[:len(toks)], "cuda"), n)
            path = toks.walk(tgt) if i % 2 else list(range(1 + next((r for r in range(len(d)) if tgt[r] != d[r]), len(d))))
            k = len(path)
            last = tgt[path[-1]] if i != 6 else (tgt[path[-1]] + 1) % BP.V            # round 6: another token follows
            b = h._behind
            h.observe(st, _ctx(tp, "cuda")[path], None)
            n += k
            used.append(b is not None and b.fed == k and (b.draft(st, b.tag, last, n) is not None))
        got.append((out, [x.clone() for x in (*st.k, *st.v)], st.n_ctx))
    assert used == [False] * len(taps) + [i != 6 for i in range(len(taps))]
    assert len(trees) >= len(taps) - 3
    assert got[0][0] == got[1][0] and got[0][2] == got[1][2]
    for a, b in zip(got[0][1], got[1][1]):
        assert torch.equal(a, b)
