"""Block (DFlash-family) drafter on MLX (backends/mlx_block_drafter + spec/block_draft): tiny random packs in both formats on mx.cpu.
  parity      dflash format (grouped dynamic convs + candidate selector, target embedding / lm_head) == mlx_vlm DFlash2 (oracle, when importable) over
              3 rounds of context feeds that fit the window: block logits and selected tokens
  window      a sliding layer reads exactly the last W - 1 context rows: changing an older row changes nothing, changing the newest one does
  chunking    one feed of N rows == the same rows fed in pieces (ring writes at pos % R)
  conf        propose_conf(1) + extend_conf(rest) == draft(block): the measured-depth policy reads the same block
  markov      speculators format (own embedding / lm_head, causal sliding layers, sample_from_anchor): tokens follow the vanilla Markov chain
              argmax(logits[r] + W2 W1[prev]) from the anchor, and taps are the INPUTS of the listed layers"""
import json
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from kyojin_core.spec import block_draft as BD  # noqa: E402

D, V, NL = 64, 300, 3


def _r(rs, *s, sc=0.2):
    return mx.array((rs.standard_normal(s) * sc).astype(np.float32))


def _layers(rs, w, conv):
    for i in range(NL):
        p = f"layers.{i}."
        w |= {p + "input_layernorm.weight": 1 + _r(rs, D), p + "post_attention_layernorm.weight": 1 + _r(rs, D), p + "self_attn.q_proj.weight": _r(rs, 64, D),
              p + "self_attn.k_proj.weight": _r(rs, 32, D), p + "self_attn.v_proj.weight": _r(rs, 32, D), p + "self_attn.o_proj.weight": _r(rs, D, 64),
              p + "self_attn.q_norm.weight": 1 + _r(rs, 16), p + "self_attn.k_norm.weight": 1 + _r(rs, 16), p + "mlp.gate_proj.weight": _r(rs, 128, D),
              p + "mlp.up_proj.weight": _r(rs, 128, D), p + "mlp.down_proj.weight": _r(rs, D, 128)}
        if conv:
            for c in ("attention_conv", "mlp_conv"):
                w |= {f"{p}{c}.base_kernel": _r(rs, 2, 2, D), f"{p}{c}.kernel_projection.weight": _r(rs, 2 * 2 * (D // 16), D)}
    return w


BB = {"hidden_size": D, "intermediate_size": 128, "num_hidden_layers": NL, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "vocab_size": V, "max_position_embeddings": 4096}


def _dflash_pack(path, window, seed=0):
    rs = np.random.default_rng(seed)
    cfg = dict(BB, architectures=["DFlash2DraftModel"], model_type="qwen3", layer_types=["sliding_attention", "full_attention", "sliding_attention"],
               sliding_window=window, is_causal=False, block_size=6, num_target_layers=4,
               dflash_config={"block_size": 6, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": V - 1, "selector_rank": 8, "selector_top_k": 5,
                              "target_layer_ids": [1, 3]})
    w = {"fc.weight": _r(rs, D, 2 * D), "hidden_norm.weight": 1 + _r(rs, D), "norm.weight": 1 + _r(rs, D),
         "candidate_selector.hidden_projection.weight": _r(rs, 8, D), "candidate_selector.predecessor_codebook": _r(rs, V, 8, sc=1.0),
         "candidate_selector.successor_codebook": _r(rs, V, 8, sc=1.0)}
    _layers(rs, w, conv=True)
    json.dump(cfg, open(path / "config.json", "w"))
    mx.save_safetensors(str(path / "model.safetensors"), w)
    return _r(rs, V, D, sc=1.0), _r(rs, V, D)


def _speculators_pack(path, window, seed=1):
    rs = np.random.default_rng(seed)
    tl = dict(BB, model_type="qwen3", layer_types=["sliding_attention"] * NL, sliding_window=window)
    cfg = {"architectures": ["DSparkDraftModel"], "speculators_model_type": "dspark", "transformer_layer_config": tl, "aux_hidden_state_layer_ids": [2, 4],
           "block_size": 5, "mask_token_id": V - 1, "sample_from_anchor": True, "sliding_window_non_causal": False, "markov_head_type": "vanilla",
           "draft_vocab_size": V}
    w = {"fc.weight": _r(rs, D, 2 * D), "hidden_norm.weight": 1 + _r(rs, D), "norm.weight": 1 + _r(rs, D), "embed_tokens.weight": _r(rs, V, D, sc=1.0),
         "lm_head.weight": _r(rs, V, D), "markov_head.markov_w1.weight": _r(rs, V, 8, sc=1.0), "markov_head.markov_w2.weight": _r(rs, V, 8, sc=1.0)}
    _layers(rs, w, conv=False)
    json.dump(cfg, open(path / "config.json", "w"))
    mx.save_safetensors(str(path / "model.safetensors"), w)


def _target(table, head):
    g = types.SimpleNamespace(nodes=[types.SimpleNamespace(block="embed", weights={"table": "T"}, params={}, outs=("x0",)),
                                     *[types.SimpleNamespace(block="layer", weights={}, outs=(f"l{i}.out",)) for i in range(5)],
                                     types.SimpleNamespace(block="lm_head", weights={"weight": "H"}, params={}, outs=("logits",))])
    be = types.SimpleNamespace(embed=lambda ids, table, **_: table[ids], lm_head=lambda h, weight, **_: h @ weight.T)
    return g, be, {"T": table, "H": head}.__getitem__


def _ring(h, st):
    return [x for i in range(len(h.layers)) for x in (st.k[i], st.v[i], st.p[i])]


def _logits(h, st, anchor, pos):
    return np.array(h.block_logits(st, anchor, pos)[0])


@pytest.fixture
def dflash(tmp_path, monkeypatch):
    table, head = _dflash_pack(tmp_path, window=12)
    g, be, W = _target(table, head)
    return BlockDraftHead("mlx", str(tmp_path), g, be, W, cap=256, log=lambda *a: None), table, head, tmp_path


def test_describe_formats(tmp_path):
    _dflash_pack(tmp_path, window=12)
    d = BD.describe(BD.load_config(str(tmp_path)))
    assert (d["fmt"], d["ids"], d["shift"], d["block"], d["max_draft"], d["causal"]) == ("dflash", [1, 3], 0, 6, 5, [False] * NL)
    assert BD.tap_layers(d, env={}) == [1, 3]
    _speculators_pack(tmp_path, window=12)
    d = BD.describe(BD.load_config(str(tmp_path)))
    assert (d["fmt"], d["shift"], d["max_draft"], d["causal"]) == ("speculators", -1, 5, [True] * NL)
    assert BD.tap_layers(d, env={}) == [1, 3]
    assert BD.depth(d, env={"KYOJIN_SPEC_DEPTH": "9"}) == 5 and BD.depth(d, env={"KYOJIN_SPEC_DEPTH": "2"}) == 2
    with pytest.raises(ValueError):
        BD.describe({"hidden_size": 8})


def test_parity_vs_mlx_vlm_dflash2(tmp_path, monkeypatch):
    m = pytest.importorskip("mlx_vlm.speculative.drafters.dflash2.dflash2")
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    import mlx.nn as nn
    table, headw = _dflash_pack(tmp_path, window=64)
    ref = m.DFlash2DraftModel(DFlash2Config.from_dict(BD.load_config(str(tmp_path))))
    ref.load_weights(list(ref.sanitize(mx.load(str(tmp_path / "model.safetensors"))).items()))
    ref.embed_tokens = nn.Embedding(V, D)
    ref.embed_tokens.weight = table
    ref.lm_head = nn.Linear(D, V, bias=False)
    ref.lm_head.weight = headw
    g, be, W = _target(table, headw)
    h = BlockDraftHead("mlx", str(tmp_path), g, be, W, cap=256, log=lambda *a: None)
    st, cache, n = h.new_state(), ref.make_cache(), 0
    rs = np.random.default_rng(7)
    for T, anchor in ((20, 7), (4, 9), (1, 11)):
        ctx = mx.array(rs.standard_normal((1, T, 2 * D)).astype(np.float32))
        hid = ref._hidden(mx.array([[anchor] + [V - 1] * 5]), ctx, cache)[:, 1:]
        want = np.array(ref._logits(hid)[0])
        want_t = ref.candidate_selector.select(hid, ref._logits(hid), mx.array([anchor]), None)[0].tolist()
        h.observe(st, ctx[0], n)
        n += T
        np.testing.assert_allclose(_logits(h, st, anchor, n), want, atol=1e-4, rtol=1e-4)
        assert h.draft(st, anchor, n, 5) == want_t


def test_sliding_window_reads_last_w_minus_1_rows(dflash):
    h, *_ = dflash
    rs = np.random.default_rng(3)
    ctx = rs.standard_normal((30, 2 * D)).astype(np.float32)
    lg = []
    for edit in (None, 30 - 12, 30 - 11, 29):                                # row 18 is outside the 11-row ring of the sliding layers, 19 and 29 inside
        c = ctx.copy()
        if edit is not None:
            c[edit] += 3.0
        st = h.new_state()
        h.observe(st, mx.array(c), 0)
        lg.append(_logits(h, st, 5, 30))
    full = [ly.window is None for ly in h.layers]
    assert full == [False, True, False]
    assert not np.array_equal(lg[0], lg[1]), "the full-attention layer sees every row"
    h.layers[1].window, h.layers[1].R = 12, 11                               # make every layer sliding: an out-of-window row then changes nothing
    lg2 = []
    for edit in (None, 18, 19):
        c = ctx.copy()
        if edit is not None:
            c[edit] += 3.0
        st = h.new_state()
        h.observe(st, mx.array(c), 0)
        lg2.append(_logits(h, st, 5, 30))
    assert np.array_equal(lg2[0], lg2[1]) and not np.allclose(lg2[0], lg2[2])


def test_chunked_feed_equals_one_feed(dflash):
    h, *_ = dflash
    ctx = mx.array(np.random.default_rng(4).standard_normal((27, 2 * D)).astype(np.float32))
    a = h.new_state()
    h.observe(a, ctx, 0)
    b = h.new_state()
    p = 0
    for n in (5, 1, 13, 8):
        h.observe(b, ctx[p:p + n], p)
        p += n
    assert a.n_ctx == b.n_ctx == 27
    np.testing.assert_allclose(_logits(h, a, 9, 27), _logits(h, b, 9, 27), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        h.observe(b, ctx[:2], 40)                                               # a gap in the context is refused


def test_conf_then_extend_equals_one_block(dflash):
    h, *_ = dflash
    d = ContextDrafter(h)
    d.reset([3, 4, 5, 6])
    d.feed(mx.array(np.random.default_rng(5).standard_normal((3, 2 * D)).astype(np.float32)), 0)
    full = h.draft(d.state, 6, 3, 5)
    t1, p1 = d.propose_conf(1)
    t2, p2 = d.extend_conf(10)
    assert t1 + t2 == full and len(p1 + p2) == 5 and all(0.0 < p <= 1.0 for p in p1 + p2)
    assert d.extend_conf(2) == ([], []) and d.propose(3) == full[:3]


def test_speculators_markov_chain_and_own_head(tmp_path, monkeypatch):
    _speculators_pack(tmp_path, window=12)
    g, be, W = _target(mx.zeros((V, D)), mx.zeros((V, D)))                  # target embed / head are zeros: the pack's own must be used
    h = BlockDraftHead("mlx", str(tmp_path), g, be, W, cap=256, log=lambda *a: None)
    assert h.kind == "markov" and h.taps == ("l1.out", "l3.out") and h.sfa and h.max_draft == 5
    st = h.new_state()
    h.observe(st, mx.array(np.random.default_rng(6).standard_normal((9, 2 * D)).astype(np.float32)), 0)
    lg = _logits(h, st, 17, 9)
    w1, w2 = np.array(h.mk_w1), np.array(h.mk_w2)
    prev, want = 17, []
    for r in range(5):
        prev = int(np.argmax(lg[r] + w2 @ w1[prev]))
        want.append(prev)
    assert h.draft(st, 17, 9, 5) == want
    assert np.abs(lg).max() > 0


def test_compiled_equals_eager(dflash, monkeypatch):
    h, table, head, path = dflash
    ctx = mx.array(np.random.default_rng(8).standard_normal((14, 2 * D)).astype(np.float32))
    st = h.new_state()
    h.compile_on = False
    h.observe(st, ctx, 0)
    eager = h.draft_conf(st, 4, 14, 5)
    g, be, W = _target(table, head)
    hc = BlockDraftHead("mlx", str(path), g, be, W, cap=256, log=lambda *a: None)
    sc = hc.new_state()
    hc.observe(sc, ctx, 0)
    comp = hc.draft_conf(sc, 4, 14, 5)
    assert comp[0] == eager[0] and np.allclose(comp[1], eager[1], atol=1e-5)
