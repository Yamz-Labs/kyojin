# SPDX-License-Identifier: MIT
"""m283: BlockHead fast path (ring-backed swa_kv_append, lm_head depth slice, on-device Markov loop,
dspark.conf confidence head, capture dispatch, and ContextDrafter unification for batched spec + prefix reuse)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import attn_kernels as AK  # noqa: E402
from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph import config_strict, swa_ring as SR  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.block_head import (  # noqa: E402
    BlockHead,
    _all_ring_slack_ok,
    _restore_draft,
    _snap_draft,
    bind_block_head,
)
from kyojin_core.spec.heads.context_drafter import ContextDrafter, FixedDepthDrafter  # noqa: E402
from kyojin_core.spec.heads.pack_heads import graph_block_head  # noqa: E402


class _FastRef(AK.AttnKernels, TorchRef):
    """AttnKernels over TorchRef so ring-store routing can be exercised on CPU via monkeypatched select()."""


def _force_ring_select(monkeypatch):
    monkeypatch.setattr(AK, "select", lambda op, **kw: "triton")


def _ring_slot(window=16, hd=64, dtype=torch.float32):
    return lambda k, sp: {
        "ring_buf": torch.zeros((window + SR.SLACK, hd), dtype=dtype),
        "n": 0,
        "pool": torch.zeros((1, hd), dtype=dtype),
        "np": 0,
        "_W": window,
        "_ratio": 0,
    }


def _tiny_ernie_cfg():
    import json
    import os

    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")))
    cfg.update(
        num_hidden_layers=6,
        hidden_size=32,
        head_dim=32,
        qk_rope_head_dim=8,
        num_attention_heads=4,
        o_groups=2,
        o_lora_rank=8,
        q_lora_rank=8,
        hybrid_mla_num_attention_heads=4,
        hybrid_mla_kv_lora_rank=8,
        hybrid_mla_qk_rope_head_dim=8,
        hybrid_mla_qk_nope_head_dim=8,
        hybrid_mla_v_head_dim=8,
        hybrid_mla_q_lora_rank=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=8,
        moe_intermediate_size=8,
        intermediate_size=16,
        vocab_size=24,
        compress_ratios=[128, 128, -2, 128, 128, -2],
        dspark_block_size=5,
        dspark_markov_rank=6,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=[3, 4, 5],
        sliding_window=16,
    )
    return cfg


def _tiny_ernie_weights(cfg, *, include_conf=False, seed=0):
    from kyojin_core.weights.hc_hybrid_hf import legacy_name

    D, V, hc, n = cfg["hidden_size"], cfg["vocab_size"], cfg["hc_mult"], cfg["num_hidden_layers"]
    H, hd = cfg["num_attention_heads"], cfg["head_dim"]
    G, OL, QL = cfg["o_groups"], cfg["o_lora_rank"], cfg["q_lora_rank"]
    E, LAT, FF = cfg["n_routed_experts"], cfg["moe_latent_size"], cfg["moe_intermediate_size"]
    R = cfg["dspark_markov_rank"]
    g = torch.Generator().manual_seed(seed)
    cache = {}

    def r(*s, sc=0.15):
        return torch.randn(*s, generator=g, dtype=torch.float32) * sc

    def one(*s):
        return 1.0 + torch.randn(*s, generator=g, dtype=torch.float32) * 0.05

    class _Ex:
        def __init__(self, t):
            self.t = t
            self.n_experts, self.n_out, self.n_in = t.shape

        def __getitem__(self, e):
            return self.t[e]

        def mm(self, e, x):
            return x @ self.t[e].T

    for i in range(3):
        L = f"layers.{n + i}"
        t = {
            "input_norm.weight": one(D),
            "post_norm.weight": one(D),
            "attn.q_a.weight": r(QL, D),
            "attn.q_a_norm.weight": one(QL),
            "attn.q_b.weight": r(H * hd, QL),
            "attn.gate.weight": r(G * OL, QL),
            "attn.kv.weight": r(hd, D),
            "attn.kv_norm.weight": one(hd),
            "attn.sinks": r(H),
            "attn.vha_U": r(H, 2, sc=0.3),
            "attn.vha_V": r(H, 2, sc=0.3),
            "attn.o_a.weight": r(G * OL, H * hd // G),
            "attn.o_b.weight": r(D, G * OL),
            "hc.attn.fn": r((2 + hc) * hc, hc * D, sc=0.05),
            "hc.attn.base": r((2 + hc) * hc, sc=0.1),
            "hc.attn.scale": torch.tensor([0.5, 0.5, 0.5]),
            "hc.ffn.fn": r((2 + hc) * hc, hc * D, sc=0.05),
            "hc.ffn.base": r((2 + hc) * hc, sc=0.1),
            "hc.ffn.scale": torch.tensor([0.5, 0.5, 0.5]),
            "moe.fc1": r(LAT, D),
            "moe.fc2": r(D, LAT),
            "moe.latent_norm.weight": one(LAT),
            "moe.router": r(2 * E, D),
            "moe.bias": r(E),
            "moe.scale": one(E),
            "moe.shared.gate": r(FF * 2, D),
            "moe.shared.up": r(FF * 2, D),
            "moe.shared.down": r(D, FF * 2),
            "moe.w1": _Ex(r(E, FF, LAT, sc=0.2)),
            "moe.w2": _Ex(r(E, LAT, FF, sc=0.2)),
            "moe.w3": _Ex(r(E, FF, LAT, sc=0.2)),
        }
        cache.update({f"{L}.{k}": v for k, v in t.items()})
    cache.update({
        "embed.weight": r(V, D, sc=0.6),
        "head.weight": r(V, D, sc=0.3),
        "dspark.main_proj.weight": r(D, 3 * D),
        "dspark.main_norm.weight": one(D),
        "dspark.norm.weight": one(D),
        "dspark.head_hc.fn": r(hc, hc * D, sc=0.05),
        "dspark.head_hc.base": r(hc, sc=0.1),
        "dspark.head_hc.scale": torch.tensor([1.0]),
        "dspark.markov_w1": r(R, V, sc=0.5),
        "dspark.markov_w2": r(V, R, sc=0.5),
    })
    if include_conf:
        cache["dspark.conf.weight"] = r(1, D + R, sc=0.4)
    return lambda name: cache[legacy_name(name, n)]


# ---------------------------------------------------------------- 1. ring-backed swa_kv_append parity


def test_swa_kv_append_ring_matches_ref_and_avoids_kv_key(monkeypatch):
    _force_ring_select(monkeypatch)
    fast, ref = _FastRef("cpu"), TorchRef("cpu")
    W, hd = 16, 64
    g = torch.Generator().manual_seed(11)

    st_ring, st_ref = {}, {}
    chunks = [(0, 5), (5, 13), (13, 35), (35, 36)]
    for a, b in chunks:
        kv = torch.randn(b - a, hd, generator=g)
        pos = torch.arange(a, b)
        out_r = fast.swa_kv_append(kv, pos, window=W, head_dim=hd, state=st_ring)
        out_f = ref.swa_kv_append(kv, pos, window=W, head_dim=hd, state=st_ref)
        torch.testing.assert_close(out_r, out_f, rtol=0, atol=0)

    assert "ring_buf" in st_ring and "n" in st_ring and "kv" not in st_ring
    assert st_ring["n"] == 36
    view = SR.ring_as_ref(get_ops("torch"), st_ring, W)
    torch.testing.assert_close(view["pos"], st_ref["pos"], rtol=0, atol=0)
    torch.testing.assert_close(view["kv"], st_ref["kv"], rtol=0, atol=0)


def test_swa_kv_append_window_cut_starting_past_zero(monkeypatch):
    """observe() cutting a long prompt to the last `window` rows starts at pos0 > 0 on an empty ring."""
    _force_ring_select(monkeypatch)
    fast, ref = _FastRef("cpu"), TorchRef("cpu")
    W, hd = 16, 64
    g = torch.Generator().manual_seed(13)
    kv = torch.randn(W, hd, generator=g)
    pos = torch.arange(100, 100 + W)
    st_ring, st_ref = {}, {}
    fast.swa_kv_append(kv, pos, window=W, head_dim=hd, state=st_ring)
    ref.swa_kv_append(kv, pos, window=W, head_dim=hd, state=st_ref)
    assert st_ring["n"] == 100 + W and "kv" not in st_ring
    view = SR.ring_as_ref(get_ops("torch"), st_ring, W)
    torch.testing.assert_close(view["pos"], st_ref["pos"], rtol=0, atol=0)
    torch.testing.assert_close(view["kv"], st_ref["kv"], rtol=0, atol=0)

    # Fewer than `window` rows starting past 0 on an empty state must keep ref "kv"/"pos" (no unmasked zero slots).
    st_short = {}
    fast.swa_kv_append(kv[:5], torch.arange(100, 105), window=W, head_dim=hd, state=st_short)
    assert "kv" in st_short and "ring_buf" not in st_short


def test_swa_kv_append_fallback_and_ring_attn_routing(monkeypatch):
    fast = _FastRef("cpu")
    W, hd, H, rd = 16, 64, 16, 8
    g = torch.Generator().manual_seed(17)
    kv0 = torch.randn(10, hd, generator=g)
    pos0 = torch.arange(0, 10)

    # CPU default (select == "torch") keeps torch-format "kv" store.
    st_cpu = {}
    fast.swa_kv_append(kv0, pos0, window=W, head_dim=hd, state=st_cpu)
    assert "kv" in st_cpu and "ring_buf" not in st_cpu

    # With ring store forced: float64 falls back; existing "kv" stays "kv".
    _force_ring_select(monkeypatch)
    st_f64 = {}
    fast.swa_kv_append(kv0.double(), pos0, window=W, head_dim=hd, state=st_f64)
    assert "kv" in st_f64 and "ring_buf" not in st_f64
    fast.swa_kv_append(kv0, pos0, window=W, head_dim=hd, state=st_cpu)
    assert "kv" in st_cpu and "ring_buf" not in st_cpu

    # Ring-backed state read by attn_swa_pool routes through SR.attn when _swa_ring_ok is True (not TorchRef).
    st_r, st_ref = {}, {}
    fast.swa_kv_append(kv0, pos0, window=W, head_dim=hd, state=st_r)
    TorchRef("cpu").swa_kv_append(kv0, pos0, window=W, head_dim=hd, state=st_ref)
    q = torch.randn(4, H * hd, generator=g)
    kv = torch.randn(4, hd, generator=g)
    x = torch.randn(4, hd, generator=g)
    pos = torch.arange(10, 14)
    sinks = torch.randn(H, generator=g)
    called = []
    monkeypatch.setattr(SR, "attn", lambda *a, **kw: (called.append(True), torch.zeros_like(q))[1])
    fast.attn_swa_pool(q, kv, x, pos, n_head=H, head_dim=hd, rope_dim=rd, window=W, ratio=0, eps=1e-6, base=1e4, sinks=sinks, state=st_r)
    assert called == [True]

    # Non-ring fallback (n_head % 16 != 0) on a ring-backed state still reads all rows from ring_buf accurately.
    H_bad = 4
    q_bad = torch.randn(4, H_bad * hd, generator=g)
    sinks_bad = torch.randn(H_bad, generator=g)
    got = fast.attn_swa_pool(q_bad, kv, x, pos, n_head=H_bad, head_dim=hd, rope_dim=rd, window=W, ratio=0, eps=1e-6, base=1e4, sinks=sinks_bad, state=st_r)
    want = TorchRef("cpu").attn_swa_pool(q_bad, kv, x, pos, n_head=H_bad, head_dim=hd, rope_dim=rd, window=W, ratio=0, eps=1e-6, base=1e4, sinks=sinks_bad, state=st_ref)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert st_r["n"] == 14 and "kv" not in st_r

    # ratio > 0 ring_buf state must NOT enter the ratio=0 ring_as_ref fallback.
    st_pool = {"ring_buf": torch.zeros(W + SR.SLACK, hd), "n": 4, "pool": torch.zeros(2, hd), "np": 0, "_W": W, "_ratio": 4}
    ref_called = []
    monkeypatch.setattr(SR, "ring_as_ref", lambda *a, **kw: (ref_called.append(True), {})[1])
    fast.attn_swa_pool(q_bad, kv, x, pos, n_head=H_bad, head_dim=hd, rope_dim=rd, window=W, ratio=0, eps=1e-6, base=1e4, sinks=sinks_bad, state=st_pool)
    assert ref_called == [] and "kv" in st_pool


def test_device_append_cpu_returns_false_and_ring_as_ref_empty():
    kit = AK._SwaRingKit()
    st = {}
    SR.open_state(get_ops("torch"), st, SimpleNamespace(window=16, head_dim=64, ratio=0), torch.zeros(0, 64))
    assert kit.device_append(st, SimpleNamespace(window=16, head_dim=64, ratio=0), torch.zeros(2, 64), torch.arange(2)) is False
    empty = SR.ring_as_ref(get_ops("torch"), st, 16)
    assert empty["kv"].shape == (0, 64) and empty["pos"].shape == (0,)


# ---------------------------------------------------------------- 2. on-device Markov loop, lm_head slice, conf_w


def _make_lm_head_graph(D, V, block):
    ctx_g = Graph("toy.ctx", {"sliding_window": 16}, ("hid", "pos"), ("out",), (), {})
    dr_g = Graph(
        "toy.draft",
        {"sliding_window": 16},
        ("tokens", "pos"),
        ("logits", "hn"),
        (
            Node("embed", "embed", ("tokens",), ("hn",), {"norm_eps": 0.0}, {"table": "embed.weight"}),
            Node("head", "lm_head", ("hn",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head.weight"}),
        ),
        {},
    )
    return ctx_g, dr_g


class _ToyHeadBe:
    name = "toy"

    def __init__(self, calls):
        self.calls = calls

    def embed(self, toks, *, norm_eps, table):
        return table[toks]

    def lm_head(self, x, *, vocab, softcap, weight):
        self.calls.append(int(x.shape[0]))
        return x @ weight[:vocab].T


def test_markov_chain_on_device_parity_lm_head_slice_and_single_sync(monkeypatch):
    D, V, R, block, depth = 8, 17, 5, 7, 4
    g = torch.Generator().manual_seed(21)
    emb = torch.randn(V, D, generator=g)
    head_w = torch.randn(V, D, generator=g) * 0.4
    w1 = torch.randn(R, V, generator=g) * 0.8
    w2 = torch.randn(V, R, generator=g) * 0.8
    conf_w = torch.randn(1, D + R, generator=g) * 0.5
    ws = {"embed.weight": emb, "head.weight": head_w, "dspark.markov_w1": w1, "dspark.markov_w2": w2, "dspark.conf.weight": conf_w}
    ctx_g, dr_g = _make_lm_head_graph(D, V, block)
    # Build ctx graph with identity op so observe() runs cleanly through Executor.
    ctx_g = Graph("toy.ctx", {"sliding_window": 16}, ("hid", "pos"), ("hid",), (), {})
    lm_calls = []
    be = _ToyHeadBe(lm_calls)
    head = BlockHead(Executor(ctx_g, be, ws.__getitem__), Executor(dr_g, be, ws.__getitem__), lambda k, sp: None,
                     w1, w2, block=block, noise_id=3, window=16, conf_w=conf_w, conf_threshold=0.0)
    st = head.new_state()
    head.observe(st, torch.zeros(5, D))

    # Count .item() and .tolist() calls during draft_conf to verify one host read (no per-token sync).
    orig_item, orig_tolist = torch.Tensor.item, torch.Tensor.tolist
    syncs = {"item": 0, "tolist_shapes": []}

    def spy_item(self):
        syncs["item"] += 1
        return orig_item(self)

    def spy_tolist(self):
        syncs["tolist_shapes"].append((tuple(self.shape), self.dtype))
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)
    toks, confs = head.draft_conf(st, 6, 5, depth)
    monkeypatch.undo()

    # lm_head received exactly `depth` rows (not `block`).
    assert lm_calls == [depth]
    # Zero .item() calls and zero per-token loop syncs: only poshint's single pos read + one [depth] read each for toks and confs.
    out_reads = [s for s in syncs["tolist_shapes"] if s[0] != (block,)]
    assert syncs["item"] == 0 and out_reads == [((depth,), torch.long), ((depth,), torch.float32)]

    # Verify exact parity vs Python int(argmax) reference + confidence equation.
    toks_in = torch.tensor([6] + [3] * (block - 1), dtype=torch.long)
    hn_ref = emb[toks_in]
    base_ref = (hn_ref @ head_w.T).float()
    prev, exp_t, exp_c = 6, [], []
    for k in range(depth):
        v = w1[:, prev].float()
        exp_c.append(float(torch.sigmoid(torch.cat([hn_ref[k].float(), v]) @ conf_w[0].float())))
        prev = int(torch.argmax(base_ref[k] + w2.float() @ v))
        exp_t.append(prev)
    assert toks == exp_t
    torch.testing.assert_close(torch.tensor(confs), torch.tensor(exp_c), rtol=1e-5, atol=1e-6)
    # draft() with conf_w set and conf_threshold=0.0 skips confidence cleanly without raising.
    assert head.draft(st, 6, 5, depth) == exp_t

    # Without conf_w: draft() does exactly 1 .tolist() call and 0 .item() calls, returning all `depth` tokens.
    head_nc = BlockHead(Executor(ctx_g, be, ws.__getitem__), Executor(dr_g, be, ws.__getitem__), lambda k, sp: None,
                        w1, w2, block=block, noise_id=3, window=16)
    st_nc = head_nc.new_state()
    head_nc.observe(st_nc, torch.zeros(5, D))
    lm_calls.clear()
    syncs["item"] = 0
    syncs["tolist_shapes"].clear()
    monkeypatch.setattr(torch.Tensor, "item", spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)
    got_nc = head_nc.draft(st_nc, 6, 5, depth)
    monkeypatch.undo()
    out_reads_nc = [s for s in syncs["tolist_shapes"] if s[0] != (block,)]
    assert got_nc == exp_t and lm_calls == [depth] and syncs["item"] == 0 and out_reads_nc == [((depth,), torch.long)]

    # Confidence gating in draft(): stops at the first token below conf_threshold.
    hi = max(exp_c) + 0.01
    head_gate = BlockHead(Executor(ctx_g, be, ws.__getitem__), Executor(dr_g, be, ws.__getitem__), lambda k, sp: None,
                          w1, w2, block=block, noise_id=3, window=16, conf_w=conf_w, conf_threshold=hi)
    st_g = head_gate.new_state()
    head_gate.observe(st_g, torch.zeros(5, D))
    assert head_gate.draft(st_g, 6, 5, depth) == []
    cut_idx = next((i for i in range(1, len(exp_c)) if exp_c[i] < exp_c[0]), 0)
    if cut_idx:
        head_gate.conf_threshold = (exp_c[cut_idx] + exp_c[0]) / 2
        assert head_gate.draft(st_g, 6, 5, depth) == exp_t[:cut_idx]

    # Zero aten._local_scalar_dense dispatches (capture-safe) in both draft() and draft_conf().
    from torch.utils._python_dispatch import TorchDispatchMode

    local_scalars = []

    class _NoScalarSync(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                local_scalars.append(args[0])
            return func(*args, **(kwargs or {}))

    o = get_ops("torch")
    with _NoScalarSync():
        toks_t, conf_t = head._markov_chain(o, base_ref, torch.tensor(6, dtype=torch.long), depth, hn_ref)
    assert local_scalars == []
    assert toks_t.tolist() == exp_t
    torch.testing.assert_close(conf_t, torch.tensor(exp_c), rtol=1e-5, atol=1e-6)

    # Executor head_rows="all" / omitted / "last" behavior unchanged.
    ex = Executor(dr_g, be, ws.__getitem__)
    lm_calls.clear()
    assert ex.run(tokens=toks_in, pos=torch.arange(block))["logits"].shape[0] == block
    assert ex.run(tokens=toks_in, pos=torch.arange(block), head_rows="all")["logits"].shape[0] == block
    assert ex.run(tokens=toks_in, pos=torch.arange(block), head_rows="last")["logits"].shape[0] == 1
    assert ex.run(tokens=toks_in, pos=torch.arange(block), head_rows=True)["logits"].shape[0] == block
    assert lm_calls == [block, block, 1, block]


def test_bind_block_head_optional_conf_weight():
    cfg = {"dspark_block_size": 4, "dspark_noise_token_id": 1, "sliding_window": 16}
    D, V, R = 8, 12, 4
    ctx_g, dr_g = _make_lm_head_graph(D, V, 4)
    ctx_g = Graph("toy.ctx", {"sliding_window": 16}, ("hid", "pos"), ("hid",), (), {})
    be = _ToyHeadBe([])
    base_w = {"embed.weight": torch.zeros(V, D), "head.weight": torch.zeros(V, D),
              "dspark.markov_w1": torch.zeros(R, V), "dspark.markov_w2": torch.zeros(V, R)}

    # Missing key raises KeyError -> bind_block_head still succeeds with conf_w=None.
    h1 = bind_block_head(cfg, (ctx_g, dr_g), be, base_w.__getitem__, lambda k, sp: None)
    assert h1 is not None and h1.conf_w is None
    # dspark.conf.weight is intentionally left unbound by default until verified on live packs; draft() does not gate by default.
    w_conf = {**base_w, "dspark.conf.weight": torch.ones(1, D + R)}
    h2 = bind_block_head(cfg, (ctx_g, dr_g), be, w_conf.get, lambda k, sp: None)
    assert h2 is not None and h2.conf_w is None and h2.conf_threshold == 0.0

    # Explicit opt-in with mismatched conf_w raises ValueError instead of emitting fake 1.0s.
    h_bad = BlockHead(Executor(ctx_g, be, base_w.__getitem__), Executor(dr_g, be, base_w.__getitem__), lambda k, sp: None,
                      base_w["dspark.markov_w1"], base_w["dspark.markov_w2"], block=4, noise_id=1, window=16,
                      conf_w=torch.ones(1, D + R + 3))
    st_bad = h_bad.new_state()
    h_bad.observe(st_bad, torch.zeros(2, D))
    with pytest.raises(ValueError, match="shape mismatch"):
        h_bad.draft_conf(st_bad, 0, 2, 2)


def test_draft_snap_restore_scalar_only_with_slack_and_fallback_without():
    rb = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    ptr = rb.data_ptr()
    states = {"kv0": {"ring_buf": rb, "n": 10, "pool": torch.zeros(1, 4), "np": 0, "_W": 16, "_ratio": 0, "_rec": None}}
    assert _all_ring_slack_ok(states, block=7, window=16)
    snap = _snap_draft(states, "torch", block=7, window=16)
    assert snap[0] == "scalars"
    # Simulate draft writing into slack slots 10..16 and advancing n.
    rb[10:17].fill_(-1.0)
    states["kv0"]["n"] = 17
    _restore_draft(states, snap, "torch")
    assert states["kv0"]["n"] == 10 and states["kv0"]["ring_buf"].data_ptr() == ptr
    # Live window [0, 10) untouched.
    assert torch.equal(rb[:10], torch.arange(10 * 4, dtype=torch.float32).reshape(10, 4))

    # When block > slack (20 > 16) or block > DEVICE_ROWS (9 > 8) or ratio > 0, _all_ring_slack_ok refuses capture-style scalar snap.
    assert not _all_ring_slack_ok(states, block=20, window=16)
    assert not _all_ring_slack_ok(states, block=SR.DEVICE_ROWS + 1, window=16)
    states_ratio = {"kv0": {**states["kv0"], "_ratio": 4}}
    assert not _all_ring_slack_ok(states_ratio, block=4, window=16)
    snap2 = _snap_draft(states, "torch", block=20, window=16)
    assert snap2[0] == "mixed"
    rb[0].fill_(999.0)
    _restore_draft(states, snap2, "torch")
    assert torch.equal(rb[0], torch.arange(4, dtype=torch.float32)) and rb.data_ptr() == ptr


# ---------------------------------------------------------------- 3. ContextDrafter unification, batched spec, prefix reuse, state_iface


def test_graph_block_head_context_drafter_batch_reuse_clone_and_clear(monkeypatch):
    monkeypatch.setattr(config_strict, "RANGE_CHECKS", False)
    cfg = _tiny_ernie_cfg()
    w = _tiny_ernie_weights(cfg, include_conf=True, seed=3)
    be = TorchRef("cpu")
    bound = graph_block_head("torch", cfg, be, w, TorchRef("cpu").new_state if hasattr(TorchRef("cpu"), "new_state") else (lambda k, sp: {"spec": sp}), depth=3)
    assert bound is not None
    d0, d1, d2 = bound.new(), bound.new(), bound.new()
    assert isinstance(d0, ContextDrafter) and isinstance(d0, FixedDepthDrafter)
    assert d0.slot_head is True and d0.m is d0.head and d0.batch_draft is LoopBatchDraft

    g = torch.Generator().manual_seed(9)
    taps = torch.randn(10, 3 * cfg["hidden_size"], generator=g)
    ids = list(range(11))  # anchor at pos 10

    d0.reset(ids)
    assert d0.pending() is None
    d0.feed(taps)
    assert d0.pending() == 10
    p0_toks, p0_conf = d0.propose_conf(3)
    assert len(p0_toks) == 3 and len(p0_conf) == 3
    ext_t, ext_c = d0.extend_conf(cfg["dspark_block_size"])
    assert len(p0_toks) + len(ext_t) == cfg["dspark_block_size"]
    assert len(p0_conf) + len(ext_c) == cfg["dspark_block_size"]

    # Batched propose across 3 slots (2 in sync, 1 out of sync).
    d1.reset(ids)
    d1.feed(taps[:10])
    d2.reset(ids)  # no taps fed -> out of sync
    lbd = LoopBatchDraft([d0, d1, d2])
    assert lbd.depth == 3
    lbd.want_ps = True
    mat = lbd.run([d0.pending(), d1.pending(), d2.pending()])
    assert tuple(mat.shape) == (3, 3)
    assert mat[0].tolist() == p0_toks[:3] and mat[1].tolist() == p0_toks[:3] and mat[2].tolist() == [0, 0, 0]
    assert lbd.last_ps[2] == [] and len(lbd.last_ps[0]) == 3

    # clone_from deep-copies BlockState.states (no tensor aliasing).
    d_clone = bound.new()
    assert d0.can_reuse_prefix(ids[:8] + [7], 8)
    assert d_clone.clone_from(d0, ids[:8] + [7], 8)
    assert d_clone.pending() == 8 and d0.pending() == 10
    assert d0.context_bytes() > 0
    expected_bytes = sum(t.nbytes for s in d0.state.states.values() for t in s.values() if torch.is_tensor(t))
    assert d0.context_bytes() == expected_bytes
    for k in d0.state.states:
        assert d_clone.state.states[k] is not d0.state.states[k]
        assert d_clone.state.states[k]["kv"].data_ptr() != d0.state.states[k]["kv"].data_ptr()
    # Continuing clone with new taps matches fresh state fed prefix + new rows.
    new_taps = torch.randn(2, 3 * cfg["hidden_size"], generator=g)
    d_clone.feed(new_taps)
    d_fresh = bound.new()
    d_fresh.reset(ids[:8] + [7, 13])
    d_fresh.feed(torch.cat([taps[:8], new_taps], 0))
    d_clone.push([13])
    assert d_clone.propose_conf(3)[0] == d_fresh.propose_conf(3)[0]

    # clear() resets n_ctx to 0.
    d_clone.reset([1, 2, 3])
    assert d_clone.state.n_ctx == 0 and d_clone.pending() is None


def test_block_head_ring_truncate_clear_clone_and_state_iface(monkeypatch):
    _force_ring_select(monkeypatch)
    monkeypatch.setattr(config_strict, "RANGE_CHECKS", False)
    cfg = _tiny_ernie_cfg()
    w = _tiny_ernie_weights(cfg, include_conf=False, seed=4)
    be = _FastRef("cpu")
    W = cfg["sliding_window"]
    slot_fn = _ring_slot(W, cfg["head_dim"])
    bound = graph_block_head("torch", cfg, be, w, slot_fn, depth=3)
    d = bound.new()
    g = torch.Generator().manual_seed(15)
    taps = torch.randn(20, 3 * cfg["hidden_size"], generator=g)
    ids = list(range(21))
    d.reset(ids)
    d.feed(taps)
    assert d.pending() == 20
    assert all("ring_buf" in s and "kv" not in s for s in d.state.states.values())

    # state_iface snapshot / restore / clone_prefix / by_row on BlockHead's ring state.
    states = d.state.states
    assert SI._kind_of(states["kv6"]).name == "swa_ring_pool"
    assert not SI._kind_of(states["kv6"]).by_row(states["kv6"])
    snap = SI.snapshot_states(states)
    psnap = SI.snapshot_prefix(states)
    dst = {k: slot_fn(k, {}) for k in states}
    assert SI.clone_prefix(states, dst, 20, src_pos=20, psnap=psnap)
    assert all(torch.equal(dst[k]["ring_buf"], states[k]["ring_buf"]) and dst[k]["ring_buf"].data_ptr() != states[k]["ring_buf"].data_ptr() for k in states)
    dst2 = {k: slot_fn(k, {}) for k in states}
    assert SI.clone_prefix(states, dst2, 20, src_pos=20)
    assert all(torch.equal(dst2[k]["ring_buf"], states[k]["ring_buf"]) for k in states)

    # Ring rewind via RingPoolKind: snapshot -> mutate ring_buf via attn_swa_pool -> rewind keeps prefix.
    p_orig = states["kv6"]["ring_buf"].clone()
    states["kv6"]["ring_buf"][0].add_(5.0)
    SI.restore_states(states, snap)
    assert torch.equal(states["kv6"]["ring_buf"], p_orig)

    # Truncate within slack keeps exact prefix KV.
    assert d.reuse_prefix(ids[:14] + [7], 14)
    assert d.pending() == 14 and all(s["n"] == 14 for s in d.state.states.values())
    d_ref = bound.new()
    d_ref.reset(ids[:14] + [7])
    d_ref.feed(taps[:14])
    assert d.propose(3) == d_ref.propose(3)

    # Truncate far past slack refuses instead of zeroing evicted slots and corrupting attention.
    taps_long = torch.randn(40, 3 * cfg["hidden_size"], generator=g)
    d2 = bound.new()
    d2.reset(list(range(41)))
    d2.feed(taps_long)
    old_n = d2.state.n_ctx
    safe_lo = old_n + cfg["dspark_block_size"] - (W + SR.SLACK)
    assert safe_lo > 0
    rb_before = d2.state.states["kv6"]["ring_buf"].clone()
    assert not d2.can_reuse_prefix(list(range(safe_lo)), safe_lo - 1)
    assert d2.head.truncate(d2.state, safe_lo - 1) is False
    assert d2.state.n_ctx == old_n and torch.equal(d2.state.states["kv6"]["ring_buf"], rb_before)

    # Clear preserves ring_buf pointer in place and zeroes buffer.
    ptrs = {k: s["ring_buf"].data_ptr() for k, s in d2.state.states.items()}
    d2.head.clear(d2.state)
    assert d2.state.n_ctx == 0
    assert all(s["n"] == 0 and s["ring_buf"].data_ptr() == ptrs[k] and torch.count_nonzero(s["ring_buf"]) == 0 for k, s in d2.state.states.items())


# ---------------------------------------------------------------- 4. Graph capture dispatch


def test_block_head_graph_capture_dispatch_and_verdict(monkeypatch):
    D, V, R, block, W = 8, 12, 4, 4, 16
    g = torch.Generator().manual_seed(33)
    emb = torch.randn(V, D, generator=g)
    head_w = torch.randn(V, D, generator=g) * 0.3
    w1 = torch.randn(R, V, generator=g) * 0.5
    w2 = torch.randn(V, R, generator=g) * 0.5
    ws = {"embed.weight": emb, "head.weight": head_w, "dspark.markov_w1": w1, "dspark.markov_w2": w2}
    ctx_g = Graph("toy.ctx", {"sliding_window": W}, ("hid", "pos"), ("out",),
                  (Node("cap", "swa_kv_append", ("hid", "pos"), ("out",), {"window": W, "head_dim": D}, state="kv0"),),
                  {"kv0": {"kind": "swa_pool", "swa_pool": {"window": W, "head_dim": D, "ratio": 0}}})
    _, dr_g = _make_lm_head_graph(D, V, block)

    class _FakeGraphFn:
        def __init__(self, fn):
            self.fn = fn
            self.runs = 0

        def run(self):
            self.runs += 1
            return self.fn()

    captured = []
    planned = []
    verdict = {"ctx": True, "dr": True}

    class _CaptBe(_ToyHeadBe):
        def swa_kv_append(self, kv, pos, *, window, head_dim, state):
            return SR.append(SR.RingStore("torch"), state, SimpleNamespace(window=window, head_dim=head_dim, ratio=0), kv, pos)

        def capture_safe_for(self, gr):
            return verdict["ctx"] if gr is ctx_g else verdict["dr"]

    o = get_ops("torch")
    monkeypatch.setattr(caps, "on_accel", lambda dev: True)
    monkeypatch.setattr(caps, "expandable_active", lambda: True)
    monkeypatch.setattr(caps, "current", lambda *a: SimpleNamespace(accel=True))
    monkeypatch.setattr(o, "graph_fn", lambda fn, key_fn, states_fn: (gf := _FakeGraphFn(fn), captured.append(key_fn()), gf)[2])

    be = _CaptBe([])
    ctx_ex = Executor(ctx_g, be, ws.__getitem__, _ring_slot(W, D))
    dr_ex = Executor(dr_g, be, ws.__getitem__, _ring_slot(W, D))
    ctx_ex._wplan = lambda *a: planned.append("ctx")
    dr_ex._wplan = lambda *a: planned.append("dr")

    head = BlockHead(ctx_ex, dr_ex, _ring_slot(W, D), w1, w2, block=block, noise_id=1, window=W)
    st = head.new_state()
    assert head._graph_ok() is True and set(planned) == {"ctx", "dr"}

    # obs(1), obs(4 -> padded to 8), obs(3 -> reuses obs(8)), draft(3) twice -> reuses draft(3).
    taps = torch.randn(10, D, generator=g)
    head.observe(st, taps[:1])
    head.observe(st, taps[1:5])
    head.observe(st, taps[5:8])
    assert st.n_ctx == 8 and st.states["kv0"]["n"] == 8
    d_a = head.draft(st, 2, 8, 3)
    d_b = head.draft(st, 2, 8, 3)
    assert d_a == d_b and len(d_a) == 3
    tags = [k[0] for k in captured]
    assert tags == [("obs", 1, "float32"), ("obs", SR.DEVICE_ROWS, "float32"), ("draft", 3, False)]

    # If either ctx or dr fails capture_safe_for, _graph_ok() returns False.
    verdict["dr"] = False
    head2 = BlockHead(ctx_ex, dr_ex, _ring_slot(W, D), w1, w2, block=block, noise_id=1, window=W)
    assert head2._graph_ok() is False


def test_capture_rules_swa_kv_append_and_trunk_flags_preserved():
    from kyojin_core.backends import plan_verdict
    from kyojin_core.graph import capture_plan as CP, device_plan as DP, device_policy as DPol

    W, D = 16, 64
    ctx_g = Graph("toy.ctx", {"sliding_window": W}, ("hid", "pos"), ("out",),
                  (Node("cap", "swa_kv_append", ("hid", "pos"), ("out",), {"window": W, "head_dim": D}, state="kv0"),),
                  {"kv0": {"kind": "swa_pool", "swa_pool": {"window": W, "head_dim": D, "ratio": 0}}})
    bad_g = Graph("toy.bad", {"sliding_window": W}, ("hid", "pos"), ("out",),
                  (Node("cap", "swa_kv_append", ("hid", "pos"), ("out",), {"window": W, "head_dim": 48}, state="kv0"),),
                  {"kv0": {"kind": "swa_pool", "swa_pool": {"window": W, "head_dim": 48, "ratio": 0}}})
    for plan in (DPol.CUDA_PLAN, DPol.ROCM_PLAN):
        assert CP.capture_plan(ctx_g, plan.capture).ok is True
        assert CP.capture_plan(bad_g, plan.capture).ok is False

    # Non-trunk plan_graph and bind_block_head never clobber trunk capture flags.
    class _PlanBe(_ToyHeadBe):
        PLAN = DPol.ROCM_PLAN

        def swa_kv_append(self, kv, pos, *, window, head_dim, state):
            return kv

        def _mark_head_major(self, g):
            pass

        def plan_graph(self, gr):
            return DP.plan_graph(self, gr, self.PLAN)

    be = _PlanBe([])
    trunk_g = Graph("trunk", {}, ("x",), ("x",), (), {})
    plan_verdict.note(be, trunk_g, True)
    be._graph_ok, be._graph_why, be._graph_multi_ok = True, None, True
    be._hip_uses_kpool, be._hip_uses_qsa, be._hip_uses_kda = True, True, True
    be.prefill_chunk = 2048

    be.plan_graph(bad_g)
    assert (be._graph_ok, be._graph_why, be._graph_multi_ok) == (True, None, True)
    assert (be._hip_uses_kpool, be._hip_uses_qsa, be._hip_uses_kda, be.prefill_chunk) == (True, True, True, 2048)

    ws = {"embed.weight": torch.zeros(8, D), "head.weight": torch.zeros(8, D),
          "dspark.markov_w1": torch.zeros(4, 8), "dspark.markov_w2": torch.zeros(8, 4)}
    _, dr_g = _make_lm_head_graph(D, 8, 4)
    bind_block_head({"dspark_block_size": 4, "dspark_noise_token_id": 1, "sliding_window": W},
                    (bad_g, dr_g), be, ws.__getitem__, _ring_slot(W, D))
    assert (be._graph_ok, be._graph_why, be._graph_multi_ok) == (True, None, True)
    assert (be._hip_uses_kpool, be._hip_uses_qsa, be._hip_uses_kda, be.prefill_chunk) == (True, True, True, 2048)


def test_block_head_mlx_wk_wpos_truncate_and_refusal():
    W, D = 8, 4
    ctx_g = Graph("toy.ctx", {"sliding_window": W}, ("hid", "pos"), ("hid",), (), {"kv0": {"kind": "swa_pool"}})
    dr_g = Graph("toy.dr", {"sliding_window": W}, ("tokens", "pos"), ("tokens",), (), {"kv0": {"kind": "swa_pool"}})

    class _Noop:
        name = "noop"

    w1, w2 = torch.zeros(2, 6), torch.zeros(6, 2)
    head = BlockHead(Executor(ctx_g, _Noop(), lambda k: None), Executor(dr_g, _Noop(), lambda k: None),
                     lambda k, sp: {"wk": torch.arange(W * D, dtype=torch.float32).reshape(W, D), "wpos": torch.arange(4, 4 + W, dtype=torch.int32)},
                     w1, w2, block=4, noise_id=0, window=W)
    st = head.new_state()
    st.n_ctx = 12  # holds positions 4..11 (oldest 0..3 already evicted)

    # c=8 needs [0, 8), but 0..3 are gone -> refuse cleanly without mutating wpos.
    assert head.can_truncate(st, 8) is False
    assert head.truncate(st, 8) is False
    assert st.n_ctx == 12 and torch.equal(st.states["kv0"]["wpos"], torch.arange(4, 4 + W, dtype=torch.int32))

    # Populate state key directly and test both refusal and valid truncate marking >= c as -1.
    st.states["kv0"] = {"wk": torch.arange(W * D, dtype=torch.float32).reshape(W, D), "wpos": torch.arange(0, W, dtype=torch.int32)}
    st.n_ctx = W
    assert head.can_truncate(st, 5) is True
    assert head.truncate(st, 5) is True
    assert st.n_ctx == 5
    assert st.states["kv0"]["wpos"].tolist() == [0, 1, 2, 3, 4, -1, -1, -1]
    # Evicted window [0..5) intact -> re-truncating at 4 still works; moving to 6 fails.
    assert head.can_truncate(st, 6) is False
    assert head.can_truncate(st, 4) is True
    assert head.truncate(st, 4) is True
    assert st.states["kv0"]["wpos"].tolist() == [0, 1, 2, 3, -1, -1, -1, -1]
