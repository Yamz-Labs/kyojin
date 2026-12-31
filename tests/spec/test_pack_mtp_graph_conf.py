"""Unit tests for PackMTPDrafter graph-capture (propose_conf / extend_conf),
TorchRocmBackend mixed K-quant plan_weights, torch_serve MTP GGUF weight role
collection, HcQsaMoeMTP hnorm caching, TorchRef.linear _W16 capture guard,
and TorchRef pure-NumPy PLE host prepare (zero Tensor.numpy/tolist/cpu/item syncs).
"""
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends.torch_ref_ple import TorchPleOps
from kyojin_core.backends.torch_rocm import TorchRocmBackend
from kyojin_core.backends import torch_serve
from kyojin_core.engine.ngram_hash import ple_advance, ple_ids_np
from kyojin_core.graph.ple_block import stage_round
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
from kyojin_core.spec.heads.mtp_head import PackMTPHead
from kyojin_core.spec.state_iface import PleStatic

from tests.spec.test_mtp_gqa_drafter import CFG, D, V, hid, weights


class _StubGraphFn:
    """CPU drop-in for GraphFn: records capture calls, pool, and replays fn() after 2 runs."""

    instances = []

    def __init__(self, fn, caps, warmup=1, states=None, pool=None):
        self.fn = fn
        self.caps = caps
        self.states = states
        self.pool = pool
        self.runs = 0
        self.last_out = None
        _StubGraphFn.instances.append(self)

    def settled(self):
        return self.runs >= 2

    def run(self):
        self.runs += 1
        out = self.fn()
        self.last_out = out
        return out


# ---------------------------------------------------------------------------
# 1. TorchRocmBackend.plan_weights: mixed K-quant / IQ4_XS across gate/up/down
# ---------------------------------------------------------------------------

def test_rocm_plan_weights_accepts_mixed_kq_gate_up_down():
    be = TorchRocmBackend("cpu")
    be._graph_multi_ok = True
    w = {
        "emb": types.SimpleNamespace(fmt="bf16", shape=(100, 16)),
        "g": types.SimpleNamespace(fmt="q4_k", shape=(512, 1536, 1536)),
        "u": types.SimpleNamespace(fmt="q5_k", shape=(512, 1536, 1536)),
        "d": types.SimpleNamespace(fmt="iq4_xs", shape=(512, 1536, 1536)),
    }
    g = types.SimpleNamespace(nodes=[
        types.SimpleNamespace(block="embed", state=None, params={}, weights={"table": "emb"}),
        types.SimpleNamespace(block="moe_experts", state=None, params={"act": "swiglu"}, weights={"gate": "g", "up": "u", "down": "d"}),
    ])
    be.plan_weights(g, w.get)
    assert be._weights_graph_ok is True


def test_rocm_plan_weights_rejects_unaligned_up_or_non_kq():
    be = TorchRocmBackend("cpu")
    w_bad_shape = {
        "g": types.SimpleNamespace(fmt="q4_k", shape=(64, 512, 512)),
        "u": types.SimpleNamespace(fmt="q5_k", shape=(64, 300, 512)),
        "d": types.SimpleNamespace(fmt="q4_k", shape=(64, 512, 512)),
    }
    g = types.SimpleNamespace(nodes=[
        types.SimpleNamespace(block="moe_experts", state=None, params={"act": "swiglu"}, weights={"gate": "g", "up": "u", "down": "d"}),
    ])
    be.plan_weights(g, w_bad_shape.get)
    assert be._weights_graph_ok is False

    be2 = TorchRocmBackend("cpu")
    w_bad_fmt = {
        "g": types.SimpleNamespace(fmt="q4_k", shape=(64, 512, 512)),
        "u": types.SimpleNamespace(fmt="bf16", shape=(64, 512, 512)),
        "d": types.SimpleNamespace(fmt="q4_k", shape=(64, 512, 512)),
    }
    be2.plan_weights(g, w_bad_fmt.get)
    assert be2._weights_graph_ok is False


# ---------------------------------------------------------------------------
# 2. torch_serve._mtp_gguf_roles: MTP linears + native-capturable KQ experts
# ---------------------------------------------------------------------------

def test_mtp_gguf_roles_keeps_native_kq_and_excludes_bf16(monkeypatch):
    from kyojin_core.graph import builders

    fake_mg = types.SimpleNamespace(
        config={"mtp_input": {"fc": "mtp.fc_embedding.weight", "fc_hidden": "mtp.fc_hidden.weight"}},
        nodes=[
            types.SimpleNamespace(block="linear", params={}, weights={"w": "mtp.layers.0.attn.q.weight"}),
            types.SimpleNamespace(
                block="moe_experts",
                params={"act": "swiglu", "beta": 0.0},
                weights={"gate": "mtp.e.g", "up": "mtp.e.u", "down": "mtp.e.d"},
            ),
        ],
    )
    monkeypatch.setattr(builders, "build_mtp", lambda cfg, ws: fake_mg)

    ws_kq = {
        "mtp.fc_embedding.weight": types.SimpleNamespace(fmt="q6_k", shape=(256, 256)),
        "mtp.fc_hidden.weight": types.SimpleNamespace(fmt="q6_k", shape=(256, 256)),
        "mtp.layers.0.attn.q.weight": types.SimpleNamespace(fmt="q4_k", shape=(256, 256)),
        "mtp.e.g": types.SimpleNamespace(fmt="q4_k", shape=(64, 512, 512)),
        "mtp.e.u": types.SimpleNamespace(fmt="q5_k", shape=(64, 512, 512)),
        "mtp.e.d": types.SimpleNamespace(fmt="iq4_xs", shape=(64, 512, 512)),
    }
    graph = types.SimpleNamespace(config={"arch": "qwen4exp"}, nodes=[])

    lin, non_lin, exps = torch_serve._mtp_gguf_roles(ws_kq, graph, raw_expert_fmts=("q4_k", "q5_k", "iq4_xs"), fq_ok=True)
    assert {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.layers.0.attn.q.weight"} <= lin
    assert set(exps) == {"mtp.e.g", "mtp.e.u", "mtp.e.d"}
    assert not non_lin.intersection(lin)

    # When fq_ok=False, KQ MTP experts must NOT be collected as raw stacks.
    _, _, exps_nofq = torch_serve._mtp_gguf_roles(ws_kq, graph, raw_expert_fmts=("q4_k", "q5_k", "iq4_xs"), fq_ok=False)
    assert exps_nofq == []

    # When MTP experts are bf16 (e.g. Hy4 nextn), they must NEVER be routed into raw LazyStack.
    ws_bf16 = dict(ws_kq)
    ws_bf16["mtp.e.g"] = types.SimpleNamespace(fmt="bf16", shape=(64, 512, 512))
    _, _, exps_bf16 = torch_serve._mtp_gguf_roles(ws_bf16, graph, raw_expert_fmts=("q4_k", "q5_k", "iq4_xs", "bf16"), fq_ok=True)
    assert exps_bf16 == []


# ---------------------------------------------------------------------------
# 3. PackMTPDrafter: graph-path propose_conf / extend_conf / warmup / guards
# ---------------------------------------------------------------------------

def test_pack_mtp_graph_conf_and_extend_parity(monkeypatch):
    from kyojin_core.backends.cuda import graph_decode

    _StubGraphFn.instances.clear()
    monkeypatch.setattr(graph_decode, "GraphFn", _StubGraphFn)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    W = weights(7)
    depth, ext, chunk = 3, 5, 2

    dr_e = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=False)
    dr_e.ext = ext

    dr_g = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=True)
    dr_g.ext = ext

    seq = [1, 2, 3, 4, 5, 6]
    dr_e.reset(seq)
    dr_g.reset(seq)
    H0 = torch.cat([hid(seq[j], j) for j in range(len(seq))])
    dr_e.feed(H0)
    dr_g.feed(H0)
    dr_e.push([7])
    dr_g.push([7])

    assert dr_g.hdtype == H0.dtype

    d_e, p_e = dr_e.propose_conf(depth)
    d_g, p_g = dr_g.propose_conf(depth)
    assert d_g == d_e
    assert p_g == pytest.approx(p_e, rel=1e-6, abs=1e-6)

    # Verify packed both [2, depth] float32 was produced INSIDE the captured fn()
    gf_c, b_c = dr_g._g[("c", len(seq))]
    assert gf_c.pool == dr_g._capture_pool
    assert gf_c.last_out[0].shape == (2, depth)
    assert gf_c.last_out[0].dtype == torch.float32
    assert b_c.meta.shape == (2 * len(seq) + max(1, depth - 1),)
    assert b_c.hboth.shape == (2, depth)

    # Verify extend_conf across multiple chunks (2 + 2 + 1 = 5) matches eager exactly
    e_all_d, e_all_p = dr_e.extend_conf(ext)
    g_all_d, g_all_p = [], []
    while True:
        dn, pn = dr_g.extend_conf(min(chunk, ext - len(g_all_d)))
        if not dn:
            break
        g_all_d.extend(dn)
        g_all_p.extend(pn)
    assert g_all_d == e_all_d
    assert g_all_p == pytest.approx(e_all_p, rel=1e-6, abs=1e-6)
    assert ("x", 2) in dr_g._g and ("x", 1) in dr_g._g
    assert dr_g._g[("x", 2)][0].pool == dr_g._capture_pool

    # Warmup settles both the full chunk (2) and the remainder (1) extend graphs
    dr_g.warmup(p=16)
    assert dr_g._g[("x", 2)][0].settled()
    assert dr_g._g[("x", 1)][0].settled()
    assert dr_g._g[("c", 1)][0].settled()


def test_pack_mtp_guards_qsa_r8_env_disable_and_state_caps(monkeypatch):
    W = weights(11)

    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=2, graph=True)
    # QSA R > 8 guard & state_caps tracking for blk_k/_trec and pk/_grec
    dr.m.state["qsa"] = {"blk_k": torch.zeros(4, 2, 8), "tail_k": torch.zeros(4, 2, 8), "_trec": torch.zeros(5, 4, 2, 8)}
    dr.m.state["kpool"] = {"pk": torch.zeros(4, 8), "gt_buf": torch.zeros(4, 8), "_grec": torch.zeros(3, 4, 8)}
    assert dr._can_graph_rows(8) is True
    assert dr._can_graph_rows(9) is False

    def caps():                                                      # (pool rows, record rows, the score window: 0 = the whole buffer)
        return {c[0]: (c[1], c[2][0], c[3]) for c in dr._state_caps() if c[0] in ("blk_k", "pk")}
    assert caps() == {"blk_k": (4, 5, 0), "pk": (4, 3, 0)}
    was = dr._state_caps()
    old = dr.m.state["kpool"]["_grec"]
    dr.m.state["kpool"]["_grec"] = old.clone()
    assert dr._state_caps() != was                                   # same rows, new record buffer: the graph reads it by pointer
    dr.m.state["kpool"]["_qcap"] = 2
    assert caps()["pk"] == (4, 3, 2)                       # a window change recaptures the head graph

    # Dtype change rebuilds _graph_conf entry cleanly
    dr.m.state.pop("qsa")
    dr.m.state.pop("kpool")
    _, b1 = dr._graph_conf(2, torch.float32)
    assert b1.h.dtype == torch.float32
    _, b2 = dr._graph_conf(2, torch.bfloat16)
    assert b2.h.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 4. HcQsaMoeMTP caches _hw across forward calls
# ---------------------------------------------------------------------------

def test_hc_qsa_moe_mtp_caches_hnorm_weight():
    from tests.spec.test_hc_qsa_moe_mtp_batch import CFG as HC_CFG, D as HC_D, weights as hc_weights

    m = PackMTPHead(TorchRef(), hc_weights(0), HC_CFG, "hc_qsa_moe")
    H = torch.randn(2, HC_D)
    toks = torch.tensor([1, 2], dtype=torch.long)
    pos = torch.tensor([0, 1], dtype=torch.long)
    lg1, y1 = m.forward(toks, H, pos)
    assert m._hw is not None
    hw_ref = m._hw

    # Second forward reuses exact cached _hw tensor
    m.reset()
    lg2, y2 = m.forward(toks, H, pos)
    assert m._hw is hw_ref
    assert torch.allclose(lg1, lg2, atol=1e-6)
    assert torch.allclose(y1, y2, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. TorchRef.linear _W16 capture guard
# ---------------------------------------------------------------------------

def test_torch_ref_linear_w16_skips_sync_under_capture(monkeypatch):
    be = TorchRef()
    x = torch.randn(4, 16, dtype=torch.float16)
    w = torch.randn(12, 16, dtype=torch.bfloat16)

    called = {"isfinite": 0}
    orig_isfinite = torch.isfinite

    def spy_isfinite(t):
        called["isfinite"] += 1
        return orig_isfinite(t)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch, "isfinite", spy_isfinite)

    y_cap = be.linear(x, weight=w)
    assert called["isfinite"] == 0

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    y_eager = be.linear(x, weight=w)
    assert torch.allclose(y_cap, y_eager, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 6. TorchRef PLE pure-NumPy host prepare: parity + zero tensor sync hooks
# ---------------------------------------------------------------------------

def _ref_ple_ids_torch(hist, T, *, ngram_size, heads_per_ngram, eos_token_id, layer_multipliers, head_vocab_sizes, head_offsets):
    L = hist.shape[0]
    pos_h = torch.arange(L, dtype=torch.int64)
    eos_pos = torch.where(hist == int(eos_token_id), pos_h, torch.full_like(pos_h, -1))
    prev_eos_inc = torch.cummax(eos_pos, 0).values
    prev_eos = torch.cat([torch.tensor([-1], dtype=torch.int64), prev_eos_inc[:-1]], 0)
    pos_in_seg = pos_h - (prev_eos + 1)
    shifted = [hist]
    for sh in range(1, int(ngram_size)):
        src = (pos_h - sh).clamp(min=0)
        valid = (pos_in_seg >= sh) & ((pos_h - sh) >= 0)
        shifted.append(torch.where(valid, hist[src], torch.full_like(hist, int(eos_token_id))))
    mult = layer_multipliers.to(torch.int64).reshape(-1)
    sizes = head_vocab_sizes.to(torch.int64).reshape(-1)
    offs = head_offsets.to(torch.int64).reshape(-1)
    blocks = []
    for ng in range(2, int(ngram_size) + 1):
        st_h = (ng - 2) * int(heads_per_ngram)
        en_h = st_h + int(heads_per_ngram)
        mixed = shifted[0] * mult[0]
        for p_i in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p_i] * mult[p_i])
        m_tail = mixed[-T:]
        blocks.append((m_tail[:, None] % sizes[None, st_h:en_h]) + offs[None, st_h:en_h])
    return torch.cat(blocks, -1)


def test_ple_ids_np_parity_with_overflow_and_zero_tensor_syncs(monkeypatch):
    # Include huge 64-bit multipliers that trigger signed int64 overflow & negative hashes
    mult = torch.tensor([2654435761 * (1 << 31), 2246822519 * (1 << 31), 3266489917 * (1 << 30), 668265263 * (1 << 31)], dtype=torch.int64)
    sizes = torch.tensor([997, 1009, 1013, 1019, 1021, 1031], dtype=torch.int64)
    offs = torch.tensor([0, 1000, 2100, 3200, 4300, 5400], dtype=torch.int64)
    kw = dict(ngram_size=4, heads_per_ngram=2, eos_token_id=1, layer_multipliers=mult, head_vocab_sizes=sizes, head_offsets=offs)

    g = torch.Generator().manual_seed(42)
    hist = torch.randint(0, 50000, (32,), generator=g, dtype=torch.int64)
    hist[[0, 7, 15, 16, 29]] = 1
    ref = _ref_ple_ids_torch(hist, 8, **kw)
    hp = dict(ngram_size=4, heads_per_ngram=2, eos=1, mult=mult.numpy(), sizes=sizes.numpy(), offs=offs.numpy())
    got = torch.from_numpy(ple_ids_np(hist.numpy(), 8, **hp))
    assert torch.equal(got, ref)

    # Simulate SSD trellis table + steady-state spec rounds with rewind under spec_round_prof hooks
    class _SsdTab:
        def read(self, ids):
            ids = np.asarray(ids, dtype=np.int64)
            return {"weight": np.zeros((ids.size, 8), dtype=np.uint8)}

    state = {"conv": torch.zeros(4, 4), "_crec": torch.zeros(6, 4, 4)}
    tab = _SsdTab()
    ple = PleStatic()
    assert ple.matches(state) is False

    # Warm round 0 (initializes hash cache & buffers)
    stage_round(TorchPleOps("cpu"), [[(state, tab, ple_advance(state, [10, 20, 30, 40], hp)[0])]])
    assert ple.matches(state) is True
    stage_ref = state["_stage_m"][4]

    # Hook Tensor.item/tolist/cpu/numpy just like tools/spec_round_prof.py:111
    hits = []
    for nm in ("item", "tolist", "cpu", "numpy"):
        orig = getattr(torch.Tensor, nm)
        monkeypatch.setattr(torch.Tensor, nm, lambda self, *a, _nm=nm, _orig=orig, **k: (hits.append(_nm), _orig(self, *a, **k))[1])

    for step in range(4):
        snap, last = ple.snapshot_light(state), state["toks"][-1]
        stage_round(TorchPleOps("cpu"), [[(state, tab, ple_advance(state, [100 + step, 200 + step, 300 + step, 400 + step], hp)[0])]])
        assert state["_stage_m"][4] is stage_ref
        assert ple.rewind(state, snap, keep=2) is True
        assert state["toks"][-3:].tolist() == [last, 100 + step, 200 + step] and state["ntok"] == snap["ntok"] + 2

    assert hits == [], f"Unexpected Tensor host calls in steady-state PLE prepare+rewind: {hits}"
