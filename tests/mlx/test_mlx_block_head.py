"""MLX block draft head (ERNIE DSpark) on tiny shapes, mx.cpu, no pack, no torch: the REAL build_block_draft graphs through the Executor on MLXBackend (mx dense stand-in for the packed experts), window cut / restore / sync properties of BlockHead, and the MLX lone wave driven by a head drafter == plain greedy (toy target that also emits taps)."""
from kyojin_core.engine.state_iface import DraftDiskState
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
os.environ["KYOJIN_MAC_SPEC"] = "1"
mx.set_default_device(mx.cpu)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.spec.heads.block_head import bind_block_head, has_head, tap_names  # noqa: E402
from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter  # noqa: E402
from kyojin_core.spec.heads.pack_heads import graph_block_head  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph.builders.hc_hybrid import build_block_draft  # noqa: E402
from kyojin_core.weights.hc_hybrid_hf import legacy_name  # noqa: E402

NS, RANK, BLOCK, NOISE, WIN = 3, 8, 4, 5, 16                                   # 3 stages = the builder default (config has no stage-count key)
BASE = json.load(open(os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")))
SMALL = dict(num_hidden_layers=6, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
             hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
             hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
             intermediate_size=32, vocab_size=96, compress_ratios=[128, 128, -2, 128, 128, -2])


def _situ(g, u, beta, lb):
    from kyojin_core.graph.block_math import glu_act
    from kyojin_core.graph.ops import get_ops
    return glu_act(get_ops("mlx"), g, u, "situ", beta, lb)


@pytest.fixture(autouse=True)
def toy_dims(monkeypatch):
    """the builder only accepts the real ERNIE dims (43 layers, 4096, head 512...): the tiny config lifts those range checks, nothing else"""
    from kyojin_core.graph import config_strict
    monkeypatch.setattr(config_strict, "RANGE_CHECKS", False)


def base_cfg():
    c = dict(BASE)
    c.update(SMALL)
    c.pop("dspark_block_size", None)                                                  # no head in the plain config
    return c


def cfg():
    c = base_cfg()
    c.update(dspark_block_size=BLOCK, dspark_markov_rank=RANK, dspark_noise_token_id=NOISE, dspark_target_layer_ids=[3, 4, 5], sliding_window=WIN)
    return c


class Experts:
    """stand-in of the packed EXL3 experts object (called as experts(x, sel, w), `packed`): dense SiTU experts in mx"""
    packed = True

    def __init__(self, w1, w2, w3, beta, lb):
        self.w1, self.w2, self.w3, self.beta, self.lb = w1, w2, w3, beta, lb

    def __call__(self, x, sel, w):
        sel_np = np.array(sel)
        out = []
        for r in range(x.shape[0]):
            acc = mx.zeros((self.w2.shape[1],), mx.float32)
            for j in range(sel_np.shape[1]):
                e = int(sel_np[r, j])
                a = _situ(x[r] @ self.w1[e].T, x[r] @ self.w3[e].T, self.beta, self.lb)
                acc = acc + w[r, j].astype(mx.float32) * (a @ self.w2[e].T)
            out.append(acc)
        return mx.stack(out).astype(x.dtype)


def head_weights(c, seed=0):
    """the family resolver's names: target embed / head + stage layers.{n + i}.* + dspark.*  -> mx arrays (numpy-seeded); looked up by the
    builder's names through weights/hc_hybrid_hf.legacy_name (stage mtp.{i}, experts moe.experts.*)"""
    D, V, hc, n, H, hd = c["hidden_size"], c["vocab_size"], c["hc_mult"], c["num_hidden_layers"], c["num_attention_heads"], c["head_dim"]
    G, OL, QL, E, LAT, FF = c["o_groups"], c["o_lora_rank"], c["q_lora_rank"], c["n_routed_experts"], c["moe_latent_size"], c["moe_intermediate_size"]
    g = np.random.default_rng(seed)
    cache = {}

    def r(*s, sc=0.15):
        return mx.array((g.normal(size=s) * sc).astype(np.float32))

    def one(s):
        return mx.array((1 + g.normal(size=s) * 0.05).astype(np.float32))

    def stage(i):
        L = f"layers.{n + i}"
        t = {"input_norm.weight": one((D,)), "post_norm.weight": one((D,)), "attn.q_a.weight": r(QL, D), "attn.q_a_norm.weight": one((QL,)), "attn.vha_U": r(H, 2, sc=0.3),
             "attn.vha_V": r(H, 2, sc=0.3), "moe.fc1": r(LAT, D), "moe.fc2": r(D, LAT), "moe.latent_norm.weight": one((LAT,)), "moe.shared.gate": r(FF * 2, D),
             "moe.shared.up": r(FF * 2, D), "moe.shared.down": r(D, FF * 2), "moe.router": r(2 * E, D), "moe.bias": r(E), "moe.scale": one((E,)), "attn.sinks": r(H),
             "attn.o_b.weight": r(D, G * OL), "attn.q_b.weight": r(H * hd, QL), "attn.gate.weight": r(G * OL, QL), "attn.kv.weight": r(hd, D), "attn.kv_norm.weight": one((hd,)),
             "attn.o_a.weight": r(G * OL, H * hd // G), "hc.attn.fn": r((2 + hc) * hc, hc * D, sc=0.05), "hc.attn.base": r((2 + hc) * hc, sc=0.1), "hc.attn.scale": mx.array([0.5, 0.5, 0.5]),
             "hc.ffn.fn": r((2 + hc) * hc, hc * D, sc=0.05), "hc.ffn.base": r((2 + hc) * hc, sc=0.1), "hc.ffn.scale": mx.array([0.5, 0.5, 0.5])}
        ex = Experts(r(E, FF, LAT, sc=0.2), r(E, LAT, FF, sc=0.2), r(E, FF, LAT, sc=0.2), float(c["activation_situ_beta"]), float(c["activation_situ_linear_beta"]))
        t["moe.w1"] = t["moe.w2"] = t["moe.w3"] = ex
        return {f"{L}.{k}": v for k, v in t.items()}
    fixed = {"embed.weight": r(V, D, sc=1.0), "head.weight": r(V, D, sc=0.3), "dspark.main_proj.weight": r(D, len(c["dspark_target_layer_ids"]) * D),
             "dspark.main_norm.weight": one((D,)), "dspark.norm.weight": one((D,)), "dspark.head_hc.fn": r(hc, hc * D, sc=0.05), "dspark.head_hc.base": r(hc, sc=0.1),
             "dspark.head_hc.scale": mx.array([1.0]), "dspark.markov_w1": r(RANK, V, sc=0.5), "dspark.markov_w2": r(V, RANK, sc=0.5)}
    for i in range(NS):
        fixed.update(stage(i))
    cache.update(fixed)
    return lambda name: cache[legacy_name(name, n)]


def mlx_head(c, w):
    return bind_block_head(c, build_block_draft(dict(c)), MLXBackend(), w, new_state, kind="mlx"), w


def rand_taps(c, n, seed):
    return mx.array((np.random.default_rng(seed).normal(size=(n, 3 * c["hidden_size"])) * 0.5).astype(np.float32))


def test_has_head_and_taps():
    c = cfg()
    assert has_head(c) and tap_names(c) == ("l3.out", "l4.out", "l5.out")
    assert not has_head(base_cfg())


def test_draft_restores_state_and_chain():
    c = cfg()
    w = head_weights(c)
    head, wm = mlx_head(c, w)
    st = head.new_state()
    head.observe(st, rand_taps(c, 6, 1))
    before = {k: {a: np.array(b) for a, b in v.items()} for k, v in st.states.items()}
    d = head.draft(st, 11, 6, BLOCK)
    assert len(d) == BLOCK and d == head.draft(st, 11, 6, BLOCK)                       # scratch rows never stay: same call, same drafts
    for k, v in st.states.items():
        assert set(v) == set(before[k])
        for a in v:
            np.testing.assert_array_equal(np.array(v[a]), before[k][a])
    assert head.draft(st, 11, 5, 3) == [] and head.draft(st, 11, 6, 0) == []           # out of sync / depth 0
    assert head.draft(st, 11, 6, 2) == d[:2]
    head._bind(st)                                                                    # the chain is base + markov: recompute it by hand
    base = head.dr.run(tokens=mx.array([11] + [NOISE] * (BLOCK - 1), dtype=mx.int32), pos=mx.arange(6, 6 + BLOCK, dtype=mx.int32))["logits"].astype(mx.float32)
    w1, w2, prev, exp = np.array(wm("dspark.markov_w1")), np.array(wm("dspark.markov_w2")), 11, []
    for k in range(BLOCK):
        prev = int((np.array(base[k]) + w2 @ w1[:, prev]).argmax())
        exp.append(prev)
    assert exp == d


def test_observe_chunking_and_window_cut_are_exact():
    c = cfg()
    head, _ = mlx_head(c, head_weights(c))
    N = 3 * WIN + 5                                                                   # longer than the window: the old rows are skipped
    taps = rand_taps(c, N, 2)
    a, b = head.new_state(), head.new_state()
    head.observe(a, taps)                                                             # one call, cut to the last WIN rows
    head.window = 10 ** 6                                                             # no cut: every row goes through the ctx graph, in odd chunks
    for s, e in ((0, 7), (7, 8), (8, 40), (40, N)):
        head.observe(b, taps[s:e])
    head.window = WIN
    assert a.n_ctx == b.n_ctx == N
    for t in range(3):
        assert head.draft(a, 3 + t, N, BLOCK) == head.draft(b, 3 + t, N, BLOCK)
    with pytest.raises(ValueError):
        head.observe(a, taps[:2], pos0=N + 3)


def test_block_drafter_protocol():
    c = cfg()
    d = graph_block_head("mlx", c, MLXBackend(), head_weights(c), new_state).new()
    taps = rand_taps(c, 5, 3)
    d.reset([1, 2, 3, 4, 5, 6])                                                       # anchor 6 at position 5
    assert d.propose(3) == []                                                         # nothing fed yet: out of sync -> no draft (never a wrong-position draft)
    d.feed(taps)
    d.push([])                                                                        # anchor still at position 5 = n_ctx
    assert len(d.propose(3)) == 3
    d.push([7])                                                                       # anchor moves to position 6, its features not fed yet
    assert d.propose(2) == []
    d.feed(taps[:1])
    assert len(d.propose(2)) == 2


def test_head_factory_binds_head_only_when_the_pack_has_one():
    c = cfg()
    d = graph_block_head("mlx", c, MLXBackend(), head_weights(c), new_state).new()
    assert isinstance(d, FixedDepthDrafter) and d.head.block == BLOCK and d.name == "mtp"
    assert not has_head(base_cfg()) and has_head(c)                                # the gate that decides whether a head is bound at all (no head keys: n-gram CopyDrafter)


# ---- driver: the production lone wave + head drafter == plain greedy, taps fed for the kept rows only ---------------------------------------------------------------------------------------------

V, D = 40, 12


class ToyTarget:
    """tiny causal 'model' (running sum state): logits depend on the whole prefix, so a wrong rewind or a wrong feed shows. Emits its hidden rows as the captured taps."""
    def __init__(self):
        r = np.random.default_rng(5)
        self.E, self.Wo = mx.array(r.normal(size=(V, D)).astype(np.float32)), mx.array(r.normal(size=(D, V)).astype(np.float32))
        self.state, self.hook = {"h": {}}, None
        self.capture, self.captured = set(), {}

    def run(self, tokens, pos, head_rows="last"):
        st = self.state["h"]
        e = self.E[tokens]
        cs = st.get("sum", mx.zeros((D,), mx.float32))[None] + mx.cumsum(e, axis=0)
        st["sum"] = cs[-1]
        h = mx.tanh(cs / 7.0 + e)
        for o in self.capture:
            self.captured[o] = h
        lg = h @ self.Wo
        return {"logits": lg if head_rows == "all" else lg[-1:]}


class OracleHead(DraftDiskState):
    """stand-in head: proposes the target's own continuation (every third call a wrong token); checks it is fed every kept position, in order, and nothing else"""
    name, needs_taps = "mtp", True

    def __init__(self, oracle):
        self.oracle, self.ids, self.fed, self.calls = oracle, [], 0, 0

    def reset(self, ids): self.ids, self.fed = list(ids), 0
    def push(self, t): self.ids += list(t)

    def feed(self, taps, pos0=None):
        assert pos0 in (None, self.fed) and taps.shape[1] == 3 * D
        self.fed += int(taps.shape[0])

    def propose(self, depth):
        assert self.fed == len(self.ids) - 1                                          # in sync: every kept position fed, the anchor not yet
        self.calls += 1
        n = len(self.ids)
        return [t if (self.calls % 3) else (t + 1) % V for t in self.oracle[n:n + depth]]


def test_lone_wave_with_head_drafter():
    from tests.mlx.test_mlx_spec_rewind import serve
    stepper = lambda: Stepper(ToyTarget(), chunk=5, compile=False, aux=("a", "b", "c"))
    st = stepper()
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    lg = st.prefill(ids)
    nxt, ref = int(mx.argmax(lg[-1]).item()), []
    for _ in range(30):
        ref.append(nxt)
        nxt = int(mx.argmax(st.step([nxt])[0][-1]).item())
    head = OracleHead(ids + ref)
    out, s, _ = serve(stepper(), ids, 30, head, 3)
    assert out == ref
    assert s["accepted"] > 0 and s["rewinds"] > 0 and head.calls > 5, (s, head.calls)
