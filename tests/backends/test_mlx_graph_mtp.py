"""F17 / V1 kyojin-mac parity: the Qwen3.5 MTP head (`mtp.*`) bound by the MLX generic engine through the registered MTP layer graph
(graph/builders/hf_hybrid.build_qwen3_5_mtp + spec/heads/mtp_head). mx.cpu, random toy weights, no checkpoint, no torch.
  * the layer graph == V1's Mtp (kyojin_mlx/qspec.py: mlx_lm qwen3_5.DecoderLayer, norms + 1) on the same pairs
  * pairing (ids[j + 1], h_j) at position j, chain rows rewound, incremental feed == one-shot
  * the engine binds it for a qwen3_5 pack with mtp.* and serves greedy tokens identical to plain decode"""
from kyojin_core.engine.state_iface import DraftDiskState
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.spec.heads import mtp_head as MH, paired_mtp as GM  # noqa: E402

@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """goldens vs V1's Mtp module run in fp32 at 2e-4: pinned to the fp32 stream arm (KYOJIN_MLX_STREAM=fp32); the fp16 default is covered by tests/mlx/test_mlx_stream_*.py"""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


V, D, F, NH, NKV, HD = 64, 32, 48, 4, 2, 8
NK, NV, DK, DV, CK = 2, 4, 8, 8, 4
CFG = dict(model_type="qwen3_5", num_hidden_layers=4, hidden_size=D, rms_norm_eps=1e-6, head_dim=HD, num_attention_heads=NH, num_key_value_heads=NKV,
           linear_conv_kernel_dim=CK, linear_num_key_heads=NK, linear_num_value_heads=NV, linear_key_head_dim=DK, linear_value_head_dim=DV, vocab_size=V,
           full_attention_interval=4, rope_theta=1e4, partial_rotary_factor=0.5, attn_output_gate=True, intermediate_size=F, mtp_num_hidden_layers=1)
MTP_HF = {"mtp.fc.weight": (D, 2 * D), "mtp.pre_fc_norm_embedding.weight": (D,), "mtp.pre_fc_norm_hidden.weight": (D,), "mtp.norm.weight": (D,),
          "mtp.layers.0.input_layernorm.weight": (D,), "mtp.layers.0.post_attention_layernorm.weight": (D,),
          "mtp.layers.0.self_attn.q_proj.weight": (2 * NH * HD, D), "mtp.layers.0.self_attn.k_proj.weight": (NKV * HD, D),
          "mtp.layers.0.self_attn.v_proj.weight": (NKV * HD, D), "mtp.layers.0.self_attn.o_proj.weight": (D, NH * HD),
          "mtp.layers.0.self_attn.q_norm.weight": (HD,), "mtp.layers.0.self_attn.k_norm.weight": (HD,),
          "mtp.layers.0.mlp.gate_proj.weight": (F, D), "mtp.layers.0.mlp.up_proj.weight": (F, D), "mtp.layers.0.mlp.down_proj.weight": (D, F)}


class W(dict):
    """canonical-name weight source (the MlxPackWeights surface the engine uses: W(name), name in W, names())"""
    def __call__(self, n):
        return self.get(n)

    def names(self):
        return list(self)

    def release_source(self):
        pass


def _canon(hf):
    from kyojin_core.weights.names import load_table
    tab = load_table("qwen3_5")
    return tab.map("hf", hf) or hf


def _weights(seed=0, mtp=True):
    rng = np.random.default_rng(seed)
    r = lambda *s: (rng.normal(size=s) * 0.3).astype(np.float32)
    C = 2 * NK * DK + NV * DV
    shapes = {"embed.weight": (V, D), "head.weight": (V, D), "final_norm.weight": (D,)}
    for i in range(4):
        L = f"layers.{i}"
        shapes.update({f"{L}.attn_norm.weight": (D,), f"{L}.ffn_norm.weight": (D,), f"{L}.mlp.gate.weight": (F, D), f"{L}.mlp.up.weight": (F, D), f"{L}.mlp.down.weight": (D, F)})
        if i < 3:
            shapes.update({f"{L}.gdn.qkv.weight": (C, D), f"{L}.gdn.z.weight": (NV * DV, D), f"{L}.gdn.a.weight": (NV, D), f"{L}.gdn.b.weight": (NV, D),
                           f"{L}.gdn.conv.weight": (C, CK), f"{L}.gdn.A_log": (NV,), f"{L}.gdn.dt_bias": (NV,), f"{L}.gdn.norm.weight": (DV,), f"{L}.gdn.o.weight": (D, NV * DV)})
        else:
            shapes.update({f"{L}.attn.q.weight": (2 * NH * HD, D), f"{L}.attn.k.weight": (NKV * HD, D), f"{L}.attn.v.weight": (NKV * HD, D),
                           f"{L}.attn.o.weight": (D, NH * HD), f"{L}.attn.q_norm.weight": (HD,), f"{L}.attn.k_norm.weight": (HD,)})
    raw = {n: (r(*s) * 0.1 if n.endswith("norm.weight") else r(*s)) for n, s in shapes.items()}
    hf = {}
    if mtp:
        hf = {n: (r(*s) * 0.1 if len(s) == 1 else r(*s)) for n, s in MTP_HF.items()}
        raw.update({_canon(n): v for n, v in hf.items()})
    return W({n: mx.array(v) for n, v in raw.items()}), hf, raw


def _v1_mtp(hf, raw, quant_bits=0, group=64):
    """V1 kyojin_mlx/qspec.py Mtp + load_mtp + mtp_rows, verbatim math (mlx_lm qwen3_5.DecoderLayer, 1-D weights + 1); quant_bits: load_mtp's fp16 cast +
    nn.quantize(group 64) (served V1: q35mlx.enable_mtp, quant_bits=4)"""
    import mlx.nn as nn
    from mlx_lm.models import qwen3_5 as Q
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import KVCache
    args = Q.TextModelArgs(model_type="qwen3_5_text", hidden_size=D, intermediate_size=F, num_hidden_layers=4, num_attention_heads=NH, rms_norm_eps=1e-6,
                           vocab_size=V, num_key_value_heads=NKV, linear_num_value_heads=NV, linear_num_key_heads=NK, linear_key_head_dim=DK,
                           linear_value_head_dim=DV, linear_conv_kernel_dim=CK, head_dim=HD, full_attention_interval=4,
                           rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5})

    class Mtp(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_fc_norm_embedding = nn.RMSNorm(D, eps=1e-6)
            self.pre_fc_norm_hidden = nn.RMSNorm(D, eps=1e-6)
            self.fc = nn.Linear(2 * D, D, bias=False)
            self.layer = Q.DecoderLayer(args, args.full_attention_interval - 1)
            self.norm = nn.RMSNorm(D, eps=1e-6)

    m = Mtp()
    m.load_weights([(k[4:].replace("layers.0.", "layer."), mx.array(v + 1.0 if v.ndim == 1 else v)) for k, v in hf.items()], strict=True)
    if quant_bits:
        m.load_weights([(k, v.astype(mx.float16)) for k, v in __import__("mlx.utils", fromlist=["x"]).tree_flatten(m.parameters())])
        nn.quantize(m, group_size=group, bits=quant_bits, class_predicate=lambda _, mod: isinstance(mod, nn.Linear) and mod.weight.shape[-1] % group == 0)
    cache = KVCache()
    emb, head = mx.array(raw["embed.weight"]), mx.array(raw["head.weight"])

    def rows(toks, hid):
        e = m.pre_fc_norm_embedding(emb[mx.array(toks)][None])
        x = m.fc(mx.concatenate([e, m.pre_fc_norm_hidden(hid[None])], axis=-1))
        y = m.layer(x, mask=create_attention_mask(x, cache), cache=cache)
        return m.norm(y)[0]
    rows.module = m
    return rows, cache, (lambda y: int(mx.argmax(y[-1:] @ head.T, axis=-1).item()))


def _head(w):
    return MH.mtp_layer_head("mlx", CFG, MLXBackend(), w)


def test_binder_sees_the_mtp_layer_only_with_its_weights():
    w, _, _ = _weights()
    assert MH.mtp_graph(CFG, w).config["mtp_input"].get("tap", "hn") == "hn"
    w2, _, _ = _weights(mtp=False)
    assert MH.mtp_graph(CFG, w2) is None
    w.pop("mtp.fc.weight")
    assert MH.mtp_graph(CFG, w) is None
    assert MH.mtp_graph(dict(CFG, model_type="qwen3_moe"), _weights()[0]) is None      # no registered MTP layer for that trunk


def test_pairs_are_next_token_with_this_hidden_and_the_chain_is_rewound():
    w, _, _ = _weights()
    hd = _head(w)
    seen = []
    fill, step = hd.rows, hd.lanes

    def note(toks, h, pos0):
        t = [int(x) for x in (toks.tolist() if isinstance(toks, mx.array) else toks)]
        seen.append((t, [round(float(v), 3) for v in np.array(h[:, 0])], pos0))

    def rows(ex, toks, h, pos0, fill_=fill, **kw):
        note(toks, h, pos0)
        return fill_(ex, toks, h, pos0, **kw)

    def lanes(group, toks, h, pos, *a):
        note(toks, h, pos[0])
        return step(group, toks, h, pos, *a)
    hd.rows, hd.lanes = rows, lanes
    dr = GM.ConfMtpDrafter(hd)
    ids = [5, 6, 7, 8, 9]
    taps = mx.array(np.arange(5, dtype=np.float32)[:, None].repeat(D, 1) * 0.01)     # h_j encodes j
    dr.reset(ids)
    dr.feed(taps, 0)                                                       # prompt ingestion: pairs j = 0..3 (ids[4] known), h_4 stays pending
    assert seen == [([6, 7, 8, 9], [0.0, 0.01, 0.02, 0.03], 0)]
    dr.push([11])                                                          # the target's first token (position 5)
    d = dr.propose(3)
    assert len(d) == 3 and seen[1] == ([11], [0.04], 4)                    # pair 4 = (ids[5], h_4)
    assert [s[2] for s in seen[2:]] == [5, 6] and seen[2][0] == [d[0]] and seen[3][0] == [d[1]]
    assert dr.mv == 5                                                      # only the 5 verified pairs stay committed


def test_incremental_feed_equals_one_shot():
    w, _, _ = _weights()
    hd = _head(w)
    rng = np.random.default_rng(2)
    ids = [int(t) for t in rng.integers(0, V, 12)]
    taps = mx.array(rng.normal(size=(12, D)).astype(np.float32))
    a = GM.ConfMtpDrafter(hd)
    a.reset(ids[:8])
    a.feed(taps[:4], 0)
    a.feed(taps[4:8], 4)
    a.push(ids[8:9])
    da = a.propose(3)
    a.feed(taps[8:10])                                                     # a round: 2 verified rows (1 draft accepted + the bonus)
    a.push(ids[9:11])
    da2 = a.propose(3)
    b = GM.ConfMtpDrafter(hd)
    b.reset(ids[:10])                                                      # the engine's order: reset(prompt), feed(prompt taps), push(first token)
    b.feed(taps[:10], 0)
    b.push(ids[10:11])
    assert b.propose(3) == da2
    c = GM.ConfMtpDrafter(hd)
    c.reset(ids[:8])
    c.feed(taps[:8], 0)
    c.push(ids[8:9])
    assert c.propose(3) == da


def _engine(w, spec):
    from kyojin_core.backends.mlx_mla import new_state
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.mlx_engine import MlxEngine

    def make():
        mx.set_default_device(mx.cpu)
        be = MLXBackend()
        g = build(CFG, w.names())
        hd = MH.mtp_layer_head("mlx", CFG, be, w) if spec else None
        s = Stepper(Executor(g, be, w, new_state), chunk=8, compile=False, aux=(hd.tap,) if hd else ())
        if hd:
            s.drafter, s.spec_depth, s.tap_window = GM.ConfMtpDrafter(hd), 3, 4096
        return s
    return MlxEngine(make, ctx=200, log=lambda *a: None)


def _serve(eng, ids, n):
    h = eng.submit(ids, max_new=n)
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] != "tok":
            return toks, ev
        toks.append(ev[1])


def test_engine_serves_spec_tokens_identical_to_plain():
    w, _, _ = _weights()
    rng = np.random.default_rng(4)
    prompts = [[int(t) for t in rng.integers(0, V, 21)], [3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4]]
    out = {}
    for spec in (False, True):
        eng = _engine(w, spec)
        eng.start()
        assert eng.ready.wait(120) and eng.load_error is None
        try:
            out[spec] = [_serve(eng, p, 14) for p in prompts]
        finally:
            eng.stop()
    for (tp, _), (ts, ev) in zip(out[False], out[True]):
        assert ts == tp
        assert ev[2].get("spec") == "mtp" and ev[2]["spec_rounds"] > 0, ev[2]


def test_generic_factory_binds_the_mtp_gqa(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    w, _, _ = _weights()
    assert MH.mtp_graph(CFG, w) is not None
    assert MH.mtp_graph(CFG, _weights(mtp=False)[0]) is None


def _write_pack(d, mtp=True):
    """a toy HF qwen3_5 safetensors pack on disk (HF names, the qwen3_5 table maps them), mtp.* in model_mtp.safetensors like the NVFP4 + head repos"""
    import json
    import re
    _, hf, raw = _weights(mtp=mtp)
    body = {}
    hf_rules = json.load(open(os.path.join(os.path.dirname(GM.__file__), "..", "..", "weights", "tables", "qwen3_5.json")))["hf"]
    for canon, v in raw.items():
        if canon.startswith("mtp."):
            continue
        for src, dst in hf_rules:
            pat = "^" + re.escape(dst).replace(re.escape("{L}"), r"(\d+)") + "$"
            m = re.match(pat, canon)
            if m:
                body[src.replace("{L}", m.group(1)) if m.groups() else src] = v
                break
        else:
            raise KeyError(canon)
    os.makedirs(d, exist_ok=True)
    mx.save_safetensors(os.path.join(d, "model.safetensors"), {k: mx.array(v) for k, v in body.items()})
    if mtp:
        mx.save_safetensors(os.path.join(d, "model_mtp.safetensors"), {k: mx.array(v) for k, v in hf.items()})
    json.dump(dict(CFG), open(os.path.join(d, "config.json"), "w"))
    return d


@pytest.mark.parametrize("mtp", [True, False])
def test_generic_stepper_factory_binds_the_pack_head(tmp_path, monkeypatch, mtp):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.delenv("KYOJIN_MAC_SPEC", raising=False)
    monkeypatch.delenv("KYOJIN_SPEC_DEPTH", raising=False)
    pack = _write_pack(str(tmp_path / "q"), mtp=mtp)
    logs = []
    st = ME.generic_stepper_factory(pack, dict(CFG), 256, 8, log=logs.append)()
    if mtp:
        assert isinstance(getattr(st, "drafter", None), GM.ConfMtpDrafter) and st.spec_depth == 7 and st.spec_depth_fixed == 3 and st.aux == ("hn",), logs     # controller cap 7 (policy maxd), fixed rounds keep the head depth 3
    else:
        from kyojin_core.spec.drafters import CopyDrafter
        assert isinstance(getattr(st, "drafter", None), CopyDrafter) and st.aux == ()        # no head: the copy-only drafter (c2e7e0bc1)
    monkeypatch.setenv("KYOJIN_MAC_SPEC", "0")
    assert getattr(ME.generic_stepper_factory(pack, dict(CFG), 256, 8, log=logs.append)(), "drafter", None) is None


# ------------------------------------------------------------------------------------------- shared measured depth policy (spec/policy.SpecController)
def test_conf_chain_equals_propose_and_is_taken_back():
    w, _, _ = _weights()
    hd = _head(w)
    rng = np.random.default_rng(2)
    ids = [int(t) for t in rng.integers(0, V, 12)]
    taps = mx.array(rng.normal(size=(12, D)).astype(np.float32))
    runs = {}
    for mode in ("plain", "conf"):
        a = GM.ConfMtpDrafter(hd)
        a.reset(ids[:8])
        a.feed(taps[:8], 0)
        a.push(ids[8:9])
        if mode == "plain":
            d1 = a.propose(3)
        else:
            t0, p0 = a.propose_conf(1)
            t1, p1 = a.extend_conf(1)
            t2, p2 = a.extend_conf(1)
            d1 = t0 + t1 + t2
            ps = p0 + p1 + p2
            assert all(0.0 < p <= 1.0 for p in ps)
        a.feed(taps[8:10])                                                 # the round's verified rows: the chain's KV rows must be gone
        a.push(ids[9:11])
        runs[mode] = (d1, a.propose(3), a.mv)
    assert runs["plain"] == runs["conf"]
    b = GM.ConfMtpDrafter(hd)
    b.reset(ids[:8]); b.feed(taps[:8], 0); b.push(ids[8:9])
    t3, p3 = b.propose_conf(3)
    assert t3 == runs["conf"][0] and np.allclose(p3, ps, atol=1e-6)        # one call of 3 = 1 + 1 + 1


@pytest.mark.parametrize("partial_rewind", [True, False], ids=["pads_rewound", "pads_restored"])
def test_batch_propose_equals_each_lane_propose(monkeypatch, partial_rewind):
    """batch_propose (one layer pass + one head per chain step over the lanes) == every lane's own propose: the same drafts, the same
    probabilities as propose_conf, the same committed pairs; the chain rows taken back (the next rounds agree too). Lanes differ in history
    length and in pending rows (1 or 3 kept rows per round); a lane out of step drafts nothing in both paths."""
    w, _, _ = _weights()
    hd = _head(w)
    rng = np.random.default_rng(4)
    from kyojin_core.spec.heads import paired_mtp as PM
    if not partial_rewind:                                                 # a slot kind that cannot drop the pad rows: restore + fill that lane alone
        real = PM.rewind_states
        monkeypatch.setattr(PM, "rewind_states", lambda st, snap, keep: keep == 0 and real(st, snap, keep))
    widths = []
    rows_lanes = hd.rows_lanes
    monkeypatch.setattr(hd, "rows_lanes", lambda exs, t, h, poss: (len(exs) > 1 and widths.append(int(h.shape[0]) // len(exs)), rows_lanes(exs, t, h, poss))[1])
    L = [(9, 1), (12, 3), (7, 7)]                                          # 7 > depth + 1: a backlog, committed ahead of the packed pass; (prompt, kept) per lane
    ids = [[int(t) for t in rng.integers(0, V, n + 24)] for n, _ in L]
    taps = [mx.array(rng.normal(size=(n + 24, D)).astype(np.float32)) for n, _ in L]

    def lanes():
        out = []
        for (n, _), i, t in zip(L, ids, taps):
            d = GM.ConfMtpDrafter(hd)
            d.reset(i[:n]); d.feed(t[:n], 0); d.push(i[n:n + 1])
            out.append(d)
        return out
    solo, bat = lanes(), lanes()
    at = [n for n, _ in L]                                                 # taps fed so far per lane
    for rnd in range(3):
        ref = [d.propose(4) for d in solo]
        conf = []
        for d in lanes() if rnd == 0 else ():
            conf.append(d.propose_conf(4)[1])
        got, ps = GM.ConfMtpDrafter.batch_propose(bat, 4)
        assert got == ref, (rnd, got, ref)
        if rnd == 0:
            for p, c in zip(ps, conf):
                assert np.allclose(p, c, atol=1e-5)
        assert [d.mv for d in bat] == [d.mv for d in solo]
        for j, ((n, k), i, t) in enumerate(zip(L, ids, taps)):             # the round's kept rows: k taps, k tokens
            for d in (solo[j], bat[j]):
                d.feed(t[at[j]:at[j] + k]); d.push(i[at[j] + 1:at[j] + 1 + k])
            at[j] += k
    for a, b in zip(solo, bat):
        assert np.allclose(np.array(a.head.rows(a.ex, [1], taps[0][:1], a.mv)), np.array(b.head.rows(b.ex, [1], taps[0][:1], b.mv)), atol=1e-5)
    assert 3 in widths and max(widths) <= 5, widths                        # one packed pass of N x R rows, R bounded by depth + 1
    off = lanes()
    off[1].push([3])                                                       # lane 1: a token without its tap -> out of step
    got, _ = GM.ConfMtpDrafter.batch_propose(off, 2)
    assert got[1] == [] and len(got[0]) == 2 and len(got[2]) == 2

class _Fake(DraftDiskState):
    """a confidence drafter that knows the target's greedy text: oracle (every draft right) or wrong (every draft off by one)"""
    needs_taps = False
    name = "fake"

    def __init__(self, text, right):
        self.text, self.right, self.ids = list(text), right, []

    def reset(self, ids):
        self.ids = list(ids)

    def feed(self, taps, pos0=None):
        pass

    def push(self, toks):
        self.ids.extend(int(t) for t in toks)

    def _next(self, n, off):
        i = len(self.ids) + off
        out = [int(t) for t in self.text[i:i + n]]
        return out if self.right else [(t + 1) % V for t in out]

    def propose(self, depth):
        return self._next(depth, 0)

    def propose_conf(self, k):
        self._k = k
        d = self._next(k, 0)
        return d, [0.9] * len(d)

    def extend_conf(self, n):
        d = self._next(n, self._k)
        self._k += len(d)
        return d, [0.9] * len(d)


def _engine_with(w, drafter):
    from kyojin_core.backends.mlx_mla import new_state
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.mlx_engine import MlxEngine

    def make():
        mx.set_default_device(mx.cpu)
        s = Stepper(Executor(build(CFG, w.names()), MLXBackend(), w, new_state), chunk=8, compile=False)
        s.drafter, s.spec_depth = drafter, 3
        return s
    return MlxEngine(make, ctx=200, log=lambda *a: None)


def _run(eng, ids, n):
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        return _serve(eng, ids, n)
    finally:
        eng.stop()


PROMPT = [3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4]


def _plain_text(w, n):
    toks, _ = _run(_engine(w, False), PROMPT, n)
    return PROMPT + toks


def _table(tmp_path, v, fill, step):
    import json
    p = tmp_path / "cost.json"
    p.write_text(json.dumps({"verify": {str(r): x for r, x in v.items()}, "fill": fill, "step": step, "frozen": True}))
    return str(p)


@pytest.fixture
def fresh_policy(monkeypatch):
    from kyojin_core.spec import policy as P
    monkeypatch.setattr(P, "_SHARED", {})
    monkeypatch.setattr(P, "COST_SOURCE", {})
    for k in ("KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_POLICY_FROZEN"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_policy_drafts_deep_when_it_pays_and_text_is_unchanged(tmp_path, fresh_policy):
    w, _, _ = _weights()
    text = _plain_text(w, 30)
    fresh_policy.setenv("KYOJIN_SPEC_POLICY_FROZEN", _table(tmp_path, {1: 1.0, 2: 1.04, 3: 1.08, 4: 1.12}, 0.04, 0.04))
    eng = _engine_with(w, _Fake(text, True))
    toks, ev = _run(eng, PROMPT, 30)
    assert PROMPT + toks == text
    st = ev[2]
    assert st["spec_policy"] and st["spec_plain_rounds"] == 0 and eng.spec_cost_source.endswith("cost.json")
    assert max(st["spec_depths"]) == 3 and st["spec_depths"][3] >= st["spec_rounds"] // 2, st


def test_policy_stops_drafting_when_drafts_never_land(fresh_policy):
    w, _, _ = _weights()
    text = _plain_text(w, 48)
    toks, ev = _run(_engine_with(w, _Fake(text, False)), PROMPT, 48)          # learning mode: wall-clock costs
    assert PROMPT + toks == text
    st = ev[2]
    assert st["spec_policy"] and st["draft_n_accepted"] == 0
    assert st["spec_plain_rounds"] + st["spec_off_rounds"] >= 10, st             # depth 0: the request falls back to plain rounds (probes only)
    assert st["spec_depths"].get(0, 0) + st["spec_plain_rounds"] > st["spec_rounds"] // 2, st


def test_frozen_policy_is_deterministic_per_prompt_and_table(tmp_path, fresh_policy):
    w, _, _ = _weights()
    text = _plain_text(w, 30)
    fresh_policy.setenv("KYOJIN_SPEC_POLICY_FROZEN", _table(tmp_path, {1: 1.0, 2: 1.3, 3: 1.6, 4: 1.9}, 0.2, 0.2))
    seen = []
    for _ in range(2):
        from kyojin_core.spec import policy as P
        P._SHARED.clear()
        toks, ev = _run(_engine_with(w, _Fake(text, True)), PROMPT, 30)
        assert PROMPT + toks == text
        seen.append((ev[2]["spec_depths"], ev[2]["spec_plain_rounds"], ev[2]["spec_rounds"]))
    assert seen[0] == seen[1]


def test_policy_off_is_the_fixed_depth(fresh_policy):
    w, _, _ = _weights()
    text = _plain_text(w, 20)
    fresh_policy.setenv("KYOJIN_SPEC_POLICY", "0")
    toks, ev = _run(_engine_with(w, _Fake(text, True)), PROMPT, 20)
    assert PROMPT + toks == text and "spec_policy" not in ev[2]
    assert ev[2]["spec_rounds"] <= 6                                              # 4 tokens per round at depth 3


@pytest.mark.parametrize("bits", [4])
def test_quantized_head_equals_v1_load_mtp_quant_bits(bits):
    """the head (4 bits = V1 served): the head's dense linears with an input width divisible by 64 are V1's nn.quantize(fp16 weight) BITWISE
    (here fc, in = 2D = 64; the layer's D = 32 inputs are skipped by nn.quantize's own rule and stay as stored); rows == V1 within fp16 rounding"""
    pytest.importorskip("mlx_lm")
    from mlx.utils import tree_flatten
    from kyojin_core.backends import mlx_mtp_quant as MQ
    w, hf, raw = _weights()
    rows_v1, cache, am_v1 = _v1_mtp(hf, raw, quant_bits=bits)
    hd = _head(w)
    fc = _canon("mtp.fc.weight")
    assert sorted(hd.quantized) == [fc] and hd.w["fc"]["fmt"] == f"affine{bits}"
    p = dict(tree_flatten(rows_v1.module.parameters()))
    for k, v1 in (("w", "fc.weight"), ("scales", "fc.scales"), ("biases", "fc.biases")):
        assert np.array_equal(np.asarray(hd.quantized[fc][k]), np.asarray(p[v1])), k
    ex = hd.new_executor()
    rng = np.random.default_rng(1)
    toks, hid = [int(t) for t in rng.integers(0, V, 9)], mx.array(rng.normal(size=(9, D)).astype(np.float32))
    a, b = np.array(hd.rows(ex, toks[:6], hid[:6], 0), np.float32), np.array(rows_v1(toks[:6], hid[:6]), np.float32)
    assert np.abs(a - b).max() <= 2e-2 * np.abs(b).max(), np.abs(a - b).max()


def test_only_stored_dense_weights_are_quantized():
    """V1 keeps GGUF heads as decoded (quant_bits=0) and never re-quantises a stored-format linear: tags other than dense-* pass through"""
    import mlx.core as mx
    from kyojin_core.backends import mlx_mtp_quant as MQ

    class G:
        nodes = [type("N", (), {"block": "dense_mlp", "weights": {"gate": "a", "up": "b", "down": "c"}})(),
                 type("N", (), {"block": "rmsnorm", "weights": {"weight": "n"}})()]
    arr = mx.ones((8, 128), dtype=mx.bfloat16)
    src = {"a": arr, "b": arr, "c": arr, "n": mx.ones((128,)), "fc": mx.ones((8, 96), dtype=mx.bfloat16)}

    class Wt(dict):
        bound = {"a": "dense-bf16", "b": "gguf-dequant-q8_0", "c": "dense-bf16+group2", "n": "dense-bf16", "fc": "dense-bf16"}

        def __call__(self, n):
            return self[n]
    fn, q = MQ.head_weights(G, Wt(src), extra=("fc",), bits=4)
    assert sorted(q) == ["a", "c"] and fn("b") is arr and fn("a")["fmt"] == "affine4"


def test_the_layer_executor_runs_the_quantized_projections(monkeypatch):
    """group 32 makes this toy's layer projections (in = 32) quantizable: the MTP executor must read them quantized (V1 nn.quantize'd module, same group)"""
    pytest.importorskip("mlx_lm")
    from kyojin_core.backends import mlx_mtp_quant as MQ
    monkeypatch.setattr(MQ, "GROUP", 32)
    w, hf, raw = _weights()
    rows_q, _, _ = _v1_mtp(hf, raw, quant_bits=4, group=32)
    rows_f, _, _ = _v1_mtp(hf, raw)
    hd = _head(w)
    assert _canon("mtp.layers.0.self_attn.q_proj.weight") in hd.quantized and _canon("mtp.layers.0.mlp.gate_proj.weight") in hd.quantized
    rng = np.random.default_rng(1)
    toks, hid = [int(t) for t in rng.integers(0, V, 6)], mx.array(rng.normal(size=(6, D)).astype(np.float32))
    a = np.array(hd.rows(hd.new_executor(), toks, hid, 0), np.float32)
    bq, bf = np.array(rows_q(toks, hid), np.float32), np.array(rows_f(toks, hid), np.float32)
    assert np.abs(a - bq).max() < 0.25 * np.abs(a - bf).max(), (np.abs(a - bq).max(), np.abs(a - bf).max())


def test_4_lane_batch_spec_long_greedy_text_equal_with_rewind_in_place(monkeypatch):
    """4 concurrent greedy requests x 256 tokens through the batched spec rounds (MTP drafter, gdn trunk): rewinding the recurrent states in
    place from the batched verify's captures ("1") serves the same text as restore + replay of each rejecting lane ("0": the capture rewind
    declines, as for a state without captures)"""
    w, _, _ = _weights()
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    rng = np.random.default_rng(9)
    prompts = [[int(t) for t in rng.integers(0, V, n)] for n in (13, 21, 9, 30)]
    N = 256
    out, stats = {}, {}
    from kyojin_core.backends.mlx_mla import new_state
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.mlx_engine import MlxEngine

    def make():                                                            # _engine's stepper + rebuild (batch lanes are rebuilt steppers)
        mx.set_default_device(mx.cpu)
        be = MLXBackend()
        hd = MH.mtp_layer_head("mlx", CFG, be, w)
        s = Stepper(Executor(build(CFG, w.names()), be, w, new_state), chunk=8, compile=False, aux=(hd.tap,))
        s.drafter, s.spec_depth, s.tap_window, s.rebuild = GM.ConfMtpDrafter(hd), 3, 4096, make
        return s
    from kyojin_core.spec import kda_rec as RC
    rewind = RC.rewind
    for rc in ("0", "1"):
        monkeypatch.setattr(RC, "rewind", rewind if rc == "1" else (lambda *a, **k: False))
        eng = MlxEngine(make, ctx=400, log=lambda *a: None)
        eng.start()
        assert eng.ready.wait(120) and eng.load_error is None
        try:
            s0 = dict(eng.stats)
            with eng.cv:                                                   # all queued before the loop pops the first: one batch wave
                hs = [eng.submit(p, max_new=N) for p in prompts]
            res = []
            for h in hs:
                toks = []
                while True:
                    ev = h.events.get(timeout=300)
                    if ev[0] != "tok":
                        break
                    toks.append(ev[1])
                res.append(toks)
            out[rc] = res
            stats[rc] = {k: eng.stats.get(k, 0) - s0.get(k, 0) for k in ("batch_spec_rounds", "batch_spec_rewinds", "batch_spec_replays")}
        finally:
            eng.stop()
    assert all(len(t) == N for t in out["1"]), [len(t) for t in out["1"]]
    assert out["1"] == out["0"]
    assert stats["1"]["batch_spec_rounds"] > 0 and stats["1"]["batch_spec_rewinds"] > 0, stats
    assert stats["1"]["batch_spec_replays"] == 0 and stats["0"]["batch_spec_replays"] > 0, stats   # the in-place path really ran
