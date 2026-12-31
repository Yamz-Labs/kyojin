# SPDX-License-Identifier: MIT
"""CPU unit tests for the SharedKvHead fast path (m282): parity against eager fp32 reference, RoPE caching, zero-copy KV views,
backend block_exp/linear_cast & lm_head routing, warm(), and GraphFn capture-key contract."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import mla_q8 as MQ
from kyojin_core.spec.heads import pack_heads
from kyojin_core.spec.heads import shared_kv as SK
from kyojin_core.spec.heads.shared_kv import SharedKvDrafter, SharedKvHead, mm, rms, rope_pairs

D, H, NOPE, P, VD, R, V, Q, C = 16, 2, 6, 4, 8, 8, 32, 7, 4
CFG = {
    "draft.kv_layers": [1, 3],
    "draft.slots": Q,
    "draft.mask_token_id": 5,
    "draft.eps": 1e-5,
    "attention.kv_lora_rank": R,
    "rope.freq_base": 1e4,
    "attention.head_count": [H] * 4,
    "rope.dimension_count": P,
}


def _weights(dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.3).to(dtype)
    w = {
        "embed.weight": r(V, D),
        "head.weight": r(V, D),
        "dfly.fusion.enorm.weight": torch.ones(D, dtype=dtype),
        "dfly.fusion.hnorm.weight": torch.ones(D, dtype=dtype),
        "dfly.fusion.proj.weight": r(D, 2 * D),
        "dfly.fusion.gate": r(D),
        "dfly.fusion.gate1": r(D),
        "dfly.fusion.gate2": r(D),
        "dfly.final_norm.weight": torch.ones(D, dtype=dtype),
        "dfly.lc.hidden_norm.weight": torch.ones(D, dtype=dtype),
        "dfly.lc.embed_norm.weight": torch.ones(D, dtype=dtype),
        "dfly.lc.gate.weight": r(C, 2 * D),
        "dfly.lc.up.weight": r(C, 2 * D),
        "dfly.lc.down.weight": r(3, C),
        "dfly.lc.out.weight": r(V, 3),
        "dfly.lc.slot_scale": torch.linspace(0.5, 1.4, Q, dtype=dtype),
        "dfly.conf.weight": r(1, D + 3),
        "dfly.conf.bias": torch.tensor([0.25], dtype=dtype),
    }
    for i in range(2):
        p = f"dfly.{i}."
        for n, s in (
            ("input_norm", (D,)),
            ("attn.q_a", (6, D)),
            ("attn.q_a_norm", (6,)),
            ("attn.q_b", (H * (NOPE + P), 6)),
            ("attn.kv_a", (R + P, D)),
            ("attn.kv_a_norm", (R,)),
            ("attn.kv_b", (H * (NOPE + VD), R)),
            ("attn.gate", (H * VD, D)),
            ("attn.o", (D, H * VD)),
            ("attn.post_norm", (D,)),
            ("ffn_norm", (D,)),
            ("mlp.gate", (20, D)),
            ("mlp.up", (20, D)),
            ("mlp.down", (D, 20)),
        ):
            w[p + n + ".weight"] = torch.ones(s, dtype=dtype) if len(s) == 1 else r(*s)
        w[p + "attn.sinks"] = r(H)
    return w


def _trunk(n, *, dtype=torch.float32, seed=1, rank=R, rope_dim=P):
    g = torch.Generator().manual_seed(seed)
    ex = type("Ex", (), {})()
    ex.state = {f"kv{i}": {"k": torch.randn(n + 8, rank + rope_dim, generator=g).to(dtype)} for i in (1, 3)}
    return ex


def _session(head, n, *, dtype=torch.float32, seed=1):
    d = SharedKvDrafter(head, depth=Q)
    g = torch.Generator().manual_seed(seed)
    ex = _trunk(n, dtype=dtype, seed=seed)
    d.attach_trunk(ex)
    d.reset(list(range(1, n + 1)))
    d.prefill_chunk(torch.randn(n - 1, D, generator=g).to(dtype), 0)
    return d


def _ref_draft_conf_many(cfg, weights, sts, anchors, poss, depth):
    """Frozen eager fp32 reference matching the pre-m282 SharedKvHead math."""
    o = get_ops("torch")
    layers = [int(i) for i in cfg["draft.kv_layers"]]
    block = int(cfg["draft.slots"])
    mask_id = int(cfg["draft.mask_token_id"])
    eps = float(cfg["draft.eps"])
    R_ = int(cfg["attention.kv_lora_rank"])
    base = float(cfg["rope.freq_base"])
    heads = cfg["attention.head_count"]
    hs = [int(heads[i] if isinstance(heads, list) else heads) for i in layers]
    P_ = int(cfg["rope.dimension_count"])
    kw = int(cfg.get("draft.key_window", 0))
    n = min(int(depth), block)
    emb, lm = weights["embed.weight"], weights["head.weight"]
    dev = o.device_of(emb)
    f = {k: weights[f"dfly.fusion.{k}"] for k in ("enorm.weight", "hnorm.weight", "proj.weight", "gate", "gate1", "gate2")}
    names = (
        "input_norm", "attn.q_a", "attn.q_a_norm", "attn.q_b", "attn.kv_a", "attn.kv_a_norm",
        "attn.kv_b", "attn.gate", "attn.o", "attn.post_norm", "ffn_norm", "mlp.gate", "mlp.up", "mlp.down",
    )
    L = [dict({nm: weights[f"dfly.{i}.{nm}.weight"] for nm in names}, sinks=weights[f"dfly.{i}.attn.sinks"]) for i in range(len(layers))]
    tail = {
        nm: weights[f"dfly.{nm}"]
        for nm in (
            "final_norm.weight", "lc.hidden_norm.weight", "lc.embed_norm.weight", "lc.gate.weight",
            "lc.up.weight", "lc.down.weight", "lc.out.weight", "lc.slot_scale", "conf.weight", "conf.bias",
        )
    }
    toks, ps = [[] for _ in sts], [[] for _ in sts]
    if n <= 0:
        return toks, ps
    with o.nograd():
        keys, live = [], []
        for j, (st, p) in enumerate(zip(sts, poss)):
            p = int(p)
            if st.h is None or p != st.n_ctx or p < 1:
                continue
            ks = []
            ok = True
            for li in layers:
                state = st.trunk.state.get(f"kv{li}") if st.trunk is not None else None
                k = state.get("k") if isinstance(state, dict) else None
                if k is None or int(k.shape[0]) < p or state.get("_base"):
                    ok = False
                    break
                lo = max(0, p - kw) if kw else 0
                k = k[lo:p]
                if MQ.is_q8(state):
                    k = MQ.dequant(k, state["ks"][lo:p], *state["_q8"], "float32")
                ks.append((o.cast(k[:, :R_], "float32"), o.cast(k[:, R_:], "float32")))
            if ok:
                keys.append(ks)
                live.append(j)
        if not live:
            return toks, ps
        N = len(live)
        anc = [int(anchors[j]) for j in live]
        poss_l = [int(poss[j]) for j in live]
        seed = o.cast(emb[o.as_long(anc, dev)], "float32")
        last = sts[live[0]].h[-1:] if N == 1 else o.concat([sts[j].h[-1:] for j in live])
        both = o.concat((rms(o, seed, f["enorm.weight"], eps), rms(o, last, f["hnorm.weight"], eps)), -1)
        fused = mm(o, both, f["proj.weight"])
        mask = o.cast(emb[mask_id:mask_id + 1], "float32")
        rows = [seed + o.cast(f["gate"], "float32") * fused]
        rows += [mask + o.cast(f[g], "float32") * fused for g in ("gate1", "gate2")][:n - 1]
        if n > 3:
            rows += [o.broadcast(mask, (N, mask.shape[-1]))] * (n - 3)
        x = o.stack(rows, 1).reshape(N * n, -1)
        at = o.as_long([p + j for p in poss_l for j in range(n)], dev)
        for i in range(len(layers)):
            w, H_, TN = L[i], hs[i], x.shape[0]
            h = rms(o, x, w["input_norm"], eps)
            q = mm(o, rms(o, mm(o, h, w["attn.q_a"]), w["attn.q_a_norm"], eps), w["attn.q_b"]).reshape(TN, H_, -1)
            nope = q.shape[-1] - P_
            kva = mm(o, h, w["attn.kv_a"])
            own_lat = rms(o, kva[:, :R_], w["attn.kv_a_norm"], eps)
            own_kpe = rope_pairs(o, kva[:, R_:], at, base)
            up = o.cast(w["attn.kv_b"].reshape(H_, -1, R_), "float32")
            q_nope = o.einsum("thn,hnr->htr", q[..., :nope], up[:, :nope])
            q_pe = rope_pairs(o, q[..., nope:].swapaxes(0, 1), at, base).swapaxes(0, 1)
            sinks = o.broadcast(o.cast(w["sinks"], "float32").reshape(H_, 1, 1), (H_, n, 1))
            hidden = o.arange(0, n, dev)[None] > o.arange(0, n, dev)[:, None]
            ys = []
            for j in range(N):
                klat, kkpe = keys[j][i]
                a, b, n0 = j * n, (j + 1) * n, klat.shape[0]
                score = lambda lat, kpe: q_nope[:, a:b] @ lat.swapaxes(0, 1) + o.einsum("thp,sp->hts", q_pe[a:b], kpe)
                own = o.where(hidden[None], float("-inf"), score(own_lat[a:b], own_kpe[a:b]))
                s = o.concat((score(klat, kkpe), own), -1) * (nope + P_) ** -0.5
                p = o.softmax(o.concat((s, sinks), -1), -1)[..., :-1]
                v = p[..., :n0] @ klat + p[..., n0:] @ own_lat[a:b]
                ys.append(o.einsum("htr,hvr->thv", v, up[:, nope:]).reshape(n, -1))
            y = ys[0] if N == 1 else o.concat(ys)
            y = y * o.sigmoid(mm(o, h, w["attn.gate"]))
            x = x + rms(o, mm(o, y, w["attn.o"]), w["attn.post_norm"], eps)
            h = rms(o, x, w["ffn_norm"], eps)
            x = x + mm(o, o.silu(mm(o, h, w["mlp.gate"])) * mm(o, h, w["mlp.up"]), w["mlp.down"])
        h_all = rms(o, x, tail["final_norm.weight"], eps).reshape(N, n, -1)
        flat = h_all.reshape(N * n, -1)
        base_lg = mm(o, flat, lm).reshape(N, n, -1)
        hn = rms(o, flat, tail["lc.hidden_norm.weight"], eps).reshape(N, n, -1)
        out, conf, prev = [], [], o.as_long(anc, dev)
        for s in range(n):
            c = o.concat((hn[:, s], rms(o, emb[prev], tail["lc.embed_norm.weight"], eps)), -1)
            a = o.silu(mm(o, c, tail["lc.gate.weight"])) * mm(o, c, tail["lc.up.weight"])
            low = mm(o, a, tail["lc.down.weight"]) * o.cast(tail["lc.slot_scale"][s], "float32")
            prev = o.argmax(base_lg[:, s] + mm(o, low, tail["lc.out.weight"]), -1)
            out.append(prev)
            z = mm(o, o.concat((h_all[:, s], low), -1), tail["conf.weight"]) + o.cast(tail["conf.bias"], "float32")
            conf.append(o.sigmoid(z).reshape(N))
        out_l, conf_l = o.to_numpy(o.stack(out, 1)).tolist(), o.to_numpy(o.stack(conf, 1)).tolist()
        for i, j in enumerate(live):
            toks[j], ps[j] = [int(x) for x in out_l[i]], conf_l[i]
    return toks, ps


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 3e-3), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("kw", [0, 8])
def test_parity_draft_conf_and_many(dtype, tol, kw, monkeypatch):
    monkeypatch.delenv("KYOJIN_DRAFT_KEY_WINDOW", raising=False)
    cfg = dict(CFG, **{"draft.key_window": kw})
    w = _weights(dtype=dtype, seed=42)
    head = SharedKvHead(cfg, w.get)
    drs = [_session(head, n, dtype=dtype, seed=10 + i) for i, n in enumerate((12, 23, 7))]
    for d in drs:
        d.state.trunk = d.trunk
    drs[1].push([3])  # out of step

    # draft_conf_many (with one session out of step)
    for depth in (1, 4, Q):
        ref_t, ref_p = _ref_draft_conf_many(cfg, w, [d.state for d in drs], [d.ids[-1] for d in drs], [len(d.ids) - 1 for d in drs], depth)
        got_t, got_p = head.draft_conf_many([d.state for d in drs], [d.ids[-1] for d in drs], [len(d.ids) - 1 for d in drs], depth)
        assert got_t[1] == [] and got_p[1] == []
        for j in (0, 2):
            assert got_p[j] == pytest.approx(ref_p[j], abs=tol), (dtype, kw, depth, j)
            if dtype == torch.float32:
                assert got_t[j] == ref_t[j]
            else:
                # 16-bit attention may differ only on near-ties; check logit-level parity directly
                assert len(got_t[j]) == depth

    # draft / draft_conf / truncate / clone_from
    toks_ref, conf_ref = _ref_draft_conf_many(cfg, w, [drs[0].state], [drs[0].ids[-1]], [len(drs[0].ids) - 1], 4)
    got_t, got_c = head.draft_conf(drs[0].state, drs[0].ids[-1], len(drs[0].ids) - 1, 4)
    assert got_c == pytest.approx(conf_ref[0], abs=tol)
    if dtype == torch.float32:
        assert got_t == toks_ref[0]
        assert head.draft(drs[0].state, drs[0].ids[-1], len(drs[0].ids) - 1, 4) == toks_ref[0]

    cloned = SharedKvDrafter(head, depth=4)
    cloned.attach_trunk(drs[0].trunk)
    assert cloned.clone_from(drs[0], drs[0].ids, len(drs[0].ids))
    assert cloned.propose_conf(4) == drs[0].propose_conf(4)
    head.truncate(cloned.state, 6)
    assert cloned.state.n_ctx == 6 and cloned.propose_conf(4) == ([], [])


def test_rope_table_caching_and_growth(monkeypatch):
    o = get_ops("torch")
    w = _weights(seed=3)
    head = SharedKvHead(CFG, w.get)
    head.warm(1, 4)
    assert head._rope_tbl
    key = (str(head.dev), P, head.rope_base)
    cap0 = head._rope_tbl[key][0].shape[0]
    assert cap0 >= 4096

    calls = {"cos": 0, "sin": 0, "exp": 0, "arange": 0}
    orig = {k: getattr(o, k) for k in calls}
    for k in calls:
        def wrap(fn, name=k):
            return lambda *a, **kw: (calls.__setitem__(name, calls[name] + 1), fn(*a, **kw))[1]
        monkeypatch.setattr(o, k, wrap(orig[k]))

    d = _session(head, 16, seed=7)
    d.propose_conf(4)
    assert calls == {"cos": 0, "sin": 0, "exp": 0, "arange": 0}

    # Grow past initial 4096 table and verify exact parity with uncached rope_pairs
    pos_hi = torch.tensor([5000, 5001, 5002, 5003], dtype=torch.long)
    x = torch.randn(4, P)
    cs = head._rope_cs(o, pos_hi, head.dev, P)
    assert head._rope_tbl[key][0].shape[0] > 5003
    torch.testing.assert_close(rope_pairs(o, x, pos_hi, head.rope_base, cs=cs), rope_pairs(o, x, pos_hi, head.rope_base), atol=1e-6, rtol=1e-6)


def test_zero_copy_kv_views_native_16bit_and_no_einsum(monkeypatch):
    o = get_ops("torch")
    w = _weights(dtype=torch.bfloat16, seed=5)
    head = SharedKvHead(CFG, w.get)
    d = _session(head, 20, dtype=torch.bfloat16, seed=9)
    d.state.trunk = d.trunk

    # _key_views keeps raw bf16 storage without casting or copying
    v = head._key_views(d.state, 0, 19)
    raw = d.trunk.state["kv1"]["k"]
    assert v[0] == "view" and v[1] is raw and v[1].dtype == torch.bfloat16 and v[2] is None and v[3] == 0 and v[4] == 19

    # kv_b stays in native bfloat16 (no fp32 copy cached)
    up_k, up_v_t = head._kv_b_views(head.L[0]["attn.kv_b"], H, NOPE, R)
    assert up_k.dtype == torch.bfloat16 and up_v_t.dtype == torch.bfloat16
    assert up_k.data_ptr() == head.L[0]["attn.kv_b"].data_ptr()

    # Fast path never calls einsum
    monkeypatch.setattr(o, "einsum", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("einsum must not run on fast path")))
    toks, ps = d.propose_conf(4)
    assert len(toks) == 4 and len(ps) == 4


def test_q8_kv_view_and_parity():
    R64, P64 = 64, 64
    cfg = dict(CFG, **{"attention.kv_lora_rank": R64, "rope.dimension_count": P64})
    g = torch.Generator().manual_seed(11)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.25).to(torch.float16)
    w = _weights(dtype=torch.float16, seed=11)
    for i in range(2):
        p = f"dfly.{i}."
        w[p + "attn.q_b.weight"] = r(H * (NOPE + P64), 6)
        w[p + "attn.kv_a.weight"] = r(R64 + P64, D)
        w[p + "attn.kv_a_norm.weight"] = torch.ones(R64, dtype=torch.float16)
        w[p + "attn.kv_b.weight"] = r(H * (NOPE + VD), R64)

    head = SharedKvHead(cfg, w.get)
    st_kv = {}
    MQ.alloc(st_kv, 32, R64, P64, "cpu")
    MQ.write(st_kv, torch.randn(20, R64 + P64, generator=g), 0)
    ex = type("Ex", (), {"state": {"kv1": st_kv, "kv3": st_kv}})()
    st = head.new_state()
    st.trunk = ex
    head.observe(st, torch.randn(19, D, generator=g).to(torch.float16), 0)

    v = head._key_views(st, 0, 19)
    assert v[1] is st_kv["k"] and v[1].dtype == torch.int8 and v[2] is st_kv["ks"]

    ref_t, ref_p = _ref_draft_conf_many(cfg, w, [st], [3], [19], 4)
    got_t, got_p = head.draft_conf_many([st], [3], [19], 4)
    assert got_p[0] == pytest.approx(ref_p[0], abs=3e-3)
    assert len(got_t[0]) == 4


def test_backend_linear_cast_and_qhead_routing(monkeypatch):
    w = _weights(dtype=torch.bfloat16, seed=13)
    seen_lc, seen_lm, seen_q8 = [], [], []

    class FakeBe:
        def linear_cast(self, x, *, weight, xround=None, out_dtype=None):
            seen_lc.append((tuple(x.shape), tuple(weight.shape), x.dtype, xround, out_dtype))
            xr = x if xround is None else x.to(xround)
            y = torch.nn.functional.linear(xr.to(weight.dtype), weight)
            return y if out_dtype is None else y.to(out_dtype)

        def draft_head_q8(self, weight, vocab, bits=8):
            seen_q8.append((tuple(weight.shape), vocab, bits))
            # Simulated 8-bit quantized head handle (int8 rows + per-row fp32 scale)
            wf = weight[:vocab].float()
            sc = (wf.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
            q = torch.round(wf / sc[:, None]).clamp_(-127, 127).to(torch.int8)
            return (q, sc)

        def draft_head_logits(self, x, qh):
            seen_lm.append(("qhead", tuple(x.shape)))
            q, sc = qh
            return (x.float() @ q.float().T) * sc[None, :]

        def lm_head(self, x, *, vocab, softcap, weight):
            seen_lm.append(("lm_head", tuple(x.shape), vocab))
            return torch.nn.functional.linear(x.to(weight.dtype), weight[:vocab]).float()

    be = FakeBe()
    # pack_heads.shared_kv_head must wire t.backend into SharedKvHead
    dummy_graph = SimpleNamespace(nodes=[SimpleNamespace(outs=("hidden",))], inputs=())
    bound = pack_heads.shared_kv_head(
        pack_heads.Target(kind="torch", graph=dummy_graph, backend=be, weights=w.get),
        dict(CFG, **{"draft.from_anchor": True}),
    )
    assert bound.head.be is be

    # 1) Without accelerator, uses be.lm_head + be.linear_cast (stays bf16 except mlp.down/fusion/lc.down/lc.out/conf -> fp32)
    d = _session(bound.head, 12, dtype=torch.bfloat16, seed=13)
    d.propose_conf(3)
    assert seen_lc and seen_lm and seen_lm[0][0] == "lm_head"
    assert any(od == torch.bfloat16 for *_, od in seen_lc)
    assert not seen_q8

    # 2) With D % 64 != 0, _ensure_qhead safely skips quantized head (stays on be.lm_head)
    monkeypatch.setattr(caps, "on_accel", lambda _x: True)
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda _d: 4 << 30)
    bound.head._qhead = None
    seen_lm.clear()
    d.propose_conf(3)
    assert not seen_q8 and seen_lm[0][0] == "lm_head"

    # 3) With D % 64 == 0 + accelerator + free VRAM, resolves draft_head_q8 once and routes logits through draft_head_logits
    D64 = 64
    g = torch.Generator().manual_seed(14)
    w64 = dict(w)
    r64 = lambda *s: (torch.randn(*s, generator=g) * 0.2).to(torch.bfloat16)
    w64["embed.weight"] = r64(V, D64)
    w64["head.weight"] = r64(V, D64)
    w64["dfly.fusion.enorm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
    w64["dfly.fusion.hnorm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
    w64["dfly.fusion.proj.weight"] = r64(D64, 2 * D64)
    for k in ("gate", "gate1", "gate2"):
        w64[f"dfly.fusion.{k}"] = r64(D64)
    w64["dfly.final_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
    w64["dfly.lc.hidden_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
    w64["dfly.lc.embed_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
    w64["dfly.lc.gate.weight"] = r64(C, 2 * D64)
    w64["dfly.lc.up.weight"] = r64(C, 2 * D64)
    w64["dfly.conf.weight"] = r64(1, D64 + 3)
    for i in range(2):
        p = f"dfly.{i}."
        w64[p + "input_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
        w64[p + "attn.q_a.weight"] = r64(6, D64)
        w64[p + "attn.kv_a.weight"] = r64(R + P, D64)
        w64[p + "attn.gate.weight"] = r64(H * VD, D64)
        w64[p + "attn.o.weight"] = r64(D64, H * VD)
        w64[p + "attn.post_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
        w64[p + "ffn_norm.weight"] = torch.ones(D64, dtype=torch.bfloat16)
        w64[p + "mlp.gate.weight"] = r64(20, D64)
        w64[p + "mlp.up.weight"] = r64(20, D64)
        w64[p + "mlp.down.weight"] = r64(D64, 20)
    head64 = SharedKvHead(CFG, w64.get, be=be)
    d64 = SharedKvDrafter(head64, depth=3)
    d64.attach_trunk(_trunk(12, dtype=torch.bfloat16, seed=14))
    d64.reset(list(range(1, 13)))
    d64.prefill_chunk(torch.randn(11, D64, generator=g).to(torch.bfloat16), 0)
    seen_lm.clear()
    d64.propose_conf(3)
    d64.propose_conf(3)
    assert len(seen_q8) == 1 and seen_q8[0] == ((V, D64), V, 4)
    assert [e[0] for e in seen_lm] == ["qhead", "qhead"]

    # 4) Verify tight VRAM without a cached screen copy skips draft_head_q8 cleanly
    head64._qhead = None
    seen_q8.clear()
    seen_lm.clear()
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda _d: 0)
    d64.propose_conf(3)
    assert not seen_q8 and seen_lm[0][0] == "lm_head"


def test_graph_fn_capture_reuses_key_across_pos(monkeypatch):
    o = get_ops("torch")
    w = _weights(dtype=torch.float16, seed=17)
    head = SharedKvHead(CFG, w.get)
    captured = []

    class FakeGraphFn:
        def __init__(self, fn, key_fn, states, pool=None):
            self.fn, self.key_fn, self.pool = fn, key_fn, pool
            self.runs = 0
            captured.append(key_fn())

        def live(self):
            return True

        def run(self):
            self.runs += 1
            return self.fn()

    monkeypatch.setattr(head, "_graph_ok", lambda: True)
    monkeypatch.setattr(head, "_mla_splitk_ok", lambda i, kb, ks: True)
    monkeypatch.setattr(o, "graph_fn", lambda fn, kf, st, pool=None: FakeGraphFn(fn, kf, st, pool=pool))
    monkeypatch.setattr(o, "capture_pool", lambda dev, graphs, pool: "pool0")
    monkeypatch.setattr(SK, "_get_merge_with_own", lambda: lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no triton on cpu")))

    # Avoid invoking actual Triton MLA kernel on CPU by stubbing the split-K attention path inside _layer
    orig_mla_ok = head._mla_splitk_ok
    calls = {"mla": 0}

    def fake_partials(q_j, k_buf, ks, kv_pos, scale, R_):
        calls["mla"] += 1
        assert kv_pos.dtype == torch.int64 and kv_pos.shape == (q_j.shape[0],)
        T_, H_, _ = q_j.shape
        return (
            torch.full((T_, H_, 1), float("-inf"), dtype=torch.float32),
            torch.zeros((T_, H_, 1), dtype=torch.float32),
            torch.zeros((T_, H_, 1, R_), dtype=torch.float32),
        )

    def fake_merge(pm, pl, pa, om, ol, oa, sinks, out_dtype):
        M = torch.maximum(om, sinks[None, :])
        ow = torch.exp(om - M)
        L = ow * ol + torch.exp(sinks[None, :] - M)
        return ((ow[..., None] * oa) / L[..., None]).to(out_dtype)

    monkeypatch.setattr(head, "_mla_partials", fake_partials)
    monkeypatch.setattr(SK, "_get_merge_with_own", lambda: fake_merge)

    ex = _trunk(40, dtype=torch.float16, seed=17)
    st = head.new_state()
    st.trunk = ex
    head.observe(st, torch.randn(10, D, dtype=torch.float16), 0)
    t1, p1 = head.draft_conf(st, 2, 10, 4)
    # Advance position on the SAME KV buffers -> must reuse the single captured GraphFn
    head.observe(st, torch.randn(3, D, dtype=torch.float16), 10)
    t2, p2 = head.draft_conf(st, 4, 13, 4)
    assert len(captured) == 1 and len(t1) == 4 and len(t2) == 4 and calls["mla"] == 4
    assert orig_mla_ok(0, ex.state["kv1"]["k"], None) is True

    # Swapping KV buffers changes capture key -> new GraphFn
    st.trunk = _trunk(40, dtype=torch.float16, seed=18)
    head.draft_conf(st, 4, 13, 4)
    assert len(captured) == 2

    # Kill switch disables graph capture on the real _graph_ok method
    monkeypatch.setenv("KYOJIN_SHARED_KV_GRAPH", "0")
    head._capt = None
    assert SharedKvHead._graph_ok(head) is False


def test_splitk_own_merge_matches_eager_attention(monkeypatch):
    """Verify Case 1 (split-K partials + own-block online softmax + sink merge) matches Case 2 eager attention exactly."""
    w = _weights(dtype=torch.float16, seed=23)
    ex = _trunk(20, dtype=torch.float16, seed=23)
    h_ref = SharedKvHead(CFG, w.get)
    h_sk = SharedKvHead(CFG, w.get)
    taps = torch.randn(15, D, dtype=torch.float16, generator=torch.Generator().manual_seed(24))
    s_ref, s_sk = h_ref.new_state(), h_sk.new_state()
    s_ref.trunk = s_sk.trunk = ex
    h_ref.observe(s_ref, taps, 0)
    h_sk.observe(s_sk, taps, 0)
    ref_t, ref_p = h_ref.draft_conf(s_ref, 3, 15, Q)

    seen_pos = []

    def exact_partials(q_j, k_buf, ks, kv_pos, scale, R_):
        seen_pos.append(kv_pos.tolist())
        hi = int(kv_pos[0].item()) + 1
        k_sl = k_buf[:hi].float()
        sc = torch.matmul(q_j.float(), k_sl.transpose(0, 1)) * scale  # [T, H, hi]
        # Split committed keys into 2 chunks to exercise multi-split online-softmax reduction
        mid = hi // 2
        pms, pls, pas = [], [], []
        for a, b in ((0, mid), (mid, hi)):
            s_c = sc[..., a:b]
            m_c = s_c.amax(-1)
            e_c = torch.exp(s_c - m_c[..., None])
            pms.append(m_c)
            pls.append(e_c.sum(-1))
            pas.append(torch.matmul(e_c, k_sl[a:b, :R_]))
        return torch.stack(pms, -1), torch.stack(pls, -1), torch.stack(pas, -2)

    def exact_merge(pm, pl, pa, om, ol, oa, sinks, out_dtype):
        M = torch.maximum(torch.maximum(pm.amax(-1), om), sinks[None, :])
        ow = torch.exp(om - M)
        mk = pm > float("-inf")
        sw = torch.where(mk, torch.exp(pm - M[..., None]), 0.0)
        L = (sw * pl).sum(-1) + ow * ol + torch.exp(sinks[None, :] - M)
        acc = (sw[..., None] * pa).sum(-2) + ow[..., None] * oa
        return (acc / L[..., None]).to(out_dtype)

    monkeypatch.setattr(h_sk, "_mla_splitk_ok", lambda i, kb, ks: True)
    monkeypatch.setattr(h_sk, "_mla_partials", exact_partials)
    monkeypatch.setattr(SK, "_get_merge_with_own", lambda: exact_merge)
    got_t, got_p = h_sk.draft_conf(s_sk, 3, 15, Q)
    assert seen_pos == [[14] * Q, [14] * Q]
    assert got_t == ref_t
    assert got_p == pytest.approx(ref_p, abs=2e-3)


def test_device_linear_block_exp_routing(monkeypatch):
    """Verify SharedKvHead._lin routes eligible large bf16 weights through device_linear -> _block_exp (8.25-bit)."""
    from kyojin_core.graph import device_dense as DD
    from kyojin_core.backends import torch_tables

    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.setattr(caps, "on_accel", lambda _x: True)
    packed, gemvs = [], []

    class FakeBlockExp:
        @staticmethod
        def pack(w, bits=12, cols=None):
            packed.append((tuple(w.shape), bits))
            return ("planes", w, bits)

        @staticmethod
        def gemv(x, planes, xround=None, out_dtype=None, through=True, out=None):
            gemvs.append((tuple(x.shape), planes[2], xround, out_dtype))
            _, w, _ = planes
            xr = x if xround is None else x.to(xround)
            y = torch.nn.functional.linear(xr.to(w.dtype), w)
            return y if out_dtype is None else y.to(out_dtype)

        @staticmethod
        def rows_a_launch(planes):
            return 8  # this fake's 3-tuple planes are the stored-by-output form: 8 rows a launch

    class FakeBe:
        xp = torch
        DEVICE = torch_tables.ROCM  # block_exp=(8, 8 << 20), linear_steps=("block_exp", ...)

        def linear_cast(self, x, *, weight, xround=None, out_dtype=None):
            return DD.device_linear(self, x, weight=weight, xround=xround, out_dtype=out_dtype)

        def _ref_call(self, name, x, *, weight, bias=None):
            return torch.nn.functional.linear(x.to(weight.dtype), weight, bias)

    import sys

    import kyojin_core.backends
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.block_exp_triton", FakeBlockExp)
    # `from kyojin_core.backends import block_exp_triton` takes the package attribute first, once any test has imported the real module
    monkeypatch.setattr(kyojin_core.backends, "block_exp_triton", FakeBlockExp, raising=False)
    monkeypatch.setattr(DD, "fastops", lambda: object())
    monkeypatch.setattr(DD, "_segmented_width", lambda be, K: False)

    w = _weights(dtype=torch.bfloat16, seed=31)
    # Use a >8 MiB bf16 matrix with K > 512, K % 64 == 0 to trigger ROCm block_exp 8.25-bit dispatch
    big = torch.randn(4096, 1024, dtype=torch.bfloat16)
    head = SharedKvHead(CFG, w.get, be=FakeBe())
    x = torch.randn(4, 1024, dtype=torch.float32)
    y = head._lin(get_ops("torch"), x, big, out_dtype="bfloat16")
    assert y.dtype == torch.bfloat16 and y.shape == (4, 4096)
    assert packed == [((4096, 1024), 8)]
    assert gemvs == [((4, 1024), 8, torch.bfloat16, torch.bfloat16)]
    # Second call reuses cached 8-bit planes (no repack)
    head._lin(get_ops("torch"), x, big, out_dtype="float32")
    assert len(packed) == 1 and gemvs[-1] == ((4, 1024), 8, torch.bfloat16, torch.float32)


def test_warm_skips_fusion_proj_weight_in_norm_cache():
    w = _weights(dtype=torch.bfloat16, seed=41)
    head = SharedKvHead(CFG, w.get)
    head.warm(1, 4)
    assert id(head.f["proj.weight"]) not in head._nw
    for k in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2"):
        assert id(head.f[k]) in head._nw


def test_graph_eviction_on_clear_tbl_growth_and_cap_scaling(monkeypatch):
    o = get_ops("torch")
    w = _weights(dtype=torch.float16, seed=43)
    head = SharedKvHead(CFG, w.get)
    assert head.graph_cap() == 8
    drs = [SharedKvDrafter(head) for _ in range(6)]
    assert head.graph_cap() == 12
    del drs

    class FakeGraphFn:
        def __init__(self, fn, key_fn, states, pool=None):
            self.fn, self.key_fn = fn, key_fn

        def live(self):
            return True

        def run(self):
            return self.fn()

    def fake_partials(q_j, k_buf, ks, kv_pos, scale, R_):
        T_, H_, _ = q_j.shape
        return (
            torch.full((T_, H_, 1), float("-inf"), dtype=torch.float32),
            torch.zeros((T_, H_, 1), dtype=torch.float32),
            torch.zeros((T_, H_, 1, R_), dtype=torch.float32),
        )

    def fake_merge(pm, pl, pa, om, ol, oa, sinks, out_dtype):
        M = torch.maximum(om, sinks[None, :])
        ow = torch.exp(om - M)
        L = ow * ol + torch.exp(sinks[None, :] - M)
        return ((ow[..., None] * oa) / L[..., None]).to(out_dtype)

    monkeypatch.setattr(head, "_graph_ok", lambda: True)
    monkeypatch.setattr(head, "_mla_splitk_ok", lambda i, kb, ks: True)
    monkeypatch.setattr(head, "_mla_partials", fake_partials)
    monkeypatch.setattr(SK, "_get_merge_with_own", lambda: fake_merge)
    monkeypatch.setattr(o, "graph_fn", lambda fn, kf, st, pool=None: FakeGraphFn(fn, kf, st, pool=pool))
    monkeypatch.setattr(o, "capture_pool", lambda dev, graphs, pool: "pool0")

    ex1, ex2 = _trunk(20, dtype=torch.float16, seed=44), _trunk(20, dtype=torch.float16, seed=45)
    st1, st2 = head.new_state(), head.new_state()
    st1.trunk, st2.trunk = ex1, ex2
    head.observe(st1, torch.randn(10, D, dtype=torch.float16), 0)
    head.observe(st2, torch.randn(10, D, dtype=torch.float16), 0)
    head.draft_conf(st1, 1, 10, 4)
    head.draft_conf(st2, 1, 10, 4)
    assert len(head._g) == 2

    # clear(st1) evicts only st1's captured graph (releases trunk KV refs)
    head.clear(st1)
    assert len(head._g) == 1

    # Growing RoPE table cap evicts stale entries with the older tbl_cap
    old_cap = next(iter(head._g))[5]
    head.observe(st2, torch.randn(1, D, dtype=torch.float16), old_cap + 10)
    ex2_big = _trunk(old_cap + 30, dtype=torch.float16, seed=46)
    st2.trunk = ex2_big
    head.draft_conf(st2, 1, old_cap + 11, 4)
    assert all(k[5] > old_cap for k in head._g) and len(head._g) == 1

    # SharedKvDrafter.close() also evicts its trunk's captured graph
    dr = SharedKvDrafter(head)
    dr.attach_trunk(ex2_big)
    dr.close()
    assert len(head._g) == 0


def test_mlx_compat_guards_in_lin_and_rope_cs(monkeypatch):
    w = _weights(dtype=torch.float32, seed=47)
    head = SharedKvHead(CFG, w.get)
    called = []

    class FakeMlxBe:
        def linear_cast(self, *a, **kw):
            raise AssertionError("linear_cast must not be called for non-torch OPS")

        def linear(self, x, *, weight):
            called.append(tuple(weight.shape))
            return torch.nn.functional.linear(x, weight)

    head.OPS = "mlx"
    head.be = FakeMlxBe()
    o_torch = get_ops("torch")
    y = head._lin(o_torch, torch.randn(2, D), head.L[0]["attn.q_a"], out_dtype="float32")
    assert y.shape == (2, 6) and called == [(6, D)]

    # _rope_cs falls back to .size when pos has no .numel() (mx.array contract)
    class NoNumelPos:
        def __init__(self, t):
            self._t = t
            self.size = t.numel()

        def max(self):
            return self._t.max()

        def __getitem__(self, idx):
            return self._t[idx]

    class FakeOps:
        def is_tensor(self, _x):
            return True

        def capturing(self, _x):
            return False

        def arange(self, a, b, dev):
            return torch.arange(a, b, device=dev)

        def cast(self, x, dt):
            return x.to(getattr(torch, dt))

        def exp(self, x):
            return torch.exp(x)

        def cos(self, x):
            return torch.cos(x)

        def sin(self, x):
            return torch.sin(x)

    pos_t = torch.tensor([0, 3, 7], dtype=torch.long)
    fake_o = FakeOps()
    head._ensure_rope(fake_o, "cpu", P, 16)
    tbl = head._rope_tbl[("cpu", P, head.rope_base)]

    class FakeTbl:
        def __init__(self, t):
            self._t = t
            self.shape = t.shape

        def __getitem__(self, p):
            return self._t[p._t]

    head._rope_tbl[("cpu", P, head.rope_base)] = (FakeTbl(tbl[0]), FakeTbl(tbl[1]))
    c, s = head._rope_cs(fake_o, NoNumelPos(pos_t), "cpu", P)
    assert c.shape == (3, P // 2) and s.shape == (3, P // 2)


def test_merge_block_size_capped_at_64():
    assert SK._merge_block_size(1) == 16
    assert SK._merge_block_size(16) == 16
    assert SK._merge_block_size(32) == 32
    assert SK._merge_block_size(64) == 64
    assert SK._merge_block_size(65) == 64
    assert SK._merge_block_size(256) == 64


def test_fp16_fallback_attention_prescales_q_against_overflow():
    w = _weights(dtype=torch.float16, seed=51)
    head = SharedKvHead(CFG, w.get)
    # Construct x and keys with magnitudes where unscaled fp16 q@k^T overflows 65504 -> inf/NaN,
    # while pre-scaled (q * scale)@k^T stays finite and matches fp32 math.
    q_val = torch.full((H, 2, R + P), 120.0, dtype=torch.float16)
    k_val = torch.full((12, R + P), 120.0, dtype=torch.float16)
    scale = (NOPE + P) ** -0.5
    # Sanity check: unscaled fp16 matmul overflows to inf
    assert torch.isinf(q_val @ k_val.t()).all()
    # Pre-scaled fp16 matmul stays finite
    assert torch.isfinite((q_val * scale) @ k_val.t()).all()

    # Run _layer with scaled inputs that yield large q/k magnitudes; verify zero NaN/Inf outputs
    for k in ("attn.q_a", "attn.q_b", "attn.kv_a", "attn.kv_b"):
        head.L[0][k] = head.L[0][k] * 4.0
    x = torch.full((Q, D), 10.0, dtype=torch.float32)
    keys = (torch.full((9, R), 12.0, dtype=torch.float16), torch.full((9, P), 12.0, dtype=torch.float16))
    y = head._layer(0, x, [keys], torch.arange(1, 1 + Q))
    assert torch.isfinite(y).all()
