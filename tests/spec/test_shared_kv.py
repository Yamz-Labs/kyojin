# SPDX-License-Identifier: MIT
"""spec/heads/shared_kv on CPU: the name rows of the pack, the rope, the draft pass against a per-head reference, sync and rewind rules."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.ops import get_ops
from kyojin_core.spec.heads.shared_kv import SharedKvDrafter, SharedKvHead, rms, rope_pairs
from kyojin_core.weights.names import load_table

D, H, NOPE, P, VD, R, V, Q, C = 16, 2, 6, 4, 8, 8, 32, 7, 4
CFG = {"draft.kv_layers": [1, 3], "draft.slots": Q, "draft.mask_token_id": 5, "draft.eps": 1e-5, "attention.kv_lora_rank": R,
       "rope.freq_base": 1e4, "attention.head_count": [H] * 4, "rope.dimension_count": P}


def _weights():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    w = {"embed.weight": r(V, D), "head.weight": r(V, D), "dfly.fusion.enorm.weight": torch.ones(D), "dfly.fusion.hnorm.weight": torch.ones(D),
         "dfly.fusion.proj.weight": r(D, 2 * D), "dfly.fusion.gate": r(D), "dfly.fusion.gate1": r(D), "dfly.fusion.gate2": r(D),
         "dfly.final_norm.weight": torch.ones(D), "dfly.lc.hidden_norm.weight": torch.ones(D), "dfly.lc.embed_norm.weight": torch.ones(D),
         "dfly.lc.gate.weight": r(C, 2 * D), "dfly.lc.up.weight": r(C, 2 * D), "dfly.lc.down.weight": r(3, C), "dfly.lc.out.weight": r(V, 3),
         "dfly.lc.slot_scale": torch.ones(Q), "dfly.conf.weight": r(1, D + 3), "dfly.conf.bias": torch.zeros(1)}
    for i in range(2):
        p = f"dfly.{i}."
        for n, s in (("input_norm", (D,)), ("attn.q_a", (6, D)), ("attn.q_a_norm", (6,)), ("attn.q_b", (H * (NOPE + P), 6)),
                     ("attn.kv_a", (R + P, D)), ("attn.kv_a_norm", (R,)), ("attn.kv_b", (H * (NOPE + VD), R)), ("attn.gate", (H * VD, D)),
                     ("attn.o", (D, H * VD)), ("attn.post_norm", (D,)), ("ffn_norm", (D,)), ("mlp.gate", (20, D)), ("mlp.up", (20, D)),
                     ("mlp.down", (D, 20))):
            w[p + n + ".weight"] = torch.ones(s) if len(s) == 1 else r(*s)
        w[p + "attn.sinks"] = r(H)
    return w


def _trunk(n):
    g = torch.Generator().manual_seed(1)
    ex = type("Ex", (), {})()
    ex.state = {f"kv{i}": {"k": torch.randn(n + 8, R + P, generator=g)} for i in (1, 3)}
    return ex


def test_every_draft_tensor_has_a_name_row():
    t = load_table("hy4")
    assert t.map("hf", "model.dfly_layers.4.self_attn.kv_b_proj.weight") == "dfly.4.attn.kv_b.weight"
    assert t.map("hf", "model.dfly_layers.mtp_fusion.gate2") == "dfly.fusion.gate2"
    spec = json.load(open(os.path.join(os.path.dirname(__file__), "../../kyojin_core/weights/tables/hy4.json")))
    names = [c for n, c, *_ in spec["hf"] if n.startswith("model.dfly_layers.")]
    want = {k.replace("dfly.0.", "dfly.{L}.") for k in _weights() if k.startswith("dfly.") and not k.startswith("dfly.1.")}
    assert want == set(names)


def test_rope_is_the_trunk_rope():
    from kyojin_core.backends.torch_ref import TorchRef
    x, pos = torch.randn(5, 3 * 8), torch.arange(100, 105)
    ref = TorchRef("cpu").rope_heads(x, pos, dims=8, base=1e4, head_dim=8, mode="norm")
    got = rope_pairs(get_ops("torch"), x.reshape(5, 3, 8).transpose(0, 1), pos, 1e4).transpose(0, 1).reshape(5, -1)
    torch.testing.assert_close(got, ref.reshape(5, -1).float(), atol=1e-4, rtol=1e-4)


def test_layer_matches_a_per_head_reference():
    w = _weights()
    head = SharedKvHead(CFG, w.get)
    x, pos = torch.randn(Q, D), torch.arange(9, 9 + Q)
    keys = (torch.randn(9, R), torch.randn(9, P))
    got = head._layer(0, x, [keys], pos)
    o = get_ops("torch")
    p = "dfly.0."
    m = lambda a, n: a @ w[p + n + ".weight"].t()
    norm = lambda a, n: rms(o, a, w[p + n + ".weight"], 1e-5)
    h = norm(x, "input_norm")
    q = m(norm(m(h, "attn.q_a"), "attn.q_a_norm"), "attn.q_b").reshape(Q, H, NOPE + P)
    kva = m(h, "attn.kv_a")
    lat = torch.cat((keys[0], rms(o, kva[:, :R], w[p + "attn.kv_a_norm.weight"], 1e-5)))
    kpe = torch.cat((keys[1], rope_pairs(o, kva[:, R:], pos, 1e4)))
    up = w[p + "attn.kv_b.weight"].reshape(H, NOPE + VD, R)
    out = torch.zeros(Q, H, VD)
    for j in range(Q):
        for a in range(H):
            k = torch.cat((lat[:9 + j + 1] @ up[a, :NOPE].t(), kpe[:9 + j + 1]), -1)
            qq = torch.cat((q[j, a, :NOPE], rope_pairs(o, q[j, a, NOPE:][None], pos[j:j + 1], 1e4)[0]))
            s = torch.cat((k @ qq * (NOPE + P) ** -0.5, w[p + "attn.sinks"][a:a + 1])).softmax(0)[:-1]
            out[j, a] = s @ (lat[:9 + j + 1] @ up[a, NOPE:].t())
    y = x + norm(m(out.reshape(Q, -1) * torch.sigmoid(m(h, "attn.gate")), "attn.o"), "attn.post_norm")
    h2 = norm(y, "ffn_norm")
    y = y + m(torch.nn.functional.silu(m(h2, "mlp.gate")) * m(h2, "mlp.up"), "mlp.down")
    torch.testing.assert_close(got, y, atol=1e-4, rtol=1e-4)


def test_drafts_only_in_step_and_rewinds():
    d = SharedKvDrafter(SharedKvHead(CFG, _weights().get), depth=4)
    d.attach_trunk(_trunk(12))
    d.reset(list(range(1, 13)))
    assert d.propose_conf(4) == ([], [])                      # no tap row yet
    d.prefill_chunk(torch.randn(11, D), 0)
    toks, conf = d.propose_conf(4)
    assert len(toks) == 4 and len(conf) == 4 and all(0 < c < 1 for c in conf)
    more, _ = d.extend_conf(9)
    assert len(more) <= Q - 4
    assert d.propose(Q + 5)[:4] == toks                        # capped at the block, same text same drafts
    d.push([3])
    assert d.propose(4) == []                                  # a token without its tap row
    d.feed(torch.randn(1, D))
    assert len(d.propose(4)) == 4
    assert d.can_reuse_prefix([], 6) and d.reuse_prefix(list(range(1, 13)), 6) and d.state.n_ctx == 6
    assert len(d.ids) == 12 and len(d.propose(4)) == 0         # the rows of the uncached suffix are still to come
    d.feed(torch.randn(5, D))
    assert d.state.n_ctx == 11 and len(d.propose(4)) == 4


def test_no_trunk_no_draft():
    d = SharedKvDrafter(SharedKvHead(CFG, _weights().get))
    d.reset([1, 2])
    d.feed(torch.randn(1, D))
    assert d.propose(3) == []


def test_a_drafter_that_joins_mid_prompt_takes_the_text_position():
    d = SharedKvDrafter(SharedKvHead(CFG, _weights().get))
    d.attach_trunk(_trunk(12))
    d.reset(list(range(1, 13)))
    d.feed(torch.randn(3, D))                                  # only the rows after a prefix hit
    assert len(d.propose(3)) == 3 and d.state.n_ctx == 11


def test_admission_reads_the_drafter_s_bytes():
    from kyojin_core.server import batch_vram
    d = SharedKvDrafter(SharedKvHead(CFG, _weights().get))
    assert d.context_bytes() == 0
    d.reset([1, 2, 3])
    d.feed(torch.randn(3, D))
    assert d.state.n_ctx == 3 and d.context_bytes() == 3 * D * 4     # reading the state reads the queued rows
    assert batch_vram.drafter_fixed({"dr": d}) == 3 * D * 4


def _session(head, n, seed):
    d = SharedKvDrafter(head, depth=4)
    g = torch.Generator().manual_seed(seed)
    ex = _trunk(n)
    ex.state = {k: {"k": torch.randn(n + 8, R + P, generator=g)} for k in ex.state}
    d.attach_trunk(ex)
    d.reset(list(range(1, n + 1)))
    d.prefill_chunk(torch.randn(n - 1, D, generator=g), 0)
    return d


def test_batched_pass_drafts_what_each_session_drafts_alone():
    head = SharedKvHead(CFG, _weights().get)
    drs = [_session(head, n, i) for i, n in enumerate((12, 30, 7))]
    alone = [d.propose_conf(4) for d in drs]
    toks, ps = SharedKvDrafter.batch_propose(drs, 4)
    assert [list(t) for t in toks] == [a[0] for a in alone]
    for p, a in zip(ps, alone):
        assert p == pytest.approx(a[1], abs=1e-5)
    drs[1].push([3])                                            # one session out of step: it drafts nothing, the others do
    toks, _ = SharedKvDrafter.batch_propose(drs, 4)
    assert toks[1] == [] and toks[0] == alone[0][0] and toks[2] == alone[2][0]
    drs[1].feed(torch.randn(1, D))                              # committed: drafts again; then rewound, drafts nothing until in step
    assert len(SharedKvDrafter.batch_propose(drs, 4)[0][1]) == 4
    drs[0].head.truncate(drs[0].state, 9)
    assert SharedKvDrafter.batch_propose(drs, 4)[0][0] == []


def test_batched_slot_contract():
    head = SharedKvHead(CFG, _weights().get)
    d = SharedKvDrafter(head)
    assert d.slot_head and d.m is head and d.batch_draft is not None
    d.attach_trunk(_trunk(12))
    d.reset(list(range(1, 13)))
    assert d.pending() is None                                  # no tap row yet
    d.feed(torch.randn(3, D))                                   # joined at a prefix hit: the context takes the text position
    assert d.pending() == 11


def test_q8_latent_keys_are_read_through_their_scales():
    from kyojin_core.kv import mla_q8 as MQ
    R64 = 64
    k = torch.randn(10, R64)
    st = {}
    MQ.alloc(st, 16, R64, 0, "cpu")
    MQ.write(st, k, 0)
    head = SharedKvHead(dict(CFG, **{"attention.kv_lora_rank": R64}), _weights().get)
    head.P = 0
    s = head.new_state()
    s.trunk = type("Ex", (), {"state": {"kv1": st}})()
    lat, _ = head._keys(s, 0, 9)
    torch.testing.assert_close(lat, k[:9], atol=float(k.abs().max()) / 200, rtol=0)


def test_a_pass_runs_only_the_rows_it_drafts():
    head = SharedKvHead(CFG, _weights().get)
    drs = [_session(head, n, i) for i, n in enumerate((12, 30))]
    seen, layer = [], head._layer
    head._layer = lambda i, x, keys, pos: (seen.append(x.shape[0]), layer(i, x, keys, pos))[1]
    full = SharedKvDrafter.batch_propose(drs, Q)
    for n in (1, 2, 3):
        seen.clear()
        toks, ps = SharedKvDrafter.batch_propose(drs, n)
        assert seen == [len(drs) * n] * len(CFG["draft.kv_layers"])
        assert [list(t) for t in toks] == [list(t)[:n] for t in full[0]]        # the block is causal: a prefix is the same drafts
        for p, f in zip(ps, full[1]):
            assert p == pytest.approx(f[:n], abs=1e-5)


def test_key_window(monkeypatch):
    w = _weights().get
    whole, wide = SharedKvHead(CFG, w), SharedKvHead(dict(CFG, **{"draft.key_window": 64}), w)
    a, b = (_session(h, 30, 3).propose_conf(4) for h in (whole, wide))
    assert whole.key_window == 0 and a[0] == b[0] and a[1] == pytest.approx(b[1], abs=1e-6)     # shorter than the window: every key
    monkeypatch.setenv("KYOJIN_DRAFT_KEY_WINDOW", "16")
    head = SharedKvHead(CFG, w)
    for n in (64, 400, 3000):                                   # the keys one pass reads do not grow with the context
        d = _session(head, n, 1)
        d.ids[-1] = 1                                          # an id of the fake vocabulary
        d.state.trunk = d.trunk
        lat, kpe = head._keys(d.state, 0, n - 1)
        assert lat.shape == (16, R) and kpe.shape == (16, P)
        torch.testing.assert_close(lat, d.trunk.state["kv1"]["k"][n - 17:n - 1, :R])
        assert len(d.propose_conf(4)[0]) == 4


def test_graph_cap_follows_the_live_drafters():
    from kyojin_core.spec.heads.context_drafter import ContextHead
    head = ContextHead()
    user = type("User", (), {})
    users = [user() for _ in range(8)]
    for u in users:
        head.add_user(u)
    assert head.graph_cap() == 16
    del users[2:], u
    assert head.graph_cap() == ContextHead.MAX_GRAPHS


@pytest.mark.parametrize("how", ["reuse", "clone"])
def test_a_prefix_hit_keeps_the_uncached_suffix(how):
    head = SharedKvHead(CFG, _weights().get)
    d = src = _session(head, 12, 0)
    prompt = list(range(1, 9)) + [20, 21, 22, 23]                # 8 rows shared, 4 new
    if how == "reuse":
        assert d.reuse_prefix(prompt, 8)
    else:
        d = SharedKvDrafter(head, depth=4)
        d.attach_trunk(src.trunk)
        assert d.clone_from(src, prompt, 8)
    assert d.ids == prompt and d.state.n_ctx == 8
    d.feed(torch.randn(3, D))                                    # the suffix before the anchor
    assert d.pending() == 11 and len(d.propose(4)) == 4


class _Noise:
    """a sampler's noise as the head reads it: Exp(1) rows of the next positions, all 1 (no preference) but the tokens `favour` {position: token}"""
    _V = V

    def __init__(self, favour=None, temperature=0.9):
        self.sp = type("SP", (), {"temperature": temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0})()
        self.favour = favour or {}

    def noise(self, at, width, device):
        e = torch.ones(len(at), width, device=device)
        for s, t in self.favour.items():
            e[s, t] = 1e-19
        return e

    def foresee(self, *a, **k):
        raise AssertionError("the chain ranks in the pass")


def _ranked(head, drs, picks, depth=4):
    from kyojin_core.spec.batch_spec import ranked
    with ranked(drs, picks):                                        # the served batch's way in
        toks, ps = SharedKvDrafter.batch_propose(drs, depth)
        return [list(t) for t in toks], ps, [d.shown for d in drs]


def test_a_sampled_draft_is_picked_with_its_requests_noise():
    head = SharedKvHead(CFG, _weights().get)
    drs = [_session(head, n, i) for i, n in enumerate((12, 30, 7))]
    plain = [d.propose(4) for d in drs]
    toks, _, shown = _ranked(head, drs, [_Noise(), None, None])
    assert toks == plain and shown[1:] == [None, None]              # flat noise changes nothing; a greedy lane is never ranked
    ids, aux = shown[0]
    K = head.CANDIDATES
    assert ids.shape == (4, K) and aux.shape == (4, K * K + K) and [int(x) for x in ids[:, 0]] == plain[0]
    want = int(ids[0, 3])                                           # the drafter's 4th candidate of slot 0 wins the race the target will run
    toks, _, shown = _ranked(head, drs, [None, None, _Noise()])
    assert toks == plain
    toks, _, shown = _ranked(head, drs, [_Noise({0: want}), None, None])
    assert toks[0][0] == want and toks[1:] == plain[1:]
    assert toks[0] == _ranked(head, drs[:1], [_Noise({0: want})])[0][0]        # in a batch as alone
    ids, aux = shown[0]
    head.learn_drawn(toks[0], shown[0])                             # every drafted token drawn: all four positions teach the trust
    assert head.trust.n == 4 and all(0.0 <= float(v) <= head.trust.LIMIT for v in head.trust.ab)
    assert int(np.isfinite(aux[:, :K * K]).sum()) == 4 * K          # one row of probabilities a position: the one after the token taken before
    head.learn_drawn([int(ids[0, 1]), int(ids[1, 0])], shown[0])    # the target left the chain at slot 0: slot 1's probabilities are not its own
    assert head.trust.n == 5


def test_no_ranking_without_noise():
    head = SharedKvHead(CFG, _weights().get)
    d = _session(head, 12, 0)
    plain = d.propose(4)
    unborn = _Noise({0: 3})
    unborn._V = 0                                                   # nothing drawn yet: its rows' width is unknown
    toks, _, shown = _ranked(head, [d], [unborn])
    assert toks == [plain] and shown == [None]


def test_a_greedy_batch_disarms_the_sampler_a_lone_run_left():
    head = SharedKvHead(CFG, _weights().get)
    d = _session(head, 12, 0)
    plain = d.propose(4)
    head.rank_with(_Noise({0: 3}))                                  # armed by a lone sampled run, which is gone
    assert [list(t) for t in SharedKvDrafter.batch_propose([d], 4)[0]] == [plain] and head.shown() is None


def _gpu_drafters(store):
    """a bf16 head on the card over a trunk whose latent keys are stored in `store`, and two drafters at different positions"""
    H, R, P, D = 16, 64, 16, 32
    cfg = dict(CFG, **{"attention.kv_lora_rank": R, "rope.dimension_count": P, "attention.head_count": [H] * 4})
    g = torch.Generator().manual_seed(0)
    small = _weights()
    w = {}
    for name, t in small.items():
        s = list(t.shape)
        if name in ("embed.weight", "head.weight"):
            s = [V, D]
        elif ".attn.q_b" in name:
            s = [H * (NOPE + P), 6]
        elif ".attn.kv_a." in name:
            s = [R + P, D]
        elif ".attn.kv_a_norm" in name:
            s = [R]
        elif ".attn.kv_b" in name:
            s = [H * (NOPE + VD), R]
        elif ".attn.gate" in name:
            s = [H * VD, D]
        elif ".attn.o." in name:
            s = [D, H * VD]
        elif ".attn.sinks" in name:
            s = [H]
        elif name.startswith("dfly.lc.out"):
            s = [V, 3]
        elif name.startswith("dfly.lc.gate") or name.startswith("dfly.lc.up"):
            s = [C, 2 * D]
        elif name.startswith("dfly.conf.weight"):
            s = [1, D + 3]
        elif name == "dfly.fusion.proj.weight":
            s = [D, 2 * D]
        elif ".mlp.down" in name:
            s = [D, 20]
        elif ".mlp." in name:
            s = [20, D]
        elif ".attn.q_a." in name or ".attn.kv_a." in name:
            s = [6, D]
        elif len(s) == 1 and s[0] == 16:
            s = [D]
        w[name] = (torch.ones(s) if len(s) == 1 and "norm" in name else torch.randn(s, generator=g) * 0.3).to("cuda", torch.bfloat16)
    ex = type("Ex", (), {})()
    ex.state = {f"kv{i}": {"k": (torch.randn(64, R + P, generator=g) * 0.5).to("cuda", store)} for i in (1, 3)}
    drs = []
    head = SharedKvHead(cfg, w.get, device="cuda")
    for n in (12, 30):
        d = SharedKvDrafter(head, depth=4)
        d.attach_trunk(ex)
        d.reset(list(range(1, n + 1)))
        d.prefill_chunk((torch.randn(n - 1, D, generator=g)).to("cuda", torch.bfloat16), 0)
        drs.append(d)
    return head, drs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the captured pass needs a GPU")
@pytest.mark.parametrize("store", [torch.bfloat16, torch.float16])
def test_a_captured_ranked_draft_is_the_eager_one(store, monkeypatch):
    head, drs = _gpu_drafters(store)

    def run(graph, picks):
        monkeypatch.setattr(head, "_graph_ok", lambda: graph)
        head.trust = None
        toks, ps, shown = _ranked(head, drs, picks)
        return toks, shown

    favour = [_Noise({0: 7, 2: 9}), None]
    for picks in (favour, [None, None], [_Noise(), _Noise({1: 3})]):
        eager, a = run(False, picks)
        for _ in range(3):                                          # recorded, then replayed with new noise
            got, b = run(True, picks)
            assert got == eager
            for x, y in zip(a, b):
                assert (x is None) == (y is None) and (x is None or np.array_equal(x[0], y[0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the split-K kernel needs a GPU")
def test_a_16_bit_store_of_another_type_takes_the_split_kernel(monkeypatch):
    head, drs = _gpu_drafters(torch.float16)
    k = drs[0].state.trunk.state["kv1"]["k"] if drs[0].state.trunk else drs[0].trunk.state["kv1"]["k"]
    assert head._mla_splitk_ok(0, k, None)
    calls = []
    real = head._mla_partials
    monkeypatch.setattr(head, "_mla_partials", lambda *a: calls.append(a[0].dtype) or real(*a))
    head.trust = None
    split, ps, _ = _ranked(head, drs, [None, None])
    assert calls
    monkeypatch.setattr(head, "_mla_splitk_ok", lambda i, kb, ks: False)             # the whole store cast and scored by torch
    dense, qs, _ = _ranked(head, drs, [None, None])
    assert split == dense
    for x, y in zip(ps, qs):
        assert x == pytest.approx(y, abs=2e-2)


def test_the_split_kernel_takes_either_16_bit_store():
    from kyojin_core.backends import draft_attn as DA
    for store in (torch.float16, torch.bfloat16):
        assert DA.latent_row_ok(32, 512, 64, "bfloat16", torch.zeros(8, 576, dtype=store), None)
    assert not DA.latent_row_ok(32, 512, 64, "bfloat16", torch.zeros(8, 576, dtype=torch.float32), None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the split-K kernel needs a GPU")
@pytest.mark.parametrize("n_heads", [32, 64])
def test_the_block_rows_folded_into_heads_give_the_same_partials(n_heads):
    """rows that share a position go to the kernel as T x H heads of one row (SharedKvHead._mla_partials): same bits, the keys staged less often"""
    from kyojin_core.backends import draft_attn as DA
    R, P, T = 512, 64, 4
    g = torch.Generator().manual_seed(0)
    k = (torch.randn(40000, R + P, generator=g) * 0.3).to("cuda", torch.float16)
    q = (torch.randn(T, n_heads, R + P, generator=g) * 0.3).to("cuda", torch.float16)
    head = SharedKvHead(CFG, _weights().get)
    scale = (R + P) ** -0.5
    for live in (100, 5000, 40000):
        pos = torch.full((T,), live - 1, dtype=torch.int64, device="cuda")
        pm, pl, pa = DA.latent_partials(q, k, None, pos, scale, R, 0)
        fm, fl, fa = head._mla_partials(q, k, None, pos, scale, R)
        used = pm > float("-inf")                                      # an idle split writes only its maximum
        assert torch.equal(pm, fm) and torch.equal(pl[used], fl[used]) and torch.equal(pa[used], fa[used])
