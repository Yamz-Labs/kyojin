"""token_indexer under the slot arena (graph/arena.py): every bucket row's keys, selection and selected-key attention through the device slot table give what
each session gives alone, across a set change (a join, a leave, a grown store) with no rebuild of the arena. Needs a GPU."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

D, IH, ID, NH, HD = 512, 4, 128, 8, 64          # hidden, index heads x width, attention heads x width (one K / V head)


def _be():
    from kyojin_core.backends.registry import backend_class
    return backend_class("rocm" if torch.version.hip else "cuda")("cuda")


@pytest.mark.parametrize("top_k", [64, 4096])   # 64: keys are selected; 4096: every row keeps every key (plain causal attention)
def test_arena_index_and_selected_attention_match_each_session(top_k):
    from kyojin_core.graph.arena import SlotArena
    from kyojin_core.graph.qsa_allow import KeyAllow
    be, dev = _be(), "cuda"
    g = torch.Generator(device=dev).manual_seed(3)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev) * 0.3
    ik = dict(n_head=IH, head_dim=ID, top_k=top_k, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev),
              k_norm=torch.ones(ID, device=dev), k_norm_bias=torch.zeros(ID, device=dev), wq=mk(IH * ID, D) * 0.1, wk=mk(ID, D) * 0.1, wts=mk(IH, D) * 0.1)
    ak = dict(n_head=NH, n_kv=1, head_dim=HD)
    node = lambda block, state, params, ins, outs: SimpleNamespace(block=block, state=state, params=params, ins=ins, outs=outs, weights={})
    graph = SimpleNamespace(nodes=[node("token_indexer", "idx", ik, ["x", "pos"], ["allow"]),
                                   node("attn_gqa", "kv", ak, ["q", "k", "v", "pos", "allow"], ["a"])])

    def session(n0):
        ix, kv = {}, {}
        pos = torch.arange(n0, device=dev)
        allow = be.token_indexer(mk(n0, D), pos, state=ix, **ik)
        be.attn_gqa(mk(n0, NH * HD), mk(n0, HD), mk(n0, HD), pos, allow, window=0, state=kv, **ak)
        clone = lambda st: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        return SimpleNamespace(g=graph, state={"idx": ix, "kv": kv}), {"idx": clone(ix), "kv": clone(kv)}, n0

    arena = SlotArena(graph, 4, 2048, dev)
    live = [session(n) for n in (300, 40, 170)]
    assert arena.why_not(be, live[0][0]) is None
    version = None

    def step():
        nonlocal version
        sids = [id(ex) for ex, _, _ in live]
        for sid, (ex, _, _) in zip(sids, live):
            assert arena.adopt(sid, ex), arena.off_why
        B = 4
        slots = [arena.slot[s] for s in sids] + [arena.dummy] * (B - len(live))
        st = torch.tensor(slots, dtype=torch.int32, device=dev)
        arena.sync([ex for ex, _, _ in live], slots[:len(live)])
        arena.max_kv, arena.at = 512, None
        x, q, k, v = mk(B, D), mk(B, NH * HD), mk(B, HD), mk(B, HD)
        pos = torch.tensor([n for _, _, n in live] + [0] * (B - len(live)), device=dev)
        allow = be.token_indexer_batch(x, pos, states=arena.states_for("idx", st), rows=1, **ik)
        assert isinstance(allow, KeyAllow) if top_k < 512 else allow == [None] * B
        out = be.attn_gqa_batch(q, k, v, pos, allow, window=0, states=arena.states_for("kv", st), rows=1, **ak)
        for i, (ex, alone, n) in enumerate(live):
            a = be.token_indexer(x[i:i + 1], pos[i:i + 1], state=alone["idx"], **ik)
            want = be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], a, window=0, state=alone["kv"], **ak)
            if a is not None:
                assert torch.equal(allow.ids[i], a.ids[0]), f"lane {i} n={n}"
            torch.testing.assert_close(out[i:i + 1].float(), want.float(), rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(ex.state["idx"]["ikbuf"][:n + 1], alone["idx"]["ikbuf"][:n + 1], rtol=1e-5, atol=1e-5)
            assert torch.equal(ex.state["kv"]["kk"][:, :n + 1], alone["kv"]["kk"][:, :n + 1])
            for s in (ex.state["idx"], ex.state["kv"]):
                s["n"] = n + 1
            live[i] = (ex, alone, n + 1)
        assert version in (None, arena.version)                 # a set change writes address rows, it never reallocates the arena
        version = arena.version

    step()
    live.append(session(90))                                     # a join
    step()
    arena.release(id(live.pop(1)[0]))                            # a leave
    step()
    from kyojin_core.backends import tokidx_static
    ex, alone, n = live[0]                                       # a regrown index buffer: its address row follows
    for st in (ex.state["idx"], alone["idx"]):
        tokidx_static.ensure(st, st["ikbuf"].shape[0] + 1, ID, st["ikbuf"].device)
    step()
    live[:] = live[:1]                                           # one row: its slot read in place
    step()


@pytest.mark.parametrize("rows", [1, 3])        # 3: a verify, each slot's state through the session's own call
def test_arena_gated_delta_product_matches_each_session(rows):
    from kyojin_core.graph.arena import SlotArena
    be, dev = _be(), "cuda"
    g = torch.Generator(device=dev).manual_seed(5)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev) * 0.3
    NK, DK, DV, NHH, W = 4, 64, 32, 3, 256
    C = NK * DK * (1 + NHH) + NK * NHH * DV
    p = dict(n_k=NK, n_v=NK, dk=DK, dv=DV, conv_k=4, eps=1e-5, n_hh=NHH, gate_first=True)
    kw = dict(p, qkv=mk(C, W) * 0.1, z=mk(NK * DV, W) * 0.1, a=mk(NK, W) * 0.1, b=mk(NK * NHH, W) * 0.1, conv=mk(C * 4), A_log=mk(NK),
              dt_bias=mk(NK), norm=torch.ones(DV, device=dev), o=mk(W, NK * DV) * 0.1)
    graph = SimpleNamespace(nodes=[SimpleNamespace(block="gdn", state="rec", params=p, ins=["x"], outs=["y"], weights={})])

    def session(n0):
        st = {}
        be.gdn(mk(n0, W), state=st, **kw)
        return SimpleNamespace(g=graph, state={"rec": st}), {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}

    arena = SlotArena(graph, 4, 512, dev)
    live = [session(n) for n in (20, 9, 33)]
    assert arena.why_not(be, live[0][0]) is None
    for i, (ex, _) in enumerate(live):
        assert arena.adopt(i, ex), arena.off_why
    B = 4
    for step in range(2):
        st = torch.tensor([arena.slot[i] for i in range(len(live))] + [arena.dummy] * (B - len(live)), dtype=torch.int32, device=dev)
        x = mk(B * rows, W)
        out = be.gdn_batch(x, states=arena.states_for("rec", st), rows=rows, **kw)
        for i, (ex, alone) in enumerate(live):
            want = be.gdn(x[i * rows:(i + 1) * rows], state=alone, **kw)
            torch.testing.assert_close(out[i * rows:(i + 1) * rows].float(), want.float(), rtol=1e-3, atol=1e-3)
            for k in ("hist", "S"):
                torch.testing.assert_close(ex.state["rec"][k].float(), alone[k].float(), rtol=1e-3, atol=1e-3)
        arena.release(0 if step == 0 else 2)                     # a leave
        if step == 0:
            live[0] = session(12)                                # and a join into its slot
            assert arena.adopt(0, live[0][0]), arena.off_why
