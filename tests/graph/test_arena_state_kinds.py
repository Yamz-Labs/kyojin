"""what the slot arena takes is a property of the state: a fixed-size buffer is a row of one tensor, an fp16 KV store one address row that follows the store."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_mixers as M  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.arena import SlotArena  # noqa: E402

K, D = 3, 32


class Be(TorchRef):
    gated_short_conv, gated_short_conv_batch = M.gated_short_conv, M.gated_short_conv_batch


def _node(state, block, **kw):
    return types.SimpleNamespace(**{"state": state, "block": block, "params": {}, "weights": {}, "ins": ("q", "k", "v", "pos"), **kw})


def _arena(*nodes, slots=4):
    return SlotArena(types.SimpleNamespace(nodes=list(nodes)), slots, 256, "cpu")


def _ex(i, cap=16):
    kv = {k: torch.zeros(2, cap, 8, dtype=torch.half) for k in ("kk", "vv")}
    return types.SimpleNamespace(state={"c": {"conv": torch.full((K - 1, D), float(i))}, "a": {**kv, "n": 3}})


def test_rows_of_any_slots_are_those_of_the_sessions_own_calls():
    be, ar = Be(), _arena(_node("c", "gated_short_conv"))
    kw = dict(k=K, in_proj=torch.randn(3 * D, D), out_proj=torch.randn(D, D), conv=torch.randn(D, 1, K))
    exs = [_ex(i) for i in range(3)]
    own = [{"conv": e.state["c"]["conv"].clone()} for e in exs]
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))
    for sids in ([0, 1, 2], [2, 0], [1]):
        x = torch.randn(4, D)                                      # a bucket of 4: the last rows are padding
        slots = torch.tensor([ar.slot[s] for s in sids] + [ar.dummy] * (4 - len(sids)), dtype=torch.int32)
        got = be.gated_short_conv_batch(x, states=ar.states_for("c", slots), rows=1, **kw)
        for i, s in enumerate(sids):
            want = be.gated_short_conv(x[i:i + 1], state=own[s], **kw)
            # a BLAS rounds 4 rows and 1 row apart, by fp32 steps of the largest terms: outputs of thousands here, small elements by cancellation
            torch.testing.assert_close(got[i:i + 1], want, rtol=0, atol=1e-6 * want.abs().max().item())
            torch.testing.assert_close(exs[s].state["c"]["conv"], own[s]["conv"], rtol=1e-4, atol=1e-4)
    ar.stores["kv"], x = {}, torch.randn(1, D)                      # a one-row step over fp16 stores: the slot's own buffer, no slot table
    ar.at = ar.lone(1, [ar.slot[2]])
    got = be.gated_short_conv_batch(x, states=ar.states_for("c", torch.zeros(1, dtype=torch.int32)), rows=1, **kw)
    want = be.gated_short_conv(x, state=own[2], **kw)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6 * want.abs().max().item())
    torch.testing.assert_close(exs[2].state["c"]["conv"], own[2]["conv"], rtol=1e-4, atol=1e-4)
    assert ar.lone(1, [3]) == 3 and ar.lone(2, [3]) is None


def test_the_address_row_follows_a_store_that_grew():
    ar, exs = _arena(_node("a", "attn_gqa")), [_ex(0), _ex(1)]
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))
    slots, t = [ar.slot[0], ar.slot[1]], ar.t["a"]

    def holds():
        ar.sync(exs, slots)
        for e, s in zip(exs, slots):
            st, (k, v, cap) = e.state["a"], t["tab"][s].tolist()
            assert (t["pad"].data_ptr() + 2 * k, t["pad"].data_ptr() + 2 * v, cap) == (st["kk"].data_ptr(), st["vv"].data_ptr(), st["kk"].shape[1])
    holds()
    version = ar.version
    exs[1].state["a"].update({k: torch.zeros(2, 64, 8, dtype=torch.half) for k in ("kk", "vv")})
    assert ar.ready(1, exs[1])
    holds()
    assert ar.version == version                                   # nothing to capture again


def test_what_is_refused():
    be, ex = types.SimpleNamespace(gated_short_conv_batch=M.gated_short_conv_batch, attn_gqa_batch=Be.gated_short_conv_batch), _ex(0)
    ex.g = types.SimpleNamespace(nodes=[])
    ok = _arena(_node("c", "gated_short_conv"), _node("a", "attn_gqa"))
    assert ok.why_not(be, ex) is None
    assert not ok.plan(ex, 4) and "verify rows" in ok.off_why
    assert "window" in _arena(_node("a", "attn_gqa", params={"window": 64})).why_not(be, ex)
    assert "kpool_index" in _arena(_node("x", "kpool_index")).why_not(be, ex)



def test_a_wave_of_joins_is_one_address_write(monkeypatch):
    ar, exs = _arena(_node("a", "attn_gqa"), _node("b", "attn_gqa")), [_ex(0), _ex(1)]
    for e in exs:
        e.state["b"] = {k: v.clone() if hasattr(v, "clone") else v for k, v in e.state["a"].items()}
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))
    wrote, one = [], ar._address
    monkeypatch.setattr(ar, "_address", lambda moved: (wrote.append(len(moved)), one(moved))[1])
    slots = [ar.slot[0], ar.slot[1]]
    ar.sync(exs, slots)
    ar.sync(exs, slots)
    assert wrote == [4]
    for name in ("a", "b"):
        t = ar.t[name]
        for e, s in zip(exs, slots):
            k, v, cap = t["tab"][s].tolist()
            assert (t["pad"].data_ptr() + 2 * k, t["pad"].data_ptr() + 2 * v, cap) == (e.state[name]["kk"].data_ptr(), e.state[name]["vv"].data_ptr(), e.state[name]["kk"].shape[1])


def test_indexer_and_ngram_rows_of_any_slots_are_those_of_the_sessions_own_calls():
    """both are fixed-size states: the arena pass of shuffled slots + a padding row = each session's own call; the indexer's budget bounds the arena"""
    be, n, hd, r, keep = TorchRef(), 2, 8, 4, 9                                  # keep: (conv_k - 1) * ngram_size
    ar = _arena(_node("q", "qsa_indexer", params={"budget": 64}, outs=("allow",)), _node("p", "ple_ngram"),
                _node("a", "attn_gqa", ins=("q", "k", "v", "pos", "allow")))
    hooks = types.SimpleNamespace(qsa_indexer_batch=be.qsa_indexer_batch, ple_ngram_batch=be.ple_ngram_batch, attn_gqa_batch=Be.gated_short_conv_batch)
    assert ar.why_not(hooks, types.SimpleNamespace(g=types.SimpleNamespace(nodes=[_node("p", "ple_ngram")]))) is None and ar.max_pos == 64

    ar = _arena(*ar.nodes[:2])                                                         # the attention node has its own tests
    torch.manual_seed(0)
    qsa = dict(n_head=2, head_dim=hd, budget=64, compress_ratio=r, rope_dim=4, rope_base=1e4, eps=1e-6,
               qk=torch.randn(3 * hd, D), q_norm=torch.randn(hd), k_norm=torch.randn(hd))
    exs = [types.SimpleNamespace(state={"q": {"tail_k": torch.randn(r, hd), "blk_k": torch.randn(32, hd), "n": 5 + i, "_blk_ids": torch.arange(32)},
                                        "p": {"conv": torch.randn(keep, n * D)}}) for i in range(3)]
    own = [{k: {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in st.items()} for k, st in e.state.items()} for e in exs]
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))
    R, heads = 12, 4                                                                   # table row width, rows read per token
    ple = dict(hc=n, eps=1e-6, ngram_size=3, heads_per_ngram=2, eos_token_id=0, conv_k=4, key=torch.randn(n * D, heads * R), value=torch.randn(D, heads * R),
               norm_key=torch.randn(n * D), norm_query=torch.randn(n * D), norm_conv=torch.randn(n * D), conv1d=torch.randn(n * D, 4))
    pos = {0: 5, 1: 6, 2: 7}
    for sids in ([2, 0, 1], [1, 2], [0]):
        B = 4
        slots = torch.tensor([ar.slot[s] for s in sids] + [ar.dummy] * (B - len(sids)), dtype=torch.int32)
        x, rows = torch.randn(B, n, D), torch.randn(B * heads, R)
        at = torch.tensor([pos[s] for s in sids] + [0] * (B - len(sids)))
        assert be.qsa_indexer_batch(x[:, 0], at, states=ar.states_for("q", slots), rows=1, **qsa) == [None] * B
        ar.staged["p"] = rows
        got = be.ple_ngram_batch(x, None, states=ar.states_for("p", slots), rows=1, **ple)
        for i, s in enumerate(sids):
            assert be.qsa_indexer(x[i:i + 1, 0], at[i:i + 1], state=own[s]["q"], **qsa) is None
            pos[s] += 1
            for st in (exs[s].state["q"], own[s]["q"]):
                st["n"] = pos[s]
            done, part = pos[s] // r, pos[s] % r                                       # what is ever read: completed blocks, the open block's rows
            for key, read in (("blk_k", done), ("tail_k", part)):
                torch.testing.assert_close(exs[s].state["q"][key][:read], own[s]["q"][key][:read], rtol=1e-4, atol=1e-4)
            own[s]["p"].update(_packed=rows[i * heads:(i + 1) * heads], _packed_ready=1)    # the rows staged for this session's own call
            want = be.ple_ngram(x[i:i + 1], None, state=own[s]["p"], **ple)
            torch.testing.assert_close(got[i:i + 1], want, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(exs[s].state["p"]["conv"], own[s]["p"]["conv"], rtol=1e-4, atol=1e-4)


def test_every_backend_with_the_gdn_arena_hook_answers_its_questions():
    """the arena asks these of the backend before its first step: an attribute one backend does not declare raised there"""
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    p = dict(n_k=16, n_v=32, dk=128, dv=128, conv_k=4, gate_act="sigmoid")
    for be in (CudaBackend, TorchRef, TorchRocmBackend):
        hook = be.gdn_batch
        assert hook.arena and hook.arena_fixed(be) == ("hist", "S") and hook.arena_node(be, p) is None, be.__name__
        assert hook.arena_kernels(be, torch.zeros(0), p) is False, be.__name__                # no delta kernels off the card: refused, not raised


def test_kda_rec_live_refuses_arena_views_of_S():
    """a seated gdn S view is read straight from its arena address with no settle: kda_rec.live() must refuse it, while accepting owned S buffers"""
    from kyojin_core.spec import kda_rec
    own = torch.zeros(8, 64, 64)
    assert kda_rec.live({"S": own, "hist": torch.zeros(3, 64)}) is own
    assert kda_rec.live({"S": own.clone(), "hist": torch.zeros(3, 64)}) is not None
    pool = torch.zeros(3, 8, 64, 64)
    assert kda_rec.live({"S": pool[1], "hist": torch.zeros(3, 64)}) is None
    ar = _arena(_node("g", "gdn", params=dict(n_k=4, n_v=8, dk=64, dv=64, conv_k=4, gate_act="silu")))
    ex = types.SimpleNamespace(state={"g": {"S": own, "hist": torch.zeros(3, 64)}})
    ar.fixed = {"g": ("hist", "S")}
    assert ar.adopt(0, ex)
    assert ex.state["g"]["S"]._base is not None
    assert kda_rec.live(ex.state["g"]) is None
