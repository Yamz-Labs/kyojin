"""a verify over the slot arena: the pass of M rows a session, then a rewind to the kept rows, leaves each session's state as its own row-by-row calls."""
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.arena import SlotArena  # noqa: E402
from kyojin_core.spec.state_iface import arm_states, rewind_states, snapshot_states, verify_pass  # noqa: E402

N_HC, D, M, HD, R = 2, 8, 4, 8, 4
ST, KEEP = 9, 9                                  # (conv_k - 1) * ngram_size
ROW, HEADS = 12, 4                               # table row width, rows read per token


def _weights():
    torch.manual_seed(0)
    ple = dict(hc=N_HC, eps=1e-6, ngram_size=3, heads_per_ngram=2, eos_token_id=0, conv_k=4, key=torch.randn(N_HC * D, HEADS * ROW), value=torch.randn(D, HEADS * ROW),
               norm_key=torch.randn(N_HC * D), norm_query=torch.randn(N_HC * D), norm_conv=torch.randn(N_HC * D), conv1d=torch.randn(N_HC * D, 4))
    qsa = dict(n_head=2, head_dim=HD, budget=64, compress_ratio=R, rope_dim=4, rope_base=1e4, eps=1e-6,
               qk=torch.randn(3 * HD, D), q_norm=torch.randn(HD), k_norm=torch.randn(HD))
    return ple, qsa


def _state(i):
    return {"q": {"tail_k": torch.randn(R, HD), "blk_k": torch.randn(32, HD), "n": 5 + i, "_blk_ids": torch.arange(32)},
            "p": {"conv": torch.randn(KEEP, N_HC * D), "toks": np.array([1, 2], dtype=np.int64), "ntok": 5 + i}}


def _copy(state):
    return {n: {k: (v.clone() if torch.is_tensor(v) else v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()} for n, st in state.items()}


def _step(be, state, x, rows, pos, ple, qsa):
    """one session's own call over len(pos) rows"""
    state["p"].update(_packed=rows, _packed_ready=1)
    assert be.qsa_indexer(x[:, 0], pos, state=state["q"], **qsa) is None
    out = be.ple_ngram(x, None, state=state["p"], **ple)
    state["q"]["n"] = int(pos[-1]) + 1
    return out


def _arena(be):
    node = lambda s, b, params: types.SimpleNamespace(state=s, block=b, params=params, weights={}, ins=(), outs=())
    g = types.SimpleNamespace(nodes=[node("q", "qsa_indexer", {"budget": 64}), node("p", "ple_ngram", {})])
    ar = SlotArena(g, 4, 256, "cpu")
    hooks = types.SimpleNamespace(qsa_indexer_batch=be.qsa_indexer_batch, ple_ngram_batch=be.ple_ngram_batch)
    assert ar.why_not(hooks, types.SimpleNamespace(g=g)) is None
    return ar


@pytest.mark.parametrize("keeps", [(4, 4, 4), (1, 3, 2), (2, 1, 4)])
def test_a_rewound_arena_verify_is_the_sessions_own_rows(keeps):
    be = TorchRef()
    ple, qsa = _weights()
    exs = [types.SimpleNamespace(state=_state(i)) for i in range(3)]
    own = [_copy(e.state) for e in exs]
    ar = _arena(be)
    for e in exs:
        arm_states(e.state, M)
    assert ar.plan(exs[0], M), ar.off_why
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))

    pos = [5, 6, 7]
    x, rows = torch.randn(4, M, N_HC, D), torch.randn(4, M * HEADS, ROW)        # bucket of 4: the last session's rows are padding
    at = torch.tensor([[p + j for j in range(M)] for p in pos] + [list(range(M))])
    slots = torch.tensor([ar.slot[i] for i in range(3)] + [ar.dummy], dtype=torch.int32)
    snaps = [snapshot_states(e.state, light=True) for e in exs]
    with verify_pass():
        assert be.qsa_indexer_batch(x[:, :, 0].reshape(4 * M, D), at.reshape(-1), states=ar.states_for("q", slots), rows=M, **qsa) == [None] * 4
        ar.staged["p"] = rows.reshape(4 * M * HEADS, ROW)
        got = be.ple_ngram_batch(x.reshape(4 * M, N_HC, D), None, states=ar.states_for("p", slots), rows=M, **ple)
    for i, (e, keep) in enumerate(zip(exs, keeps)):
        e.state["q"]["n"] = pos[i] + M
        e.state["p"]["toks"] = np.arange(1, 3 + M, dtype=np.int64)                # the host history after all M rows (ple_advance)
        e.state["p"]["ntok"] = pos[i] + M
        assert rewind_states(e.state, snaps[i], keep, rows=M)
        for j in range(keep):                                                     # the reference: the kept rows, one call each
            out = _step(be, own[i], x[i, j:j + 1], rows[i, j * HEADS:(j + 1) * HEADS], at[i, j:j + 1], ple, qsa)
            torch.testing.assert_close(got[i * M + j:i * M + j + 1], out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(e.state["p"]["conv"], own[i]["p"]["conv"], rtol=1e-4, atol=1e-4)
        n = pos[i] + keep
        assert e.state["q"]["n"] == n
        torch.testing.assert_close(e.state["q"]["blk_k"][:n // R], own[i]["q"]["blk_k"][:n // R], rtol=1e-4, atol=1e-4)
        live = [p % R for p in range(n - n % R, n)]                               # the open block's rows: all that is ever read of the ring
        torch.testing.assert_close(e.state["q"]["tail_k"][live], own[i]["q"]["tail_k"][live], rtol=1e-4, atol=1e-4)


def test_the_ngram_history_of_a_flat_verify_reads_the_grid(monkeypatch):
    """another number of drafts per session: the blocks see M rows a session, the last draft repeated (graph/flat_rows), and the host history hashes those"""
    from kyojin_core.engine import graph_decode_ops as G
    from kyojin_core.graph import ple_block

    seen = []
    monkeypatch.setattr(G, "host_rows", lambda ex: types.SimpleNamespace(nodes={"ple_ngram": [types.SimpleNamespace(state="p")]}))
    monkeypatch.setattr(G, "hash_ple_round", lambda execs, parts: seen.extend(list(map(int, p)) for p in parts) or
                        [[(None, None, np.zeros((M, HEADS), dtype=np.int64))] for _ in parts])
    monkeypatch.setattr(ple_block, "read_rows", lambda ops, table, ids: ids)
    ops = types.SimpleNamespace(stage_prefix=lambda cache, name, rows, total: rows)
    r = types.SimpleNamespace(rows=M, N=2, tok=torch.zeros(1), _ple_bufs={}, arena=types.SimpleNamespace(staged={}),
                              o=types.SimpleNamespace(ple_ops=lambda dev: ops))
    G.Round._stage_arena(r, [None, None], list(range(10, 18)), ks=[1, 3])
    assert seen == [[10, 11, 11, 11], [14, 15, 16, 17]]


@pytest.mark.parametrize("keeps", [(4, 4), (1, 3), (2, 1)])
def test_a_rewound_arena_verify_of_functional_gdn_states_is_the_sessions_own_rows(keeps):
    """states as (hist, S) with replay records: the slots gathered, run as each session's own call, written back; the rewind replays inside the slot"""
    from kyojin_core.graph import rec_rows

    torch.manual_seed(1)
    be, H, NV, DK = TorchRef(), 2, 4, 8
    C, nk = 2 * H * DK + NV * DK, H
    kw = dict(n_k=nk, n_v=NV, dk=DK, dv=DK, conv_k=4, eps=1e-6, conv=torch.randn(C, 4) * 0.2, norm=torch.randn(DK), gate_act="silu", dtype=torch.float32)
    state = lambda: {"g": {"hist": torch.randn(3, C), "S": torch.randn(NV, DK, DK) * 0.1}}
    exs = [types.SimpleNamespace(state=state()) for _ in range(2)]
    own = [_copy(e.state)["g"] for e in exs]
    node = types.SimpleNamespace(state="g", block="gdn", params={}, weights={}, ins=(), outs=())
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 3, 256, "cpu")
    ar.fixed["g"] = ("hist", "S")
    for e in exs:
        arm_states(e.state, M)
    assert ar.plan(exs[0], M), ar.off_why
    assert all(ar.adopt(i, e) for i, e in enumerate(exs))

    p = (torch.randn(2 * M, C), torch.randn(2 * M, NV, DK), torch.rand(2 * M, NV), torch.rand(2 * M, NV))     # mixed, z, g, beta
    slots = torch.tensor([ar.slot[i] for i in range(2)], dtype=torch.int32)
    snaps = [snapshot_states(e.state, light=True) for e in exs]
    with verify_pass():
        got = rec_rows.arena_delta_rows(be, p, ar.states_for("g", slots), M, **kw)
    ar.mark(exs)
    for i, (e, keep) in enumerate(zip(exs, keeps)):
        assert rewind_states(e.state, snaps[i], keep, rows=M)
        want = rec_rows.delta_rows(be, tuple(t[i * M:i * M + keep] for t in p), own[i], **kw)
        torch.testing.assert_close(got[i * M:i * M + keep], want, rtol=1e-4, atol=1e-4)
        for k in ("hist", "S"):
            torch.testing.assert_close(e.state["g"][k], own[i][k], rtol=1e-4, atol=1e-4)


def test_a_session_whose_block_pool_is_still_small_joins_the_arena():
    """a state restored by a prefix mark holds a pool far under the served context (state_iface.prefix_restore): the slot takes its rows and keeps the arena's size"""
    be = TorchRef()
    exs = [types.SimpleNamespace(state=_state(i)) for i in range(2)]
    exs[1].state["q"].update(blk_k=exs[1].state["q"]["blk_k"][:8].clone(), _blk_ids=torch.arange(8))
    want = exs[1].state["q"]["blk_k"].clone()
    ar = _arena(be)
    for e in exs:
        arm_states(e.state, M)
    assert ar.plan(exs[0], M), ar.off_why
    assert all(ar.adopt(i, e) for i, e in enumerate(exs)), ar.off_why
    st = exs[1].state["q"]
    assert st["blk_k"].shape[0] == st["_blk_ids"].shape[0] == 256 // R + 8
    torch.testing.assert_close(st["blk_k"][:8], want)


@pytest.mark.parametrize("depth, fixed, env, rows", [(3, {}, None, 4), (7, {}, None, 8), (8, {}, None, 9), (15, {}, None, 16),
                                                     (15, {}, "1", 16), (7, {"q": ("tail_k",)}, None, 8),
                                                     (15, {"q": ("tail_k",)}, None, 1), (15, {"q": ("tail_k",)}, "1", 1)])
def test_a_drafter_too_deep_to_verify_in_the_arena_leaves_it_on_for_plain_steps(monkeypatch, depth, fixed, env, rows):
    """verify rows the arena refuses (SlotArena.rows_refusal: more than the rewind records of its fixed buffers hold): the arena is planned with
    one-row slots, not refused; KV stores alone have no records and pool any depth"""
    from kyojin_core.graph import arena
    from kyojin_core.graph.sessions import SessionPool

    class Ar:
        max_pos = off_why = None
        S, most_rows = 3, 16
        rows_refusal = arena.SlotArena.rows_refusal

        def __init__(self, *a):
            self.fixed = fixed

        def why_not(self, be, ex):
            return None

        def plan(self, ex, n):
            self.rows = n
            return self.rows_refusal(n) is None

    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    if env:
        monkeypatch.setenv("KYOJIN_SLOT_ARENA", env)
    monkeypatch.setattr(arena, "enabled", lambda: True)
    monkeypatch.setattr(arena, "spec_enabled", lambda: True)
    monkeypatch.setattr(arena, "SlotArena", Ar)
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(g=None, be=None, dev="cpu", max_sessions=3, max_ctx=64, sess={1: {"ex": object()}},
                         arena_rows=None, spec_head=(lambda: types.SimpleNamespace(depth=depth), []))
    ar = pool.arena_get([1])
    assert ar is not None and ar.rows == rows


@pytest.mark.parametrize("fixed,env,taken", [({}, None, True), ({}, "1", True), ({"q": ("tail_k",)}, None, False), ({"q": ("tail_k",)}, "1", False)])
def test_more_than_8_verify_rows_pool_kv_stores_only(monkeypatch, fixed, env, taken):
    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    if env:
        monkeypatch.setenv("KYOJIN_SLOT_ARENA", env)
    ar = SlotArena.__new__(SlotArena)                                  # a block drafter's 16 verify rows
    ar.fixed, ar.no_verify, ar.most_rows, ar.off_why, ar._fits = fixed, [], 16, None, lambda ex, rows: (True, None)
    assert ar.plan(None, 16) is taken
    assert taken or "16 verify rows" in ar.off_why


@pytest.mark.parametrize("blocks,most", [(("attn_gqa",), 16), (("attn_gqa", "attn_gqa_bias_sink"), 8), (("attn_gqa", "token_indexer"), 8)])
def test_the_hook_that_takes_the_fewest_rows_bounds_a_pool_of_kv_stores(blocks, most):
    """a hook refusing the rows inside an arena pass ends the round (no per-session loop there): the pool is asked first"""
    hook = lambda b: types.SimpleNamespace(arena=True, arena_store=("a", "b") if b == "token_indexer" else None,
                                           **({"arena_rows": 16} if b == "attn_gqa" else {}))
    be = types.SimpleNamespace(**{b + "_batch": hook(b) for b in blocks})
    g = types.SimpleNamespace(nodes=[types.SimpleNamespace(state=b, block=b, params={}, weights={}, ins=(), outs=()) for b in blocks])
    ar = SlotArena(g, 2, 64, "cpu")
    assert ar.why_not(be, types.SimpleNamespace(g=g)) is None and not ar.fixed
    assert ar.rows_refusal(most) is None and "launches take" in (ar.rows_refusal(17) or "") and (ar.rows_refusal(16) is None) is (most == 16)


def test_the_plain_attention_hooks_say_16_rows():
    from kyojin_core.graph.gqa_block import attn_gqa_batch
    from kyojin_core.kv.qc_static import QcAttnMixin
    assert attn_gqa_batch.arena_rows == QcAttnMixin.attn_gqa_batch.arena_rows == 16
