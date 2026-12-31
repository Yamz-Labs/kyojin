"""Draft heads past the planning context: HeadArena reaches each session's own store through an address row (nothing reserved), and every store a
long conversation keeps grows in small steps."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.engine.ctx_plan import PLAN_CTX  # noqa: E402
from kyojin_core.engine.graph_decode_inputs import DecodeInputs, latent_bound  # noqa: E402
from kyojin_core.graph import arena as A  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.kv import live  # noqa: E402
from kyojin_core.server import batch_engine as BE  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft, HeadArena, PackMTPDrafter  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402
from tests.spec.test_mtp_gqa_drafter import CFG, HD, NKV, hid, weights  # noqa: E402

NH = CFG["num_attention_heads"]


def _head(rows: int | None = None, seed: int = 0):
    """what HeadArena reads of a head: its kv state"""
    kv = {}
    if rows:
        g = torch.Generator().manual_seed(seed)
        kv = {k: (torch.randn(NKV, rows, HD, generator=g) * 0.3).half() for k in ("kk", "vv")} | {"n": 0}
    return types.SimpleNamespace(state={"kv": kv})


def _bytes(ha) -> int:
    return sum(t.numel() * t.element_size() for t in ha.t.values())


def _row(ha, m) -> list:
    return A.kv_row(m.state["kv"]["kk"], m.state["kv"]["vv"], ha.t["pad"])


def test_nothing_is_reserved_and_a_grown_store_rewrites_its_row_alone(monkeypatch):
    ha = HeadArena(8, NKV, HD, "cpu", margin_gib=0.0)
    assert _bytes(ha) == 2 * NKV * 16 * HD + 9 * 4 * 8 and ha.stores == {}              # the padding store, address table, and mrope deltas, at any context
    heads = [_head(2048, i) for i in range(3)]
    for slot, m in enumerate(heads):
        kk = m.state["kv"]["kk"]
        assert ha.adopt(slot, m) and m.state["kv"]["kk"] is kk                          # the head's own store, not a copy
    before = ha.t["tab"].clone()
    assert [ha.t["tab"][s].tolist() for s in range(3)] == [_row(ha, m) for m in heads] and ha.t["tab"][8].tolist() == [0, 0, 16]

    writes, write = [], mtp_gqa.write_rows
    monkeypatch.setattr(mtp_gqa, "write_rows", lambda tab, at, rows: (writes.append(list(at)), write(tab, at, rows)))
    ha.sync([0, 1, 2], heads)
    assert writes == []                                                                 # nothing moved
    live.ensure_rows(heads[1].state["kv"], ("kk", "vv"), 70_000, 2048)
    ha.sync([0, 1, 2], heads)
    assert writes == [[1]] and ha.t["tab"][1].tolist() == _row(ha, heads[1]) and ha.t["tab"][1, 2] >= 70_000
    assert all(torch.equal(ha.t["tab"][s], before[s]) for s in (0, 2, 3, 8))


def test_the_eager_loop_over_the_stores_equals_one_tensor_of_all_slots():
    """the reference: every slot's rows in one [slots, n_kv, ctx_b, hd] tensor, gathered and attended in one masked pass"""
    S, R, ctx_b = 3, 3, 1024
    ha = HeadArena(S, NKV, HD, "cpu", margin_gib=0.0)
    rows = (2048, 4096, 1280)                                                           # stores of different lengths
    heads = [_head(n, 10 + i) for i, n in enumerate(rows)]
    ref = [torch.zeros(S + 1, NKV, ctx_b, HD, dtype=torch.float16) for _ in "kv"]
    for slot, m in enumerate(heads):
        assert ha.adopt(slot, m)
        for r, key in zip(ref, ("kk", "vv")):
            r[slot] = m.state["kv"][key][:, :ctx_b]
    order, B = [2, 0, 3], 3                                                             # a subset, not in slot order, one row on the dummy slot
    ha.B, ha.slots, ha.ctx_b = B, torch.tensor(order), ctx_b
    g = torch.Generator().manual_seed(1)
    q = torch.randn(B * R, NH * HD, generator=g)
    k, v = (torch.randn(B * R, NKV * HD, generator=g) for _ in "kv")
    pos = torch.tensor([900, 901, 902, 17, 18, 19, 0, 0, 0])
    y = ha.attn_gqa_batch(q, k, v, pos, n_head=NH, n_kv=NKV, head_dim=HD)

    o, sl, p = mtp_gqa._o(), ha.slots, pos.reshape(B, R)
    ref[0][sl[:, None], :, p] = k.reshape(B, R, NKV, HD).half()
    ref[1][sl[:, None], :, p] = v.reshape(B, R, NKV, HD).half()
    mask = (torch.arange(ctx_b)[None, None, :] <= p[:, :, None])[:, None]
    want = o.slot_attend(q.reshape(B, R, NH, HD), ref[0][sl], ref[1][sl], mask).transpose(1, 2).reshape(B * R, NH * HD).float()
    real = slice(0, 2 * R)                                                              # the dummy rows are thrown away
    assert torch.equal(y[real], want[real])
    for slot, m in ((2, heads[2]), (0, heads[0])):                                      # and the rows landed in each session's own store
        assert torch.equal(m.state["kv"]["kk"][:, :ctx_b], ref[0][slot])


def test_a_grow_keeps_the_rows_a_captured_round_committed(monkeypatch):
    """the host "n" is not kept by captured and arena rounds: a grow copies what the store holds"""
    W = weights(0)
    m = PackMTPHead(TorchRef(), W, CFG)
    monkeypatch.setattr(caps, "on_accel", lambda dev: True)
    m.be.static_kv_ok = lambda *a: True
    m.ensure(100, "cpu")
    kv = m.state["kv"]
    kv["kk"][:, :1500], kv["n"] = 1.0, 3                                                # 1500 committed rows, a stale count
    m.ensure(5000, "cpu")
    assert m.state["kv"]["kk"].shape[1] >= 5000 and bool((m.state["kv"]["kk"][:, :1500] == 1).all())


def _grow_to_128k(head, kv_of) -> int:
    """reallocations of a store as a conversation goes 64K -> 128K, 64 positions at a time"""
    n, was = 0, None
    for need in range(PLAN_CTX, 2 * PLAN_CTX + 1, 64):
        head(need)
        if (now := kv_of()) is not was:
            n, was = n + (was is not None), now
            assert now.shape[-2] <= max(need, PLAN_CTX) * 1.2
    return n


def test_a_widened_head_grows_its_store_in_lane_cap_steps(monkeypatch):
    m = PackMTPHead(TorchRef(), weights(0), CFG)
    m.max_ctx = PLAN_CTX                                                                # as bind_spec_head makes it
    monkeypatch.setattr(caps, "on_accel", lambda dev: True)
    m.be.static_kv_ok = lambda *a: True
    pool = SessionPool.__new__(SessionPool)
    pool.max_ctx = PLAN_CTX
    pool.raise_ctx(524288)
    pool.sess = {1: {"ex": types.SimpleNamespace(state={}), "gspec": types.SimpleNamespace(dr=types.SimpleNamespace(m=m))}}
    m.ctx = PLAN_CTX
    pool.widen(1, PLAN_CTX + 1)
    assert m.max_ctx == 524288 and m.ctx == PLAN_CTX                                    # the format is still the planned context's
    assert _grow_to_128k(lambda need: m.ensure(need, "cpu"), lambda: m.state["kv"]["kk"]) <= 10
    pool.widen(1, 1000)
    assert m.max_ctx == PLAN_CTX


def test_a_latent_store_past_the_planning_context_grows_in_lane_cap_steps():
    st = {"k": torch.zeros(PLAN_CTX + 16, 4), "n": PLAN_CTX, "max_ctx": 524288}
    DecodeInputs.grow_state(st, PLAN_CTX, PLAN_CTX + 17)
    assert st["k"].shape[0] == live.lane_cap(PLAN_CTX + 17, 0, 524288) < 1.15 * PLAN_CTX      # doubling gave 131_104
    assert _grow_to_128k(lambda need: DecodeInputs.grow_state(st, st["n"], need), lambda: st["k"]) <= 10
    # below the planning context nothing changed: doubling, bounded by it
    assert latent_bound(3000, PLAN_CTX, 16) == latent_bound(3000, 524288, 16) == PLAN_CTX + 16
    assert latent_bound(3000, 8192, 1) == 8193 and latent_bound(3000, None, 16) is None


# ---- the engine's arena round: one session past 65536 next to three short ones ---------------------------------------------------------------------
LONG, SHORT, DEPTH = 70_000, (40, 90, 200), 3


def _round(monkeypatch, at):
    """4 sessions with a KV in the slot arena and a real MTP head each, its committed rows placed by hand (reading 70K tokens takes too long on a CPU)"""
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    monkeypatch.setenv("KYOJIN_ARENA_MARGIN_GIB", "0.0")
    node = types.SimpleNamespace(state="kv", block=A.KV, params={}, weights={}, ins=(), outs=())
    ar = A.SlotArena(types.SimpleNamespace(nodes=[node]), 4, PLAN_CTX, "cpu")
    W = weights(0)
    pool = SessionPool.__new__(SessionPool)
    pool.max_ctx = PLAN_CTX
    pool.raise_ctx(524288)
    pool.__dict__.update(max_sessions=4, dev="cpu", arena_rows=DEPTH + 1, _arena=ar, _ag={}, spec_head=None, g=None, sess={})
    drs, dec = [], []
    for sid, p0 in enumerate(at, 1):
        dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=DEPTH, graph=False)
        dr.m.state["kv"].update(_head(live.lane_cap(p0 + 8, 0, 524288), sid).state["kv"])
        rows = live.lane_cap(p0 + 16, 0, 524288)
        ex = types.SimpleNamespace(rope_delta=0, state={"kv": {"kk": torch.zeros(2, rows, 8, dtype=torch.float16),
                                                               "vv": torch.zeros(2, rows, 8, dtype=torch.float16), "n": p0}})
        pool.sess[sid] = {"ex": ex, "pos": p0, "dr": dr}
        drs.append(dr)
        dec.append(types.SimpleNamespace(sid=sid, dr=dr, pick=None))
    eng = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    eng.pool, eng.stats, eng._bs, eng.nslots = pool, {}, None, 4
    eng._slot_target = lambda sl: None
    eng._clear_batch_graphs = lambda: None
    monkeypatch.setattr("kyojin_core.spec.batch_spec.spec_fits_delta", lambda *a, **k: True)
    ar.plan(pool.sess[1]["ex"], DEPTH + 1)
    pend = [([3 + i, 4], torch.cat([hid(j, p0 + j) for j in range(2)]), p0) for i, p0 in enumerate(at)]
    return eng, pool, ar, drs, dec, pend


def test_one_long_and_three_short_all_stay_in_the_arena_and_draft(monkeypatch):
    eng, pool, ar, drs, dec, pend = _round(monkeypatch, (LONG, *SHORT))
    bs = eng._arena_bs(dec, [1, 2, 3, 4], DEPTH + 1, DEPTH)
    assert bs is not None and bs["arena"] and eng.__dict__.get("_abad") is None and not ar.off_why
    assert sorted(ar.slot) == [1, 2, 3, 4] and bs["drs"] == drs and not pool.arena_outside([1, 2, 3, 4])
    together = bs["bd"].run(pend, [0, 1, 2, 3]).tolist()
    assert len(together) == 4 and all(len(d) == DEPTH for d in together)
    for i, (dr, p) in enumerate(zip(drs, pend)):                                        # each drafts what it drafts alone, the long one included
        alone = BatchMTPDraft([dr], warmups=1, arena=eng._ha, bucket=1).run([p], [dr], [ar.slot[i + 1]])
        assert alone.tolist() == [together[i]]


def test_the_long_session_drafts_from_its_rows_past_65536(monkeypatch):
    """the same round with the long head's rows past 65536 changed: its drafts read them, the short sessions' do not"""
    eng, pool, ar, drs, dec, pend = _round(monkeypatch, (LONG, *SHORT))
    bs = eng._arena_bs(dec, [1, 2, 3, 4], DEPTH + 1, DEPTH)
    bs["bd"].run(pend, [0, 1, 2, 3])
    y = _logits(bs, eng._ha, ar, drs, pend)
    drs[0].m.state["kv"]["vv"][:, PLAN_CTX:LONG] *= -8.0
    z = _logits(bs, eng._ha, ar, drs, pend)
    assert not torch.equal(y[0], z[0]) and torch.equal(y[1:], z[1:])
    # its stores grow mid-conversation: its rows move, the others' stay, and it keeps its seat
    tab, views = eng._ha.t["tab"].clone(), pool.sess[1]["ex"].state["kv"]
    pool.widen(1, 100_000)
    live.ensure_rows(views, ("kk", "vv"), 100_000, LONG)
    live.ensure_rows(drs[0].m.state["kv"], ("kk", "vv"), 100_000, LONG + 8)
    ar.sync([pool.sess[s]["ex"] for s in (1, 2, 3, 4)], [ar.slot[s] for s in (1, 2, 3, 4)])
    assert torch.equal(_logits(bs, eng._ha, ar, drs, pend), z) and all(ar.ready(s, pool.sess[s]["ex"]) for s in (1, 2, 3, 4))
    changed = [s for s in range(5) if not torch.equal(eng._ha.t["tab"][s], tab[s])]
    assert changed == [ar.slot[1]]
    ar.release(1)
    assert ar.slot.get(1) is None and len(eng._ha.stores) == 3                          # a slot given back holds no head store


def _logits(bs, ha, ar, drs, pend):
    """the first drafting row of every session over the arena, as logits"""
    ha.sync([ar.slot[s] for s in bs["sids"]], [d.m for d in drs])
    ha.B, ha.slots, ha.ctx_b = 4, torch.tensor([ar.slot[s] for s in bs["sids"]]), 131072
    toks = torch.tensor([t for tk, _, _ in pend for t in tk])
    pos = torch.tensor([p + j for _, _, p in pend for j in range(2)])
    lg, _ = drs[0].m.lanes(ha, toks, torch.cat([h for _, h, _ in pend]), pos, None)
    return lg.clone()
