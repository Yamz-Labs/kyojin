"""Slot arena admission against simulated free memory: the arena + the KV the planned lanes still allocate (+ what a draft head without arena support
takes) must leave the margin. Shapes are meta tensors (no memory); the three geometries take their sizes from served logs."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import arena as A  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402
from kyojin_core.server.app import arena_active  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_vram import DraftRoom  # noqa: E402

GIB = 2 ** 30
CTX, LANES, SLOTS = 32768, 4, 5                                       # a 4-user server: its pool holds one spare session


def _meta(*shape, dtype=torch.uint8):
    return torch.empty(shape, dtype=dtype, device="meta")


def _fixed(total):
    """a recurrent state whose arena tensors take `total` bytes"""
    return {"conv": _meta(1, 16), "rec": _meta(1, total // (SLOTS + 1) - 16)}


def _packed(rows, per_token):
    st = {k: _meta(1, rows, per_token // 4) for k in ("kk", "vv", "sk", "sv")}
    st.update(_kvfmt=(8, 8), _kvx=("sk", "sv"), _kvpage=QC.PAGE, n=rows)
    return st


def _fp16(rows, per_token):
    return {"kk": _meta(1, rows, per_token // 4, dtype=torch.half), "vv": _meta(1, rows, per_token // 4, dtype=torch.half), "n": rows}


GEOMETRY = {                                                          # fixed arena bytes, KV store, KV bytes per token of one session
    "hybrid_packed_tight": (1_168_725_888, _packed, 10752),
    "kv_only_fp16": (0, _fp16, 14336),
    "hybrid_fp16_unified": (170_459_136, _fp16, 7680),
}


def _setup(name, held_rows=(), lanes=LANES):
    fixed, kv, per = GEOMETRY[name]
    nodes = [types.SimpleNamespace(state="kv", block="attn_gqa")] + ([types.SimpleNamespace(state="rec", block="gdn")] if fixed else [])
    ar = A.SlotArena(types.SimpleNamespace(nodes=nodes), SLOTS, CTX, "cpu")

    def ex(rows):
        return types.SimpleNamespace(state={"kv": kv(rows, per), **({"rec": _fixed(fixed)} if fixed else {})})
    exs = [ex(r) for r in held_rows] or [ex(QC.PAGE)]
    ar.lanes, ar.peers = lanes, lambda: exs
    return ar, exs


def _free(ar, gib):
    ar._free = lambda default: gib * GIB


def _verdict(name, free_gib, head=0.0, held_rows=()):
    ar, exs = _setup(name, held_rows)
    ar.head_owes = lambda _: head * GIB
    _free(ar, free_gib)
    return ar._fits(exs[0])


def test_the_lanes_kv_is_counted_once():
    ar, exs = _setup("hybrid_packed_tight", held_rows=(4096,))
    per = GEOMETRY["hybrid_packed_tight"][2]
    assert ar._kv_owed(exs[0]) == per * (LANES * CTX - 4096)
    ar, exs = _setup("hybrid_packed_tight", held_rows=(CTX,) * LANES)
    assert ar._kv_owed(exs[0]) == 0                                    # everything resident: nothing owed
    ar, exs = _setup("hybrid_packed_tight", held_rows=(CTX,) * LANES + (CTX,))
    assert ar._kv_owed(exs[0]) == 0                                    # the spare session discounts nothing below zero
    ar, exs = _setup("hybrid_packed_tight", held_rows=(2 * CTX,))
    assert ar._kv_owed(exs[0]) == per * (LANES - 1) * CTX              # one long store covers its own lane only


def test_resident_kv_is_not_charged_twice():
    ar, exs = _setup("hybrid_packed_tight")
    need = ar._need_all(exs[0]) + ar._kv_owed(exs[0]) + ar._margin()
    grown = (CTX - QC.PAGE) * GEOMETRY["hybrid_packed_tight"][2]       # a session grew: the device's free memory fell by the same bytes
    ar, exs = _setup("hybrid_packed_tight", held_rows=(CTX,))
    _free(ar, (need - grown) / GIB)
    assert ar._fits(exs[0]) == (True, None)


def test_barely_enough_then_one_byte_short():
    ar, exs = _setup("hybrid_packed_tight")
    need = ar._need_all(exs[0]) + ar._kv_owed(exs[0]) + ar._margin()
    _free(ar, need / GIB)
    assert ar._fits(exs[0]) == (True, None)
    _free(ar, (need - 1) / GIB)
    ok, why = ar._fits(exs[0])
    assert not ok and "the lanes still allocate" in why


def test_tight_card_with_packed_kv_and_a_non_arena_head_is_refused():
    """3.05 GiB free: the arena alone would fit (1.09 + margin 1.5), what the lanes and their head graphs allocate next to it does not"""
    ar, exs = _setup("hybrid_packed_tight", held_rows=(4160,))
    assert ar._need_all(exs[0]) + ar._margin() < 3.05 * GIB
    ok, why = _verdict("hybrid_packed_tight", 3.05, head=LANES * DraftRoom.CAPTURE_PRIOR / GIB, held_rows=(4160,))
    assert not ok and "arena needs" in why
    assert not _verdict("hybrid_packed_tight", 3.05, held_rows=(4160,))[0]       # the KV alone already refuses


@pytest.mark.parametrize("name, free_gib", [("kv_only_fp16", 6.0), ("kv_only_fp16", 0.1), ("hybrid_fp16_unified", 55.0)])
def test_ample_and_unified_memory_decide_as_before(name, free_gib):
    """before = the arena's own bytes against free - margin (none at all for a KV-only arena)"""
    ar, exs = _setup(name)
    need = ar._need_all(exs[0])
    before = need <= ar._margin() / 64 or free_gib * GIB - need >= ar._margin()
    assert before and _verdict(name, free_gib, head=LANES * DraftRoom.CAPTURE_PRIOR / GIB)[0]


@pytest.mark.parametrize("free_gib, on", [(3.05, False), (16.0, True)])
def test_the_pool_wires_lanes_peers_and_health(monkeypatch, free_gib, on):
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    monkeypatch.setattr(A.SlotArena, "why_not", lambda self, be, ex: setattr(self, "fixed", {"rec": ("conv", "rec")}))
    monkeypatch.setattr(A.SlotArena, "_free", lambda self, default: free_gib * GIB)
    ar, exs = _setup("hybrid_packed_tight")
    pool = SessionPool.__new__(SessionPool)
    pool.g, pool.be, pool.dev = types.SimpleNamespace(nodes=ar.nodes), None, "cpu"
    pool.max_sessions, pool.max_ctx, pool.spec_head, pool.arena_rows = SLOTS, CTX, None, None
    pool.planned_lanes, pool.head_owes = LANES, lambda arena: 0.0
    pool.sess = {1: {"ex": exs[0]}}
    assert (pool.arena_get([1]) is not None) is on
    held = pool._arena
    assert held.lanes == LANES and list(held.peers()) == exs
    status = {"on": held.off_why is None, "bytes": {"gdn": 1}}
    assert arena_active(status) is on


class _Head:
    slot_head, depth = True, 1

    def __init__(self, slots, rows=0):
        self.m = types.SimpleNamespace(_slot=slots, kind="head", kv_packed=lambda dev: False)
        self.rows = rows

    def kv_bytes_per_token(self):
        return 1000

    def kv_rows(self):
        return self.rows


def _engine(drafters, captured=0, capture=None):
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.nslots = LANES
    eng.pool = types.SimpleNamespace(dev="cpu", sess={
        i: {"dr": d, "gspec": types.SimpleNamespace(_vg={1: 1} if i < captured else {})} for i, d in enumerate(drafters)})
    if capture is not None:
        eng._draft_room = DraftRoom()
        eng._draft_room.capture = capture
    return eng


def test_the_head_kv_of_every_lane_is_charged_and_the_captured_graphs_only_without_the_arena():
    ar, _ = _setup("hybrid_packed_tight")
    ar.fixed = {"rec": ("conv", "rec")}
    kv = 1000 * LANES * CTX
    assert _engine([_Head({"kv": "kv"})])._head_owes(ar) == kv          # an arena head: its stores grow per session, no graph of its own
    assert _engine([])._head_owes(ar) == 0
    two = {"kv": "kv", "idx": "qsa"}
    assert _engine([_Head(two)])._head_owes(ar) == kv + LANES * DraftRoom.CAPTURE_PRIOR
    # held head rows and captured graphs are not charged again; a measured capture replaces the prior
    assert _engine([_Head(two, rows=100)], captured=1, capture=5000)._head_owes(ar) == kv - 1000 * 100 + 5000 * (LANES - 1)
    deep = _Head({"kv": "kv"})
    deep.depth = A.VERIFY_ROWS                                        # more verify rows than the arena records
    assert _engine([deep])._head_owes(ar) == kv + LANES * DraftRoom.CAPTURE_PRIOR
