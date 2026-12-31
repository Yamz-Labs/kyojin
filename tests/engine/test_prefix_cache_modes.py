# SPDX-License-Identifier: MIT
"""engine.PrefixCache modes the MLX engine runs on: no grid (block 0), prefill namespaces, an entry-count cap, clock eviction, `above`, the lone-entry slack;
and MlxEngine's snapshot calls going through it (no mlx needed: fake snapshots weigh 0 bytes unless _snap_parts is patched)."""
import math

import pytest

from kyojin_core.engine.prefix_cache import PrefixCache, prefix_digests


class OneByte:
    """backend: an entry is its own snapshot and weighs 1 byte"""
    snapshot = restore = staticmethod(lambda e: e)
    nbytes = staticmethod(lambda e: 1)
    shared_parts = staticmethod(lambda e: {})


def key(ids):
    return prefix_digests(ids, [len(ids)])[0]


def vals(pc):
    return [v[0] for v in pc.entries.values()]


def mk(**kw):
    kw.setdefault("evict_env", ("KYOJIN_TEST_PC_EVICT", "clock"))
    return PrefixCache(OneByte(), 0, kw.pop("budget", math.inf), **kw)


def put(pc, ids, ns="exact"):
    pc.store(key(ids), tuple(ids), ns=ns, replace=True)


def test_block0_any_length_longest_proper_prefix_and_above():
    pc = mk()
    a, b = list(range(7)), list(range(13))
    put(pc, a)
    put(pc, b)
    assert pc.lookup(b + [99], ns="exact") == (13, tuple(b))
    assert pc.lookup(b, ns="exact") == (7, tuple(a))                  # proper prefix only: one token is left to read
    assert pc.lookup(b + [99], above=13, ns="exact") == (0, None)
    assert pc.lookup(b + [99], above=6, ns="exact")[0] == 13
    assert pc.lookup([5] + b, ns="exact") == (0, None)
    assert sorted(pc.off) == [7, 13]


def test_a_prefix_a_waiting_request_restores_is_evicted_last():
    """wanted(key) (the batch wave: a prefilling lane or queued request still restores that prefix): the victim order skips it while another
    entry can go; when only kept entries are left the cap still holds"""
    pc = mk(max_entries=2)
    s = list(range(10))
    put(pc, s)
    put(pc, s + [1, 2])
    wanted = {len(s)}
    pc.wanted = lambda key: key[0] in wanted
    put(pc, s + [3, 4])                                               # clock victim would be s (oldest, unmarked): s + [1, 2] goes instead
    assert sorted(len(e) for e in vals(pc)) == [10, 12] and tuple(s) in vals(pc)
    wanted = {10, 12}
    put(pc, s + [5, 6])                                               # all kept: the cap wins, the plain victim goes
    assert len(pc.entries) == 2


def test_namespace_mismatch_misses_and_a_store_under_another_drops_all():
    pc = mk()
    put(pc, list(range(10)))
    assert pc.lookup(list(range(12)), ns="ced:4") == (0, None)
    assert len(pc.entries) == 1
    put(pc, list(range(5)), ns="ced:4")
    assert [len(e) for e in vals(pc)] == [5] and pc.bytes == 1 and not pc.off.get(10)


def test_count_cap_clock_second_chance_and_lru(monkeypatch):
    pc = mk(max_entries=2)
    s = list(range(10))
    put(pc, s)
    assert pc.lookup(s + [1], ns="exact")[0] == 10                     # restored once: marked
    put(pc, s + [1, 2])
    put(pc, s + [3, 4])                                               # victim = the unmarked one, the shared prefix gets its second chance
    assert [len(e) for e in vals(pc)] == [10, 12] and list(vals(pc))[0] == tuple(s)
    put(pc, s + [5, 6])                                               # mark spent: the oldest goes
    assert list(vals(pc))[0] == tuple(s + [3, 4])
    monkeypatch.setenv("KYOJIN_TEST_PC_EVICT", "lru")
    pc.clear()
    put(pc, s)
    pc.lookup(s + [1], ns="exact")
    put(pc, s + [1, 2])
    put(pc, s + [3, 4])
    assert tuple(s) not in vals(pc)


def test_replace_keeps_the_newest_object_and_its_marks():
    pc = mk(max_entries=2)
    s = list(range(4))
    put(pc, s)
    pc.lookup(s + [1], ns="exact")
    new = tuple(s)
    pc.store(key(s), new, ns="exact", replace=True)
    assert vals(pc)[0] is new and pc.marks[key(s)] == 1 and pc.bytes == 1
    pc.store(key(s), tuple(s), ns="exact")                            # no replace: the held one stays
    assert vals(pc)[0] is new


def test_byte_budget_lone_slack():
    class Big(OneByte):
        nbytes = staticmethod(lambda e: len(e))
    pc = PrefixCache(Big(), 0, 10, evict_env=("KYOJIN_TEST_PC_EVICT", "lru"), lone_slack=2.0)
    pc.store(key(list(range(4))), tuple(range(4)), ns="x")
    pc.store(key(list(range(15))), tuple(range(15)), ns="x")          # over the budget: the other goes, the lone one stays (<= 2x)
    assert [len(e) for e in vals(pc)] == [15] and pc.bytes == 15
    pc.store(key(list(range(21))), tuple(range(21)), ns="x")          # alone over 2x: not kept
    assert pc.too_big == 1 and [len(e) for e in vals(pc)] == [15]
    pc.budget = 0
    pc.store(key(list(range(3))), tuple(range(3)), ns="x")
    assert not pc.entries and pc.bytes == 0


def test_mlx_engine_snapshots_live_in_the_prefix_cache(monkeypatch):
    pytest.importorskip("mlx.core")                                   # MlxEngine's ctor builds the MLX device
    from kyojin_core.server import mlx_engine as ME
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
    eng = ME.MlxEngine(lambda: None, ctx=256, log=lambda *a: None, slots=4)
    assert eng.n_snaps == 8 and eng._snap_budget_bytes is None and eng.prefix.max_entries == 8
    eng._snap_budget_bytes, eng.n_snaps = 2, 8
    ns = ME._pc_ns()
    shared = list(range(10))
    eng._save_snap(shared, object(), None, ns)
    hit = eng._find_snap(shared + [1], ns)
    assert hit is not None and hit[0] == shared and hit[3] == ns
    assert eng._find_snap(shared + [1], ns, min_len=10) is None
    eng._save_snap(shared + [1, 2], object(), None, ns)
    eng._save_snap(shared + [3, 4], object(), None, ns)
    assert [len(e[0]) for e in eng.snaps] == [10, 12] and eng.status()["pc_snapshot_bytes"] == 2
    eng._save_snap(shared + [9], object(), None, "mixed")             # a mixed-mode state is never kept
    assert len(eng.snaps) == 2
    eng._clear_snaps()
    assert eng.snaps == [] and eng.prefix.bytes == 0 and eng.status()["pc_snapshots"] == 0


def test_store_spare_keeps_the_entry_the_caller_restored():
    """the budget holds one long prefix (lone_slack): a new entry stored with the restored one as `spare` is the one that goes"""
    class Big(OneByte):
        nbytes = staticmethod(lambda e: len(e))
    pc = PrefixCache(Big(), 0, 10, evict_env=("KYOJIN_TEST_PC_EVICT", "clock"), lone_slack=2.0)
    a, b = list(range(15)), list(range(16))
    pc.store(key(a), tuple(a), ns="x")
    assert pc.lookup(a + [1], ns="x")[0] == 15                       # restored (clock mark set)
    pc.store(key(b), tuple(b), ns="x", spare=(pc.last_key,))
    assert [len(e) for e in vals(pc)] == [15]
    pc.store(key(b), tuple(b), ns="x")                                # no spare: the clock passes the mark once, then the older one goes
    assert [len(e) for e in vals(pc)] == [16]


def test_mlx_identical_long_prompts_keep_hitting_at_a_one_snapshot_budget(monkeypatch):
    """ds41 -c 524288, 1 slot, 3 identical ~496K chats after a cold one: cached 495740 / 0 / 495740. Saving the live state (prompt + reply) before the
    restore evicted the turn-cut snapshot the prompt had just hit (the budget held one 496K snapshot), so every other request re-prefilled 230 s."""
    pytest.importorskip("mlx.core")
    import types
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.engine.lane_ops import reuse_prefix
    from kyojin_core.server.mlx_engine import _Solo
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
    eng = ME.MlxEngine(lambda: None, ctx=256, log=lambda *a: None, slots=1)
    eng._snap_budget_bytes, eng.n_snaps = 1, 8                         # one snapshot fits (lone_slack 2), two do not
    eng.st = types.SimpleNamespace(snapshot=lambda: object(), restore=lambda s: None, asked=0, cut_point=lambda n, snap=None: 0)
    eng.empty, eng.disk = object(), None
    eng._reset()
    ns = ME._pc_ns()
    prompt, cut = list(range(40)), list(range(36))                    # the chat turn cut sits 4 tokens before the prompt end
    assert reuse_prefix(eng, _Solo(eng, None), prompt)[1] == 0             # cold: the prefill keeps the turn-cut snapshot
    eng._save_snap(cut, object(), None, ns)
    eng.fed = prompt + [100]
    got = []
    for r in range(3):
        got.append(reuse_prefix(eng, _Solo(eng, None), prompt)[1])
        eng.fed = prompt + [101 + r, 7]                               # the reply is fed back
    assert got == [36, 36, 36] and [len(e[0]) for e in eng.snaps] == [36]


def test_a_stale_snapshot_serves_who_may_use_it_and_never_replaces_a_whole_one():
    pc, a, b = mk(), list(range(7)), list(range(13))
    put(pc, a)
    pc.store(key(b), "stale b", stale=True, ns="exact", replace=True)
    ids = b + [99]
    assert pc.lookup(ids, ns="exact") == (7, tuple(a)) and pc.lookup(ids, lambda n: False, ns="exact")[0] == 7
    assert pc.lookup(ids, lambda n: True, ns="exact") == (13, "stale b") and pc.peek(ids, ns="exact", ok=lambda n: True) == 13
    pc.store(key(a), "stale a", stale=True, ns="exact", replace=True)
    assert pc.lookup(a + [99], ns="exact") == (7, tuple(a))
    put(pc, b)
    assert pc.lookup(ids, ns="exact") == (13, tuple(b))
