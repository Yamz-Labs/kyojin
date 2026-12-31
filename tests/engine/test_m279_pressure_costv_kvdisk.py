"""CPU-only unit tests for m279 fixes (no GPU / Metal / torch model loading):
1. MLX memory pressure: one-rung ladder step-down & gated empty_cache() (mlx_memory.py)
2. MTP cost_v: 3-rep warmup median, seeded monotone clamp in verify() & _next_rows(), live non-ctl observation updates (warm.py, policy.py, arm.py, lone.py)
3. kv_disk coalescing: block-stride hot turns, queue coalescing, write-on-eviction leaf flush (PrefixCache + BatchSlots), idle & clean-shutdown leaf flush (Engine).
"""
from __future__ import annotations

import collections
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.backends import mlx_memory
from kyojin_core.engine import cache_policy, kv_budget, kv_disk as K, runtime_iface
from kyojin_core.engine.prefix_cache import PrefixCache, prefix_digests
from kyojin_core.engine.scheduler import SnapshotPrefix
from kyojin_core.engine.stepper_prefix import StepperPrefixMixin
from kyojin_core.engine.warm import StepperWarmMixin
from kyojin_core.server import mlx_meta
from kyojin_core.server.batch_slots import BatchSlotsMixin
from kyojin_core.server.engine import Engine
from kyojin_core.spec import arm
from kyojin_core.spec.adapt import PolicyDepth
from kyojin_core.spec.policy import CostModel, DraftPolicy, draft_policy


def _ids(n: int, seed: int = 0) -> list[int]:
    return np.random.default_rng(seed).integers(1, 500, size=n).tolist()


# ------------------------------------------------------------------------------------------------ 1. MLX memory pressure
def test_pressure_steps_one_rung_and_gates_empty_cache(monkeypatch):
    G = 2 ** 30
    need = cache_policy.pressure_threshold_bytes(mlx_meta, 256 * G)
    now = [1000.0]
    free = [need - G]
    cache_held = [1 * G]

    class StubRt:
        lim = 8 * G
        clears = 0

        def set_cache_limit(self, n):
            prev, self.lim = self.lim, int(n)
            return prev

        def empty_cache(self):
            self.clears += 1

        def cache_bytes(self):
            return cache_held[0]

    rt = StubRt()
    monkeypatch.setitem(runtime_iface._REGISTRY, "mlx", rt)
    monkeypatch.setattr(kv_budget, "reclaimable_bytes", lambda: free[0])
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: 256 * G)
    monkeypatch.setattr(mlx_memory, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", 8 * G)
    monkeypatch.setattr(mlx_memory, "CACHE_GOV", {})
    monkeypatch.setattr(mlx_memory, "PRESSURE", {"at": None, "on": False, "floor": 0, "limit": None, "previous": 0})
    monkeypatch.setattr(mlx_meta, "CACHE_INFO", dict(mlx_meta.CACHE_INFO))
    monkeypatch.setattr(mlx_memory, "CACHE_INFO", mlx_meta.CACHE_INFO)

    stats = collections.Counter()
    # Poll 1: steps 8 -> 4 GiB (one rung, never 8 -> 2 cliff), clears once
    mlx_memory.relieve_pressure(stats=stats, log=lambda *a: None)
    assert rt.lim == 4 * G and rt.clears == 1 and stats["mem_pressure_reliefs"] == 1

    # Poll 2: still short -> steps 4 -> 2 GiB, clears once
    now[0] += mlx_meta.PRESSURE_POLL_S
    mlx_memory.relieve_pressure(stats=stats, log=lambda *a: None)
    assert rt.lim == 2 * G and rt.clears == 2 and stats["mem_pressure_reliefs"] == 2

    # Polls 3..7 at floor with cache_bytes <= 2 GiB: zero blind 5s empty_cache() wipes
    for _ in range(5):
        now[0] += mlx_meta.PRESSURE_POLL_S
        mlx_memory.relieve_pressure(stats=stats, log=lambda *a: None)
    assert rt.lim == 2 * G and rt.clears == 2 and stats["mem_pressure_reliefs"] == 2

    # Cache grows over cur_limit: gated empty_cache() triggers
    cache_held[0] = 2 * G + 1
    now[0] += mlx_meta.PRESSURE_POLL_S
    mlx_memory.relieve_pressure(stats=stats, log=lambda *a: None)
    assert rt.clears == 3 and stats["mem_pressure_reliefs"] == 3


# ------------------------------------------------------------------------------------------------ 2. MTP cost_v
def test_warm_rounds_uses_reps_3(monkeypatch):
    import kyojin_core.engine.warm as W

    seen_reps = []

    def fake_time_rounds(verifier, widths, text, sync, clock, *, draft=None, after=None, reps=5, **kw):
        seen_reps.append((list(widths), reps))
        return {T: (0.01 * T, 0.001) for T in widths}

    monkeypatch.setattr(W, "time_rounds", fake_time_rounds)
    monkeypatch.setattr(W, "get_runtime", lambda key: SimpleNamespace(synchronize=lambda: None))

    class StubEng(StepperWarmMixin):
        runtime_key = "mlx"
        spec_depth = 5
        warm_ids = list(range(1, 32))

        def __init__(self):
            self.drafter = SimpleNamespace(
                needs_taps=False,
                catch_up_rows=(),
                reset=lambda ids: None,
                push=lambda toks: None,
                propose=lambda k: [1] * k,
            )
            self.st = SimpleNamespace(plain_run_ok=lambda: False)
            self.spec_cost = CostModel()
            self.fed = []

        def _spec_policy(self, pick):
            return None

        def _verifier(self, **kw):
            return object()

    eng = StubEng()
    assert eng._warm_rounds(list(range(1, 32)), [])
    assert seen_reps and all(reps == 3 for _, reps in seen_reps), seen_reps
    assert set(eng.spec_cost.v) == {1, 2, 3, 4, 5, 6}


def test_seeded_spiked_row_clamps_monotonically_in_verify_and_next_rows():
    c = CostModel()
    # T=4 spiked to 95 ms during warmup while T=5=42 ms and T=6=45 ms
    c.seed({1: 0.030, 2: 0.034, 3: 0.038, 4: 0.095, 5: 0.042, 6: 0.045})
    assert c._next_rows(4) == pytest.approx(42.0)
    assert c.verify(4) == pytest.approx(42.0)
    assert c.verify(3) == pytest.approx(38.0)
    assert c.verify(5) == pytest.approx(42.0)
    assert c.verify(6) == pytest.approx(45.0)
    # Monotone across all widths
    vals = [c.verify(r) for r in range(1, 7)]
    assert vals == sorted(vals), vals

    # A measured row must NOT be clamped down by an unmeasured wider seed
    c2 = CostModel()
    c2.seed({1: 0.030, 2: 0.040, 4: 0.050})
    c2.obs_verify(2, 60.0)                                           # replaces seed 2 -> scales seed 4 to 75.0
    c2.v[4] = 20.0                                                   # artificially low unmeasured seed 4
    assert 4 in c2.seeded and 2 not in c2.seeded
    assert c2.verify(2) == pytest.approx(60.0)


def test_non_ctl_draft_policy_updates_cost_from_live_rounds_and_isolates_sampled():
    cm = CostModel()
    cm.seed({1: 0.030, 2: 0.090, 3: 0.040, 4: 0.045})
    dp = draft_policy(PolicyDepth(3), 3, ctl=None, cost=cm)
    # Captured rounds and ctl_ms=None must not touch cost
    dp.observe(1, 2, 1, 50.0, ctl_ms=200.0, captured=True)
    assert 2 in cm.seeded
    dp.observe(1, 2, 1, 50.0, draft_ms=5.0)                          # ctl_ms=None (synthetic/legacy call)
    assert 2 in cm.seeded
    # Live verified round with ctl_ms replaces the spiked seed
    dp.observe(1, 2, 1, 38.0, ctl_ms=33.0, captured=False)
    assert 2 not in cm.seeded and cm.v[2] == pytest.approx(33.0)
    # Subsequent live round applies EMA
    dp.observe(1, 2, 1, 36.0, ctl_ms=31.0, captured=False)
    assert 31.0 < cm.v[2] < 33.0
    # BreakEven plain rounds must not feed obs_verify
    dp.be_plain = True
    before = cm.v[2]
    dp.observe(1, 2, 1, 99.0, ctl_ms=99.0, captured=False)
    assert cm.v[2] == before

    # close_extra logs dp.cost when ctl is None (so sampled runs report their sampled table, not greedy eng.spec_cost)
    sampled_cm = cm.sampled()
    sampled_cm.obs_verify(2, 41.0)
    dp_sampled = DraftPolicy(PolicyDepth(3), ctl=None, cost=sampled_cm)
    logs = []
    eng = SimpleNamespace(
        log=logs.append,
        stats={"spec_draft_ms": 5.0, "spec_verify_ms": 40.0, "spec_feed_ms": 1.0},
        spec_cost=cm,
    )
    arm.close_extra(eng, SimpleNamespace(name="mtp"), dp_sampled, None, (2, 4, 3), 0, {}, [0, 0, 0, 0, 0], (0.0, 0.0, 0.0))
    assert logs and "2: 41.0" in logs[0], logs


# ------------------------------------------------------------------------------------------------ 3. kv_disk coalescing & leaf flushes
def test_hot_agent_turns_coalesce_by_block_stride_while_forced_tail_flushes(tmp_path):
    d = K.KvDisk(str(tmp_path), {"backend": "np", "model": "agent"}, block=8192, min_tokens=1, writer=False)
    ids = _ids(18000, seed=11)
    tree = lambda n: {"kv": np.arange(n, dtype=np.int32)}
    stats = {}

    # Turn 1 (n=1000): first checkpoint of chain -> written
    assert K.end_of_request(d, ids[:1000], lambda: (tree(10), None), stats)
    assert d.stats["saved"] == 1 and stats["kv_disk_saved"] == 1

    # Turns 2..16 (+500 tok each, up to 8500 -> delta 7500 < 8192): ALL coalesced on hot path!
    dumps = 0

    def count_dump(n):
        nonlocal dumps
        dumps += 1
        return tree(n), None

    for n in range(1500, 9000, 500):
        assert not K.end_of_request(d, ids[:n], lambda n=n: count_dump(n), stats)
    assert d.stats["saved"] == 1 and dumps == 0                      # zero redundant dumps or writes!

    # Forced leaf flush (eviction / idle / shutdown) at n=8500 writes immediately (7500 >= tail=256)
    assert K.end_of_request(d, ids[:8500], lambda: (tree(85), None), stats, force_tail=True)
    assert d.stats["saved"] == 2 and d.peek(ids) == 8500 and d.is_end(ids, 8500)

    # Next hot turn past +block (8500 + 8192 = 16692) writes normally
    assert K.end_of_request(d, ids[:16692], lambda: (tree(166), None), stats)
    assert d.stats["saved"] == 3 and d.peek(ids) == 16692


def test_writer_queue_coalesces_superseded_same_chain_checkpoints(tmp_path, monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    written = []
    d = K.KvDisk(str(tmp_path), {"backend": "np", "model": "coal"}, block=64, min_tokens=1, writer=True)
    real_write = d._write

    def slow_write(job):
        if not started.is_set():
            started.set()
            gate.wait(timeout=10)
        written.append(job[0])
        return real_write(job)

    monkeypatch.setattr(d, "_write", slow_write)
    try:
        blocker = _ids(200, seed=1)
        chain_a = _ids(500, seed=2)
        chain_b = _ids(300, seed=3)

        # Job 0 blocks the writer thread so subsequent saves queue in _pending
        assert d.save(blocker, 80, {"a": np.zeros(8, np.float32)})
        assert started.wait(timeout=5)

        # Queue 3 growing checkpoints of chain_a + 1 of unrelated chain_b
        assert d.save(chain_a, 100, {"a": np.ones(10, np.float32)}, end=True)
        assert d.save(chain_b, 150, {"a": np.full(15, 2.0, np.float32)}, end=True)
        assert d.save(chain_a, 200, {"a": np.full(20, 3.0, np.float32)}, end=True)
        assert d.save(chain_a, 300, {"a": np.full(30, 4.0, np.float32)}, end=True)

        assert d.stats["coalesced"] == 2                             # n=100 and n=200 of chain_a dropped!
        gate.set()
        d.flush()
    finally:
        gate.set()
        d.close()

    assert written == [80, 150, 300], written
    assert d._qbytes == 0
    # Restart sees chain_a at 300 and chain_b at 150
    d2 = K.KvDisk(str(tmp_path), {"backend": "np", "model": "coal"}, block=64, min_tokens=1, writer=False)
    assert d2.peek(chain_a) == 300 and d2.peek(chain_b) == 150


def test_mlx_prefix_eviction_flushes_only_leaves_and_survives_restart(tmp_path, monkeypatch):
    class StubEntries:
        snapshot = restore = staticmethod(lambda e: e)
        nbytes = staticmethod(lambda e: 100)
        shared_parts = staticmethod(lambda e: {})

    class StubMlxEng(StepperPrefixMixin, SnapshotPrefix):
        def __init__(self, disk):
            self._init_prefix(StubEntries())
            self.n_snaps = 2
            self.disk = disk
            self.disk_ns = "ns0"
            self.stats = collections.Counter()
            self.log = lambda *a: None
            self.st = None
            self.fed = []
            self.fed_ns = "ns0"
            self.tap_tail = None

    monkeypatch.setattr(K, "mlx_dump", lambda snap, tail=None: ({"v": np.asarray(snap, dtype=np.int32)}, None))
    d = K.KvDisk(str(tmp_path), {"backend": "mlx-stub", "model": "m"}, block=8192, min_tokens=1, writer=False)
    eng = StubMlxEng(d)

    chain_a = _ids(3000, seed=21)
    chain_b = _ids(3000, seed=22)
    chain_c = _ids(3000, seed=23)

    # Turn 1 of chain A (n=1000): hot turn writes to disk (d=0), snapshot saved in RAM as turn-cut mark
    eng._save_snap(chain_a[:1000], [1000], None, "ns0", cut=True)
    eng._disk_flush((chain_a[:1000], [1000], None))
    assert d.peek(chain_a) == 1000 and d.stats["saved"] == 1

    # Turn 2 of chain A (n=1500): extends Turn 1 -> hot turn skipped (< block=8192)
    eng._save_snap(chain_a[:1500], [1500], None, "ns0", cut=True)
    eng._disk_flush((chain_a[:1500], [1500], None))
    assert d.stats["saved"] == 1 and d.peek(chain_a) == 1000

    # Turn 1 of chain B (n=1200): evicts k1000 (oldest). k1000 is superseded by k1500 -> NOT flushed!
    eng._save_snap(chain_b[:1200], [1200], None, "ns0", cut=True)
    assert d.stats["saved"] == 1                                     # k1000 was superseded, no write

    # Turn 1 of chain C (n=1300): evicts k1500 (oldest). k1500 is the disk-mark leaf -> flushed with force_tail=True!
    eng._save_snap(chain_c[:1300], [1300], None, "ns0", cut=True)
    assert d.stats["saved"] == 2 and d.peek(chain_a) == 1500

    # Restart restores Turn 2 (1500) of chain A!
    d2 = K.KvDisk(str(tmp_path), {"backend": "mlx-stub", "model": "m"}, block=8192, min_tokens=1, writer=False)
    assert d2.peek(chain_a) == 1500


# ------------------------------------------------------------------------------------------------ review regressions (1..5)
def test_coalesce_preserves_earlier_queued_checkpoint_when_still_full(tmp_path, monkeypatch):
    """Finding 1: _coalesce_plan_locked must not drop an earlier queued checkpoint if the new one is still refused by _full()."""
    gate = threading.Event()
    started = threading.Event()
    written = []
    d = K.KvDisk(str(tmp_path), {"backend": "np", "model": "fullcoal"}, block=64, min_tokens=1, writer=True)
    real_write = d._write

    def slow_write(job):
        if not started.is_set():
            started.set()
            gate.wait(timeout=10)
        written.append(job[0])
        return real_write(job)

    monkeypatch.setattr(d, "_write", slow_write)
    try:
        blocker = _ids(200, seed=51)
        chain_a = _ids(500, seed=52)
        chain_b = _ids(300, seed=53)
        chain_c = _ids(300, seed=54)

        assert d.save(blocker, 80, {"a": np.zeros(8, np.float32)})
        assert started.wait(timeout=5)
        assert d.save(chain_a, 100, {"a": np.ones(10, np.float32)}, end=True)
        assert d.save(chain_b, 120, {"a": np.ones(12, np.float32)}, end=True)
        assert d.save(chain_c, 140, {"a": np.ones(14, np.float32)}, end=True)

        # Tighten QUEUE_BYTES so even after freeing chain_a@100 (40 B), chain_a@200 (800 B) is still over cap
        monkeypatch.setattr(K, "QUEUE_BYTES", 200)
        assert not d.save(chain_a, 200, {"a": np.ones(200, np.float32)}, end=True)
        assert d.stats["skipped_busy"] == 1 and d.stats["coalesced"] == 0
        assert d.has(chain_a, 100)                                   # earlier queued checkpoint survived intact!

        gate.set()
        d.flush()
    finally:
        gate.set()
        d.close()

    assert 100 in written and 200 not in written and d._qbytes == 0
    d2 = K.KvDisk(str(tmp_path), {"backend": "np", "model": "fullcoal"}, block=64, min_tokens=1, writer=False)
    assert d2.peek(chain_a) == 100


def test_mlx_chat_turn_cut_flushed_not_diverging_reply_or_unsafe_fed(tmp_path, monkeypatch):
    """Finding 2: chat turn-cut mark stays flushable even when a post-decode prompt+reply snapshot extends it in PrefixCache;
    generated-reply snapshots and unsafe live self.st/self.fed (half_read / st.n mismatch) are NOT flushed to disk."""
    class StubEntries:
        snapshot = restore = staticmethod(lambda e: e)
        nbytes = staticmethod(lambda e: 100)
        shared_parts = staticmethod(lambda e: {})

    class StubMlxEng(StepperPrefixMixin, SnapshotPrefix):
        def __init__(self, disk):
            self._init_prefix(StubEntries())
            self.n_snaps = 8
            self.disk = disk
            self.disk_ns = "ns0"
            self.disk_pending = None
            self.stats = collections.Counter()
            self.log = lambda *a: None
            self.st = SimpleNamespace(n=10, half_read=True, snapshot=lambda: pytest.fail("must not snapshot unsafe live self.st"))
            self.fed = []
            self.fed_ns = "ns0"
            self.tap_tail = None

    monkeypatch.setattr(K, "mlx_dump", lambda snap, tail=None: ({"v": np.asarray(snap, dtype=np.int32)}, None))
    d = K.KvDisk(str(tmp_path), {"backend": "mlx-chat", "model": "m"}, block=8192, min_tokens=1, writer=False)
    eng = StubMlxEng(d)

    turn1_cut = _ids(1000, seed=61)
    turn2_cut = turn1_cut + _ids(500, seed=62)                       # len 1500
    turn2_reply = turn2_cut + _ids(400, seed=63)                     # len 1900 (prompt + generated reply)
    turn3_rerendered = turn2_cut + _ids(300, seed=64)                # Turn 3 re-renders reply differently after token 1500!
    eng.fed = turn2_reply + _ids(300, seed=65)                       # unsafe live self.fed (len 2200, st.n=10, half_read=True)

    # Turn 1 cut written on hot path (d=0)
    eng._save_snap(turn1_cut, [1000], None, "ns0", cut=True)
    eng._disk_flush((turn1_cut, [1000], None))
    assert d.stats["saved"] == 1

    # Turn 2 cut coalesced on hot path (< 8192), then Turn 2 prompt+reply saved as non-cut snapshot extending k_1500!
    eng._save_snap(turn2_cut, [1500], None, "ns0", cut=True)
    eng._disk_flush((turn2_cut, [1500], None))
    eng._save_snap(turn2_reply, [1900], None, "ns0", cut=False)      # sets parent=k_1500 so nchild[k_1500] == 1!
    k1500 = prefix_digests(turn2_cut, [1500])[0]
    assert eng.prefix.nchild[k1500] == 1

    # Idle / shutdown flush writes the reusable turn-cut 1500 (NOT 1900 reply, NOT unsafe 2200 self.fed)
    assert eng._flush_dirty_leaves() == 1
    assert d.stats["saved"] == 2
    assert d.peek(turn3_rerendered) == 1500                          # Turn 3 re-rendered after restart hits 1500!
    assert d.peek(turn2_reply + [1]) == 1500                         # 1900 was NOT written

    # Also verify eviction of a turn-cut leaf flushes even while its prompt+reply child is still resident
    d_ev = K.KvDisk(str(tmp_path / "ev"), {"backend": "mlx-chat-ev", "model": "m"}, block=8192, min_tokens=1, writer=False)
    eng_ev = StubMlxEng(d_ev)
    eng_ev._save_snap(turn1_cut, [1000], None, "ns0", cut=True)
    eng_ev._disk_flush((turn1_cut, [1000], None))
    eng_ev._save_snap(turn2_cut, [1500], None, "ns0", cut=True)
    eng_ev._save_snap(turn2_reply, [1900], None, "ns0", cut=False)
    eng_ev.prefix._evict(k1500)                                      # evict turn-cut while prompt+reply child is still in prefix
    assert d_ev.peek(turn3_rerendered) == 1500


def test_pressure_at_floor_empties_cache_before_evicting_snapshot(monkeypatch):
    """Finding 3: at floor with cache_bytes <= floor, try empty_cache() once before destroying an unwanted KV snapshot."""
    G = 2 ** 30
    need = cache_policy.pressure_threshold_bytes(mlx_meta, 256 * G)
    now = [1000.0]
    free = [need - G]

    class StubRt:
        lim = 2 * G
        clears = 0

        def set_cache_limit(self, n):
            prev, self.lim = self.lim, int(n)
            return prev

        def empty_cache(self):
            self.clears += 1
            free[0] = need + G                                       # clearing Metal buffer cache alone recovers above need

        def cache_bytes(self):
            return int(1.5 * G)                                      # <= floor (2 GiB)

    rt = StubRt()
    monkeypatch.setitem(runtime_iface._REGISTRY, "mlx", rt)
    monkeypatch.setattr(kv_budget, "reclaimable_bytes", lambda: free[0])
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: 256 * G)
    monkeypatch.setattr(mlx_memory, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", 2 * G)
    monkeypatch.setattr(mlx_memory, "CACHE_GOV", {})
    monkeypatch.setattr(mlx_memory, "PRESSURE", {"at": None, "on": True, "floor": 2 * G, "bottom": 2 * G, "limit": 8 * G, "previous": 8 * G, "short_at": 990.0, "hold": 60.0})
    monkeypatch.setattr(mlx_meta, "CACHE_INFO", dict(mlx_meta.CACHE_INFO))
    monkeypatch.setattr(mlx_memory, "CACHE_INFO", mlx_meta.CACHE_INFO)

    pc = PrefixCache(SimpleNamespace(snapshot=lambda e: e, restore=lambda e: e, nbytes=lambda e: 10 * G, shared_parts=lambda e: {}), 0, math.inf)
    k = prefix_digests([1, 2, 3, 4], [4])[0]
    pc.store(k, object())
    stats = collections.Counter()
    mlx_memory.relieve_pressure(pc, None, stats, log=lambda *a: None)
    assert rt.clears == 1 and len(pc.entries) == 1                   # cache clear recovered memory -> multi-GiB KV snapshot preserved!
    assert stats["mem_pressure_snaps_evicted"] == 0 and stats["mem_pressure_reliefs"] == 1


def test_prefix_cache_replace_restores_nchild_before_shrink():
    """Finding 4: store(replace=True) restores nchild BEFORE shrink() so child eviction unlinks cleanly without leaving phantom nchild > 0."""
    backend = SimpleNamespace(snapshot=lambda e: e, restore=lambda e: e, nbytes=lambda e: e, shared_parts=lambda e: {})
    pc = PrefixCache(backend, 0, budget_bytes=200, evict_mode="chain", lone_slack=1.0)
    k_parent = (10, b"p" * 16)
    k_child = (20, b"c" * 16)
    pc.store(k_parent, 100)
    pc.store(k_child, 100, parent=k_parent)
    assert pc.nchild[k_parent] == 1

    # Replace k_parent with a 150-byte entry (sparing k_parent): shrink() evicts k_child to fit under budget=200
    pc.store(k_parent, 150, replace=True, spare=(k_parent,))
    assert k_parent in pc.entries and k_child not in pc.entries
    assert pc.nchild.get(k_parent, 0) == 0                           # no phantom nchild left behind!

    # Also verify chain mode sees k_parent as non-leaf during shrink() when replacing with a third entry present
    pc2 = PrefixCache(backend, 0, budget_bytes=200, evict_mode="chain", lone_slack=1.0)
    k_other = (15, b"o" * 16)
    pc2.store(k_parent, 50)
    pc2.store(k_child, 50, parent=k_parent)
    pc2.store(k_other, 50)
    # Replace k_parent with 120 bytes (total 220 > 200): chain mode picks k_parent (nchild=1 > 0) unless spared, confirming nchild was restored before shrink()
    evicted = []
    pc2.on_evict = lambda k, e, is_leaf: evicted.append((k, is_leaf))
    pc2.store(k_parent, 120, replace=True)
    assert evicted == [(k_parent, False)]


def test_warm_rounds_drops_reps_to_1_mid_budget_so_wide_widths_compile(monkeypatch):
    """Finding 5: ROUNDS_S=3.5 + dropping reps from 3 -> 1 past 50% of budget prevents wide verify widths (T=4..6) from starving on slow models."""
    import kyojin_core.engine.warm as W

    assert W.ROUNDS_S >= 3.0
    clock = [0.0]
    seen = []

    def fake_time_rounds(verifier, widths, text, sync, clk, *, draft=None, after=None, reps=5, **kw):
        seen.append((widths[0], reps))
        clock[0] += 0.3 * reps                                       # 0.9 s for reps=3, 0.3 s for reps=1
        return {T: (0.05 * T, 0.005) for T in widths}

    monkeypatch.setattr(W, "time_rounds", fake_time_rounds)
    monkeypatch.setattr(W, "get_runtime", lambda key: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(W.time, "time", lambda: clock[0])

    class StubEng(StepperWarmMixin):
        runtime_key = "mlx"
        spec_depth = 5
        warm_ids = list(range(1, 32))

        def __init__(self):
            self.drafter = SimpleNamespace(
                needs_taps=False, catch_up_rows=(), reset=lambda ids: None, push=lambda toks: None, propose=lambda k: [1] * k,
            )
            self.st = SimpleNamespace(plain_run_ok=lambda: False)
            self.spec_cost = CostModel()
            self.fed = []

        def _spec_policy(self, pick):
            return None

        def _verifier(self, **kw):
            return object()

    eng = StubEng()
    assert eng._warm_rounds(list(range(1, 32)), [])
    assert [T for T, _ in seen] == [1, 2, 3, 4, 5, 6], seen          # ALL widths compiled & seeded!
    assert seen[0] == (1, 3) and seen[1] == (2, 3)                   # early widths get 3-rep median
    assert any(reps == 1 for T, reps in seen if T >= 4), seen        # dropped to reps=1 mid-budget so T=4..6 didn't starve
    assert set(eng.spec_cost.v) == {1, 2, 3, 4, 5, 6}


def test_torch_batch_slots_eviction_flushes_leaves_not_parents_or_erased(tmp_path, monkeypatch):
    class StubPool:
        def __init__(self):
            self.sess = {}
            self.closed = []

        def close(self, sid):
            self.closed.append(sid)
            self.sess.pop(sid, None)

    class StubTorchEng(BatchSlotsMixin, Engine):
        def __init__(self, disk):
            self.pool = StubPool()
            self.prefix = PrefixCache(None, 0, 0)
            self.sid = 0
            self.park = None
            self.disk = disk
            self.stats = collections.Counter()
            self.log = lambda *a: None

    monkeypatch.setattr(K, "torch_dump", lambda sess, n: {"v": np.asarray([n], dtype=np.int32)})
    d = K.KvDisk(str(tmp_path), {"backend": "torch-stub", "model": "m"}, block=8192, min_tokens=1, writer=False)
    eng = StubTorchEng(d)

    chain_a = _ids(3000, seed=31)
    chain_b = _ids(3000, seed=32)

    # Seed disk with n=1000 of chain A
    eng.pool.sess[1] = {"psnap": (chain_a[:1000], "s1")}
    assert K.pool_end_of_request(d, eng.pool, 1, eng.stats, eng.log)
    assert d.stats["saved"] == 1

    # Kept sessions: s1 (parent n=1000), s2 (leaf n=1500 of chain A), s3 (leaf n=1200 of chain B)
    eng.pool.sess[2] = {"psnap": (chain_a[:1500], "s2")}
    eng.pool.sess[3] = {"psnap": (chain_b[:1200], "s3")}
    eng.kept = [[1, chain_a[:1000]], [2, chain_a[:1500]], [3, chain_b[:1200]]]

    # Evicting parent s1 while s2 extends it in kept: NOT a leaf -> skipped!
    eng.kept.remove([1, chain_a[:1000]])
    eng._evict([1, chain_a[:1000]])
    assert 1 in eng.pool.closed and d.stats["saved"] == 1

    # Evicting leaf s2: IS a leaf -> flushed with force_tail=True BEFORE pool.close(2)!
    eng.kept.remove([2, chain_a[:1500]])
    eng._evict([2, chain_a[:1500]])
    assert 2 in eng.pool.closed and d.stats["saved"] == 2 and d.peek(chain_a) == 1500

    # slot_erase() explicitly drops RAM without flushing s3 to disk
    eng.slot_erase()
    assert 3 in eng.pool.closed and d.stats["saved"] == 2 and d.peek(chain_b) == 0


def test_engine_stop_and_idle_flush_dirty_leaves_before_restart(tmp_path, monkeypatch):
    class StubEngine(StepperPrefixMixin, SnapshotPrefix, Engine):
        ctx = 4096

        def __init__(self, disk):
            self._init_admission()
            self._init_prefix(SimpleNamespace(
                snapshot=lambda e: e, restore=lambda e: e, nbytes=lambda e: 100, shared_parts=lambda e: {},
            ))
            self.disk = disk
            self.disk_ns = "ns0"
            self.disk_pending = None
            self.st = None
            self.fed = []
            self.fed_ns = "ns0"
            self.tap_tail = None
            self.log = lambda *a: None

    monkeypatch.setattr(K, "mlx_dump", lambda snap, tail=None: ({"v": np.asarray(snap, dtype=np.int32)}, None))
    chain = _ids(3000, seed=41)

    # 1. Clean shutdown flush (threaded Engine.start() -> dirty leaf -> Engine.stop())
    monkeypatch.setenv("KYOJIN_KV_DISK_IDLE_S", "0")                 # isolate shutdown flush from idle flush
    d_stop = K.KvDisk(str(tmp_path / "stop"), {"backend": "stub", "model": "m"}, block=8192, min_tokens=1, writer=True)
    eng = StubEngine(d_stop)
    eng._save_snap(chain[:1000], [1000], None, "ns0", cut=True)
    eng._disk_flush((chain[:1000], [1000], None))                    # turn 1 written (d=0)
    d_stop.flush()
    eng._save_snap(chain[:1500], [1500], None, "ns0", cut=True)
    eng._disk_flush((chain[:1500], [1500], None))                    # turn 2 coalesced (< 8192)
    assert d_stop.peek(chain) == 1000
    eng.start()
    assert eng.ready.wait(timeout=5)
    eng.stop()                                                       # flushes leaf 1500 on engine thread, then closes disk
    d_reopen = K.KvDisk(str(tmp_path / "stop"), {"backend": "stub", "model": "m"}, block=8192, min_tokens=1, writer=False)
    assert d_reopen.peek(chain) == 1500

    # 2. Idle flush (after KYOJIN_KV_DISK_IDLE_S without calling stop() — simulates hard crash after agent finishes)
    monkeypatch.setenv("KYOJIN_KV_DISK_IDLE_S", "0.1")
    d_idle = K.KvDisk(str(tmp_path / "idle"), {"backend": "stub", "model": "m"}, block=8192, min_tokens=1, writer=True)
    eng2 = StubEngine(d_idle)
    eng2._save_snap(chain[:1000], [1000], None, "ns0", cut=True)
    eng2._disk_flush((chain[:1000], [1000], None))
    d_idle.flush()
    eng2._save_snap(chain[:1500], [1500], None, "ns0", cut=True)
    eng2._disk_flush((chain[:1500], [1500], None))
    assert d_idle.peek(chain) == 1000
    eng2.start()
    try:
        assert eng2.ready.wait(timeout=5)
        deadline = time.time() + 5.0
        while d_idle.peek(chain) < 1500 and time.time() < deadline:
            time.sleep(0.05)
        assert d_idle.peek(chain) == 1500                            # flushed automatically while idle!
    finally:
        eng2.stop()
    d_reopen2 = K.KvDisk(str(tmp_path / "idle"), {"backend": "stub", "model": "m"}, block=8192, min_tokens=1, writer=False)
    assert d_reopen2.peek(chain) == 1500
