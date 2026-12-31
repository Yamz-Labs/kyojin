# SPDX-License-Identifier: MIT
"""CPU unit tests for m277 generic admission & restore OOM fixes:
1. Direct H2D single-alloc restore in kv_disk_adapters.torch_restore (no staging _to_device for tag=="n").
2. Park/disk-aware spare() / in_place() in BatchGraphEngine._vram_admits.
3. Cache-dependent admission verification against dev_free() after flush() in kv_budget.admit_ladder.
4. Admission reclaim aligned with _room_for_restore: _reclaim_dead flush, solo_over > 0, and drop_spec before evict_useless / hold.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine import kv_budget as KB  # noqa: E402
from kyojin_core.engine import kv_disk_adapters as KDA  # noqa: E402
from kyojin_core.kv.live import copy_rows, lane_cap, page_ceil  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_batch_engine import BPool, _exact_kv_rows  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


# ------------------------------------------------------------------ 1. Direct H2D single-alloc restore
def test_torch_restore_n_single_alloc_static_rows_first_and_bit_exact(monkeypatch):
    """tag=='n' static KV restores directly at lane_cap(n+1) without staging _to_device(ent, dev), halving transient peak allocation."""
    g = torch.Generator().manual_seed(42)
    n, H, D, max_ctx = 600, 4, 32, 4096
    # _rows_first layout [n, H, D] as torch_dump produces for static KV
    kk_rf = torch.randn(n, H, D, generator=g, dtype=torch.bfloat16)
    vv_rf = torch.randn(n, H, D, generator=g, dtype=torch.bfloat16)
    tree = {"kv0": ["n", {"kk": kk_rf.clone(), "vv": vv_rf.clone(), "n": n, "_rows_first": 1}]}

    to_dev_calls = []
    monkeypatch.setattr(KDA, "_to_device", lambda x, dev: (to_dev_calls.append((x, dev)), x)[1])

    allocs = []
    orig_alloc = KDA._alloc_copy_rows

    def spy_alloc(src, cap, rows, axis, dev, fill=0):
        out = orig_alloc(src, cap, rows, axis, dev, fill=fill)
        allocs.append((tuple(out.shape), out.numel() * out.element_size(), dev))
        return out

    monkeypatch.setattr(KDA, "_alloc_copy_rows", spy_alloc)

    sess = {"ex": NS(state={"kv0": {"max_ctx": max_ctx}}, rope_delta=0), "pos": 0}
    ids = list(range(n + 5))
    assert KDA.torch_restore(sess, tree, ids, n, device="cpu")
    assert to_dev_calls == []                                           # tag=="n" never calls _to_device on ent
    cap = lane_cap(n + 1, 0, max_ctx)
    assert len(allocs) == 2                                             # exactly 1 alloc for kk and 1 for vv (not 2x)
    assert all(shape == (H, cap, D) and dev == "cpu" for shape, _, dev in allocs)
    st = sess["ex"].state["kv0"]
    assert st["n"] == n and st["kk"].shape == (H, cap, D) and st["vv"].shape == (H, cap, D)
    assert torch.equal(st["kk"][:, :n], kk_rf.transpose(0, 1))
    assert torch.equal(st["vv"][:, :n], vv_rf.transpose(0, 1))
    assert torch.equal(st["kk"][:, n:], torch.zeros(H, cap - n, D, dtype=torch.bfloat16))
    # Mutating restored state never mutates the host tree
    st["kk"].zero_()
    assert torch.equal(tree["kv0"][1]["kk"], kk_rf)


def test_torch_restore_n_in_place_does_zero_allocs_and_keeps_storage(monkeypatch):
    """When dst already holds >= n rows, _rows_in_place copies directly H2D into existing buffers with zero new allocations."""
    g = torch.Generator().manual_seed(7)
    n, cap, H, D = 300, 512, 4, 16
    kk_src = torch.randn(n, H, D, generator=g, dtype=torch.float16)
    vv_src = torch.randn(n, H, D, generator=g, dtype=torch.float16)
    tree = {"kv0": ["n", {"kk": kk_src, "vv": vv_src, "n": n, "_rows_first": 1}]}

    monkeypatch.setattr(KDA, "_to_device", lambda *a: pytest.fail("_to_device must not run on tag=='n'"))
    monkeypatch.setattr(KDA, "_restore_n", lambda *a: pytest.fail("_restore_n must not run when _rows_in_place fits"))

    dst_kk = torch.zeros(H, cap, D, dtype=torch.float16)
    dst_vv = torch.zeros(H, cap, D, dtype=torch.float16)
    ptr_k, ptr_v = dst_kk.untyped_storage().data_ptr(), dst_vv.untyped_storage().data_ptr()
    sess = {"ex": NS(state={"kv0": {"kk": dst_kk, "vv": dst_vv, "n": 0}}, rope_delta=0), "pos": 0}
    assert KDA.torch_restore(sess, tree, list(range(n + 2)), n, device="cpu")
    st = sess["ex"].state["kv0"]
    assert st["kk"].untyped_storage().data_ptr() == ptr_k and st["vv"].untyped_storage().data_ptr() == ptr_v
    assert torch.equal(st["kk"][:, :n], kk_src.transpose(0, 1))
    assert torch.equal(st["vv"][:, :n], vv_src.transpose(0, 1))


def test_torch_restore_n_packed_kv_and_q8_latent_single_alloc(monkeypatch):
    """Packed KV (_kvfmt/_kvpage/_kvx) and q8 MLA latent (_latent/_q8) allocate once at target cap with fill=1 on q8 scales."""
    g = torch.Generator().manual_seed(11)
    n = 300
    packed = {
        "kk": torch.randint(0, 127, (1, n, 32), generator=g, dtype=torch.uint8),
        "vv": torch.randint(0, 127, (1, n, 32), generator=g, dtype=torch.uint8),
        "sk": torch.randn(1, n, 4, generator=g, dtype=torch.float16),
        "sv": torch.randn(1, n, 4, generator=g, dtype=torch.float16),
        "_kvfmt": (4, 4), "_kvpage": 256, "_kvx": ("sk", "sv"), "n": n,
    }
    latent = {
        "k": torch.randint(-120, 120, (n, 64), generator=g, dtype=torch.int8),
        "ks": torch.randn(n, 1, generator=g, dtype=torch.float16),
        "_latent": 1, "_q8": 1, "n": n,
    }
    tree = {"p": ["n", packed], "m": ["n", latent]}
    monkeypatch.setattr(KDA, "_to_device", lambda *a: pytest.fail("_to_device must not run on tag=='n'"))

    sess = {"ex": NS(state={"p": {}, "m": {}}, rope_delta=0), "pos": 0}
    assert KDA.torch_restore(sess, tree, list(range(n + 2)), n, device="cpu")
    pst, mst = sess["ex"].state["p"], sess["ex"].state["m"]
    assert pst["kk"].shape == (1, page_ceil(n + 1, 256), 32)
    assert torch.equal(pst["kk"][:, :n], packed["kk"]) and torch.equal(pst["sv"][:, :n], packed["sv"])
    assert pst["_kvfmt"] == (4, 4) and pst["n"] == n
    assert mst["k"].shape[0] >= n + 1 and torch.equal(mst["k"][:n], latent["k"])
    assert torch.equal(mst["ks"][:n], latent["ks"])
    assert torch.all(mst["ks"][n:] == 1)                                # q8 scales past n are filled with 1
    assert mst["n"] == n


def test_torch_restore_mixed_tags_only_moves_non_n_to_device(monkeypatch):
    """In a hybrid state (tag=='n' KV + tag=='inplace' recurrent), only non-'n' tags call _to_device."""
    n = 128
    rec = torch.randn(1, 1, 4, 4)
    tree = {
        "kv": ["n", {"kk": torch.randn(n, 2, 8), "vv": torch.randn(n, 2, 8), "n": n, "_rows_first": 1}],
        "rec": ["inplace", {"rec": rec.clone()}, {"_K": 4, "_hist": 1}],
    }
    moved = []
    real_to = KDA._to_device

    def spy_to(x, dev):
        if isinstance(x, list) and x and isinstance(x[0], str):
            moved.append(x[0])
        return real_to(x, dev)

    monkeypatch.setattr(KDA, "_to_device", spy_to)
    sess = {"ex": NS(state={"kv": {}, "rec": {"rec": torch.zeros(1, 1, 4, 4)}}, rope_delta=0), "pos": 0}
    assert KDA.torch_restore(sess, tree, list(range(n + 2)), n, device="cpu")
    assert moved == ["inplace"]
    assert torch.equal(sess["ex"].state["rec"]["rec"], rec)


def test_copy_rows_cross_device_strided_copies_contiguous_slices():
    """Cross-device copy_rows on axis>0 with strided dst copies contiguous leading slices (avoiding CUDA temp buffer allocation)."""
    H, cap, n, D = 4, 16, 10, 8
    src_raw = torch.randn(n, H, D).transpose(0, 1)                      # non-contiguous [H, n, D]
    dst_raw = torch.zeros(H, cap, D)
    copies = []

    class _FakeDevTensor:
        def __init__(self, t, dev):
            self._t, self.device, self.shape = t, dev, t.shape

        def narrow(self, axis, start, length):
            return _FakeDevTensor(self._t.narrow(axis, start, length), self.device)

        def is_contiguous(self):
            return self._t.is_contiguous()

        def __getitem__(self, idx):
            return _FakeDevTensor(self._t[idx], self.device)

        def copy_(self, other):
            copies.append((tuple(self.shape), self._t.is_contiguous()))
            self._t.copy_(other._t)
            return self

    copy_rows(_FakeDevTensor(dst_raw, "cuda:0"), _FakeDevTensor(src_raw, "cpu"), n, axis=1)
    assert len(copies) == H and all(shape == (n, D) and contig for shape, contig in copies)
    assert torch.equal(dst_raw[:, :n], src_raw)


# ------------------------------------------------------------------ 2. Park/disk-aware spare() / in_place()
@pytest.mark.parametrize("tier_attr", ["park", "disk"])
def test_vram_admits_does_not_spare_or_price_in_place_when_tier_has_deeper_hit(monkeypatch, tier_attr):
    """When host park or disk holds a deeper hit than any kept RAM session, spare()=[] and in_place()=False so kept sessions are evicted BEFORE restore."""
    _exact_kv_rows(monkeypatch)
    monkeypatch.setenv("KYOJIN_PC_MIN", "64")
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4")
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))

    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    fixed_t = lambda: torch.zeros(256, 1024, dtype=torch.float32)       # 1 MiB fixed state
    eng.pool.sess = {
        eng.sid: {"ex": NS(state={})},
        2: {"ex": NS(state={"kv0": kv(100), "conv": {"ring": fixed_t()}})},
    }
    eng.act = {}
    eng.kept = [[2, list(range(100))]]
    evicted = []

    def evict(ent, park=True):
        evicted.append(ent[0])
        free["b"] += 4 * MIB

    monkeypatch.setattr(eng, "_evict", evict)
    # Prompt shares 100 tokens with kept session 2, but tier has a 500-token checkpoint!
    new = NS(ids=list(range(100)) + list(range(1000, 1500)), max_new=10)
    eng.park = None
    eng.disk = None
    setattr(eng, tier_attr, NS(peek=lambda ids, above=0: 500 if above < 500 else 0))

    # Free fits KV + margin (would have falsely passed in_place reuse), but NOT KV + 2x fixed (need)
    free["b"] = GIB + 610 * row + 512 * 1024
    assert eng._vram_admits(new)
    assert evicted == [2] and eng.kept == []                            # kept session 2 evicted BEFORE restore, NOT spared!
    assert eng.stats.get("admit_vram_reuse_kept", 0) == 0


def test_vram_admits_still_spares_kept_when_tier_has_no_deeper_hit(monkeypatch):
    """Negative case: when park/disk has no hit deeper than RAM best, spare() and in_place() still protect the kept session."""
    _exact_kv_rows(monkeypatch)
    monkeypatch.setenv("KYOJIN_PC_MIN", "64")
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4")
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))

    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    fixed_t = lambda: torch.zeros(256, 1024, dtype=torch.float32)       # 1 MiB fixed state
    eng.pool.sess = {
        eng.sid: {"ex": NS(state={})},
        2: {"ex": NS(state={"kv0": kv(100), "conv": {"ring": fixed_t()}})},
    }
    eng.act = {}
    eng.kept = [[2, list(range(100))]]
    eng.park = NS(peek=lambda ids, above=0: 0)
    eng.disk = NS(peek=lambda ids, above=0: 0)
    evicted = []
    monkeypatch.setattr(eng, "_evict", lambda ent, park=True: evicted.append(ent[0]))

    new = NS(ids=list(range(100)) + [7] * 50, max_new=10)
    free["b"] = GIB + 160 * row + 1
    assert eng._vram_admits(new)
    assert evicted == [] and [e[0] for e in eng.kept] == [2]
    assert eng.stats.get("admit_vram_reuse_kept") == 1


# ------------------------------------------------------------------ 3. Verify dev_free on cache-dependent admissions
def _make_ops(dev_free, cached, *, running=1, kept=None, flush_fn=None, drop_spec_fn=None, reclaimable_fn=None, solo_over_fn=None, reset_solo_fn=None, evict=True):
    state = {"dev_free": dev_free, "cached": cached, "flushes": 0, "notes": [], "evicted": [], "spec_drops": 0, "solo_resets": 0}
    kept = list(kept or [])

    def _flush():
        state["flushes"] += 1
        if flush_fn is not None:
            flush_fn(state)

    def _drop_spec():
        state["spec_drops"] += 1
        if drop_spec_fn is not None:
            drop_spec_fn(state)

    def _reset_solo():
        state["solo_resets"] += 1
        if reset_solo_fn is not None:
            reset_solo_fn(state)

    ops = KB.NoRoom(0, running)
    ops.dev_free = lambda: state["dev_free"]
    ops.cached = lambda: state["cached"]
    ops.free = lambda: state["dev_free"] + state["cached"]
    ops.flush = _flush
    ops.kept = lambda: len(kept)
    ops.spare = lambda: []
    ops.in_place = lambda: False
    ops.evict_one = lambda spare: bool(kept) and (state["evicted"].append(kept.pop()) or True)
    ops.drop_kept = lambda: (state["evicted"].extend(kept), kept.clear())
    ops.note = state["notes"].append
    ops.evict = evict
    if reclaimable_fn is not None:
        ops.reclaimable = reclaimable_fn
    if drop_spec_fn is not None:
        ops.drop_spec = _drop_spec
    if solo_over_fn is not None:
        ops.solo_over = solo_over_fn
    ops.reset_solo = _reset_solo
    return ops, state, kept


def test_admit_ladder_fast_path_does_zero_flush_even_with_cached():
    """Fast path (dev_free >= need + margin) does zero flush calls even when cached > 0."""
    ops, st, _ = _make_ops(dev_free=5 * GIB, cached=2 * GIB, running=1)
    assert KB.admit_ladder(3 * GIB, 3 * GIB, 3 * GIB, 0, 0, 1 * GIB, ops)
    assert st["flushes"] == 0


def test_admit_ladder_reusable_cached_flushes_once_and_admits():
    """When reusable cached bridges dev_free shortfall, flush() releases it into dev_free and admits."""
    def release_cache(s):
        s["dev_free"] += s["cached"]
        s["cached"] = 0

    ops, st, _ = _make_ops(dev_free=2 * GIB, cached=3 * GIB, running=1, flush_fn=release_cache)
    assert KB.admit_ladder(3 * GIB, 3 * GIB, 3 * GIB, 0, 0, 1 * GIB, ops)
    assert st["flushes"] == 1


def test_admit_ladder_phantom_graph_pool_cached_is_not_trusted_and_holds_or_drops_spec():
    """Phantom cached (private CUDA graph pool surviving flush) must not fool admission: holds if unfreeable, admits if drop_spec releases it."""
    # Case A: phantom cached survives flush, no drop_spec -> must HOLD instead of falsely admitting!
    ops, st, _ = _make_ops(dev_free=512 * MIB, cached=4 * GIB, running=1)
    assert not KB.admit_ladder(2 * GIB, 2 * GIB, 2 * GIB, 0, 0, 1 * GIB, ops)
    assert st["flushes"] == 1

    # Case B: phantom cached survives flush, drop_spec frees the CUDA graph pool -> ADMITS!
    def free_pool(s):
        s["dev_free"] += s["cached"]
        s["cached"] = 0

    ops2, st2, _ = _make_ops(dev_free=512 * MIB, cached=4 * GIB, running=1, drop_spec_fn=free_pool)
    assert KB.admit_ladder(2 * GIB, 2 * GIB, 2 * GIB, 0, 0, 1 * GIB, ops2)
    assert st2["flushes"] == 1 and st2["spec_drops"] == 1
    assert "admit_vram_drop_spec" in st2["notes"]


def test_admit_ladder_phantom_cached_cannot_fool_reuse_kept_check():
    """When need > free - margin, a cache-dependent reuse <= free - margin must also verify dev_free via flush()."""
    ops, st, kept = _make_ops(dev_free=512 * MIB, cached=3 * GIB, running=1, kept=[1], reclaimable_fn=lambda: 256 * MIB)
    ops.spare = lambda: [1]
    ops.in_place = lambda: True
    # need=5 GiB > free(3.5)-margin(1)=2.5; reuse=2 GiB <= 2.5 ONLY via phantom cached -> flush reveals dev_free=0.5 -> evict_useless -> HOLD!
    assert not KB.admit_ladder(5 * GIB, 2 * GIB, 4 * GIB, 2 * GIB, 0, 1 * GIB, ops)
    assert st["flushes"] == 1
    assert "admit_vram_reuse_kept" not in st["notes"]
    assert "admit_vram_evict_useless" in st["notes"]
    assert kept == [1]                                                  # kept session spared since eviction still wouldn't fit


# ------------------------------------------------------------------ 4. Align admission reclaim with _room_for_restore & review regressions
def test_admit_ladder_reclaims_dead_cycles_before_evict_useless_and_drops_spec():
    """reclaimable() reclaims dead cycles via flush() before evict_useless, and drops spec graphs only when that is not enough."""
    # 4a: flush() reclaims dead cycles -> admits WITHOUT evicting kept or dropping spec!
    ops, st, kept = _make_ops(
        dev_free=1 * GIB, cached=0, running=1, kept=[1, 2],
        reclaimable_fn=lambda: 512 * MIB,
        flush_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 3 * GIB),
        drop_spec_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 2 * GIB),
    )
    assert KB.admit_ladder(2 * GIB, 2 * GIB, 2 * GIB, 0, 0, 1 * GIB, ops)
    assert st["flushes"] == 1 and st["spec_drops"] == 0 and kept == [1, 2]
    assert "admit_vram_evict_useless" not in st["notes"]

    # 4b: dead cycles not enough while others run -> evict_useless spares the kept sessions; the spec graphs go first (they are only speed)
    ops2, st2, kept2 = _make_ops(
        dev_free=512 * MIB, cached=0, running=1, kept=[1, 2],
        reclaimable_fn=lambda: 512 * MIB,
        drop_spec_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 256 * MIB),
    )
    assert not KB.admit_ladder(3 * GIB, 3 * GIB, 3 * GIB, 0, 0, 1 * GIB, ops2)
    assert st2["flushes"] == 1 and st2["spec_drops"] == 1 and kept2 == [1, 2]
    assert "admit_vram_evict_useless" in st2["notes"]

    # 4c: no kept sessions left and hard doesn't fit -> drop_spec runs before final hold and admits when it frees enough!
    ops3, st3, _ = _make_ops(
        dev_free=1 * GIB, cached=0, running=1, kept=[],
        drop_spec_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 3 * GIB),
    )
    assert KB.admit_ladder(2 * GIB, 2 * GIB, 2 * GIB, 0, 0, 1 * GIB, ops3)
    assert st3["spec_drops"] == 1 and "admit_vram_drop_spec" in st3["notes"]


def test_admit_ladder_phantom_cached_does_not_bypass_reclaimable_and_evict_kept():
    """Finding 4: when dev_free + got - margin < want <= dev_free + cached + got - margin, verify cached via flush() BEFORE evicting kept sessions."""
    # Phantom cached survives flush -> kept sessions are SPARED (admit_vram_evict_useless), not needlessly evicted!
    ops, st, kept = _make_ops(
        dev_free=512 * MIB, cached=3 * GIB, running=1, kept=[1, 2],
        reclaimable_fn=lambda: 2 * GIB,
    )
    assert not KB.admit_ladder(5 * GIB, 4 * GIB, 4 * GIB, 1 * GIB, 0, 1 * GIB, ops)
    assert st["flushes"] == 1 and kept == [1, 2] and st["evicted"] == []
    assert "admit_vram_evict_useless" in st["notes"]

    # Reusable cached moves to dev_free on flush -> reclaimable passes -> kept evicted -> ADMITS!
    def release_cache(s):
        s["dev_free"] += s["cached"]
        s["cached"] = 0

    ops2, st2, kept2 = _make_ops(
        dev_free=512 * MIB, cached=3 * GIB, running=1, kept=[1],
        reclaimable_fn=lambda: 2 * GIB,
        flush_fn=release_cache,
    )
    ops2.evict_one = lambda spare: bool(kept2) and (st2["evicted"].append(kept2.pop(0)), st2.__setitem__("dev_free", st2["dev_free"] + 2 * GIB)) is not None
    assert KB.admit_ladder(5 * GIB, 4 * GIB, 4 * GIB, 1 * GIB, 0, 1 * GIB, ops2)
    assert st2["evicted"] == [1] and "admit_vram_evict_useless" not in st2["notes"]


def test_admit_ladder_no_evict_never_flushes_or_drops_spec_or_solo():
    """Finding 3: when ops.evict is False (HOL backfill probe), NEVER flush, NEVER trust unverified cached, NEVER drop spec/solo/kept."""
    ops, st, kept = _make_ops(
        dev_free=512 * MIB, cached=4 * GIB, running=1, kept=[1], evict=False,
        drop_spec_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 4 * GIB),
        solo_over_fn=lambda m: True,
        reset_solo_fn=lambda s: s.__setitem__("dev_free", s["dev_free"] + 4 * GIB),
    )
    assert not KB.admit_ladder(2 * GIB, 2 * GIB, 2 * GIB, 0, 0, 1 * GIB, ops)
    assert st["flushes"] == 0 and st["spec_drops"] == 0 and st["solo_resets"] == 0 and kept == [1]


def test_torch_restore_mid_layer_oom_leaves_clean_state_and_no_leaked_tensors(monkeypatch):
    """Finding 2: mid-restore OOM must not leave half-mutated PackedKV/StaticKV dicts or leak previously restored layers' tensors."""
    import gc
    import weakref
    from kyojin_core.spec import state_iface as SI

    g = torch.Generator().manual_seed(99)
    n = 256
    packed = {
        "kk": torch.randint(0, 127, (1, n, 32), generator=g, dtype=torch.uint8),
        "vv": torch.randint(0, 127, (1, n, 32), generator=g, dtype=torch.uint8),
        "sk": torch.randn(1, n, 4, generator=g, dtype=torch.float16),
        "sv": torch.randn(1, n, 4, generator=g, dtype=torch.float16),
        "_kvfmt": (4, 4), "_kvpage": 256, "_kvx": ("sk", "sv"), "n": n,
    }
    tree = {
        "kv0": ["n", {"kk": torch.randn(n, 2, 16, generator=g), "vv": torch.randn(n, 2, 16, generator=g), "n": n, "_rows_first": 1}],
        "kv1": ["n", packed],
    }
    created = []
    orig_alloc = KDA._alloc_copy_rows

    def fail_on_4th(src, cap, rows, axis, dev, fill=0):
        # Calls 1,2 = kv0 kk,vv; Call 3 = kv1 kk; Call 4 = kv1 vv -> OOM mid-layer!
        if len(created) == 3:
            raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB")
        out = orig_alloc(src, cap, rows, axis, dev, fill=fill)
        created.append(weakref.ref(out))
        return out

    monkeypatch.setattr(KDA, "_alloc_copy_rows", fail_on_4th)
    sess = {"ex": NS(state={"kv0": {"max_ctx": 4096}, "kv1": {"spec": {"kind": "kv"}, "max_ctx": 4096}}, rope_delta=0), "pos": 0}
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        KDA.torch_restore(sess, tree, list(range(n + 2)), n, device="cpu")
    gc.collect()
    assert all(r() is None for r in created)                            # all 3 allocated tensors freed (zero leak)
    assert sess["pos"] == 0
    assert sess["ex"].state["kv0"] == {"max_ctx": 4096}
    assert sess["ex"].state["kv1"] == {"spec": {"kind": "kv"}, "max_ctx": 4096}     # no half-mutated _kvfmt / kk
    SI.reset_states(sess["ex"].state)                                   # reset_states succeeds cleanly


def test_batch_engine_spec_drop_preserves_plain_arena_active_lanes_and_does_not_thrash(monkeypatch):
    """Finding 1: admission spec drop never touches pool._ag, never runs while _flying, never disarms active lanes, and never thrashes per tick."""
    _exact_kv_rows(monkeypatch)
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    eng.pool.sess = {eng.sid: {"ex": NS(state={})}, 1: {"ex": NS(state={"kv0": kv(1000)})}, 2: {"ex": NS(state={"kv0": kv(1000)})}}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 1000, max_new=1000))}
    free = {"b": GIB + 1000 * row}                                      # tight: short of 4000 * row needed
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))

    disarmed = []
    monkeypatch.setattr(eng, "_disarm", disarmed.append)
    eng.pool._ag = {2: "plain_arena_graph"}
    eng._abk = {2: {"vg": {(4, None): "spec_vg"}, "bd": "spec_bd", "bp": None, "lh": {}}}
    eng._bs = {"sids": (1, 2)}                                          # sid 1 active, sid 2 inactive
    new = NS(ids=[0] * 2000, max_new=1000)

    # While a decode step is in flight (_flying != None): never droppable
    eng._flying = ("step",)
    assert not eng._droppable_spec_graphs(new)
    assert not eng._vram_admits(new)
    assert eng._bs is not None and eng.pool._ag == {2: "plain_arena_graph"} and eng._abk[2]["vg"]
    eng._flying = None

    # Only plain arena pool._ag present (no _bs, no _abk): never droppable
    saved_bs, saved_abk = eng._bs, eng._abk
    eng._bs, eng._abk = None, {}
    assert not eng._droppable_spec_graphs(new)
    eng._bs, eng._abk = saved_bs, saved_abk

    # Tight admission drops _bs + _abk once, preserves pool._ag, disarms ONLY inactive sid 2 (never active sid 1!)
    assert not eng._vram_admits(new)                                    # still short -> holds
    assert eng._bs is None and not eng._abk[2]["vg"] and eng._abk[2]["bd"] is None
    assert eng.pool._ag == {2: "plain_arena_graph"}                     # plain arena graph UNTOUCHED!
    assert disarmed == [2]                                              # active lane 1 NOT disarmed!
    assert eng.stats.get("admit_vram_drop_spec") == 1

    # Simulate active lanes recapturing spec graphs on the next tick while `new` is STILL held at queue head:
    # _spec_drop_key prevents per-tick capture/drop thrash!
    eng._bs = {"sids": (1,)}
    eng._abk = {2: {"vg": {(4, None): "recaptured_vg"}, "bd": "recaptured_bd", "bp": None, "lh": {}}}
    assert not eng._droppable_spec_graphs(new)
    assert not eng._vram_admits(new)
    assert eng._bs is not None and eng._abk[2]["vg"]                    # NOT dropped again on held tick!
    assert eng.stats.get("admit_vram_drop_spec") == 1

    # Once active set changes (e.g. a lane finishes / _spec_drop_key cleared), drop_spec can fire again if needed to admit
    eng._spec_drop_key = None
    orig_reclaim = eng._reclaim_dead
    monkeypatch.setattr(eng, "_reclaim_dead", lambda: (orig_reclaim(), free.__setitem__("b", free["b"] + 2 * GIB)))
    assert eng._vram_admits(new)
    assert eng._bs is None and eng.stats.get("admit_vram_drop_spec") == 2


def test_batch_engine_admit_flush_does_not_spin_on_held_ticks_and_no_double_gc_on_reset_solo(monkeypatch):
    """Findings 3 & 4: held queue ticks do not spin gc.collect()+empty_cache(); real _reset_session does not double-flush."""
    import gc
    _exact_kv_rows(monkeypatch)
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    eng.pool.sess = {eng.sid: {"ex": NS(state={})}, 7: {"ex": NS(state={"kv0": kv(1000)})}}
    eng.act = {7: NS(sid=7, dr=None, s=NS(ids=[0] * 1000, max_new=1000))}
    free, cached = {"b": 512 * MIB}, {"b": 4 * GIB}                     # phantom cached bridges shortfall
    gc_calls, ec_calls = [], []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: cached["b"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: ec_calls.append(1))
    monkeypatch.setattr(gc, "collect", lambda *a: (gc_calls.append(1), 0)[1])
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))

    new = NS(ids=[0] * 2000, max_new=1000)
    # Tick 1: flushes once to verify phantom cached, holds
    assert not eng._vram_admits(new)
    assert len(gc_calls) == 1 and len(ec_calls) == 1
    # Ticks 2..6 while held with nothing freed/changed: ZERO additional gc.collect() / empty_cache()!
    for _ in range(5):
        assert not eng._vram_admits(new)
    assert len(gc_calls) == 1 and len(ec_calls) == 1
    # Backfill probe (_no_evict=True): ZERO flush even after new dead objects!
    eng._mark_dead()
    eng._no_evict = True
    try:
        assert not eng._vram_admits(new)
    finally:
        eng._no_evict = False
    assert len(gc_calls) == 1 and len(ec_calls) == 1

    # Real _reset_session via solo_over: gc.collect() and empty_cache() run ONCE (no double flush after reset_solo!)
    gc_calls.clear()
    ec_calls.clear()
    cached["b"] = 0
    free["b"] = GIB + 1000 * row
    eng.pool.sess[eng.sid] = {"ex": NS(state={"kv0": kv(512)})}
    eng.cur, eng.kept = None, []
    orig_close = eng.pool.close

    def close_and_free(sid):
        orig_close(sid)
        free["b"] += 2 * GIB

    monkeypatch.setattr(eng.pool, "close", close_and_free)
    assert eng._vram_admits(new)
    assert eng.stats.get("admit_vram_reset_solo") == 1
    assert len(gc_calls) == 1 and len(ec_calls) == 1                    # exactly 1 gc.collect + 1 empty_cache, NOT 2!
