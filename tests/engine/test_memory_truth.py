"""One definition of the growing KV stores, prefix clones sized to their prefix, a shared host park, anti head-of-line admission and recovery
from transient memory failures (CPU only, fake sizes)."""
import collections
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine import ctx_plan as CP  # noqa: E402
from kyojin_core.engine import host_park as HP  # noqa: E402
from kyojin_core.engine import kv_budget  # noqa: E402
from kyojin_core.engine import runtime_iface as RI  # noqa: E402
from kyojin_core.engine import scheduler as S  # noqa: E402
from kyojin_core.engine.graph_decode_ops import OOM_RETRY_USES, Programs  # noqa: E402
from kyojin_core.graph.mla_state import cap_bucket, window_store_rows  # noqa: E402
from kyojin_core.server import batch_vram as BV  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

H, D = 2, 8


def _latent(rows, n, **extra):
    k = torch.zeros(rows, 16, dtype=torch.float16)
    k[:n] = torch.arange(n, dtype=torch.float32).remainder(97).half()[:, None]
    return {"k": k, "n": n, "max_ctx": 1 << 19, "_latent": 1, **extra}


def _stores(rows):
    return {
        "latent": _latent(rows, 0),
        "gqa": {"kk": torch.zeros(H, rows, D), "vv": torch.zeros(H, rows, D), "n": 0, "max_ctx": 1 << 19},
        "tq": {"_tqfmt": (6, 6, 4, 8, 88), "tq_kw": torch.zeros(1, H, rows, 6, dtype=torch.int32), "tq_vw": torch.zeros(1, H, rows, 6, dtype=torch.int32),
               "tq_ks": torch.zeros(1, H, rows), "tq_vs": torch.zeros(1, H, rows), "tq_sk": torch.zeros(1, H, 4, D), "n": 0},
    }


@pytest.mark.parametrize("name", ["latent", "gqa", "tq"])
def test_bytes_per_position_do_not_depend_on_the_capacity(name):
    small, big = _stores(8192)[name], _stores(200_000)[name]
    per = SI.store_rows(small)[0]
    assert per > 0 and SI.store_rows(big)[0] == pytest.approx(per)
    assert SI.store_rows(small)[1] == 8192 and SI.store_rows(big)[1] == 200_000
    assert SI.state_growth_bytes({name: small}, 200_000) == pytest.approx(per * (200_000 - 8192), abs=1)
    assert SI.state_growth_bytes({name: big}, 200_000) == 0
    sess = {"ex": SimpleNamespace(state={name: small})}
    got, cap, _ = BV.session_kv_rows(sess)
    assert got == pytest.approx(per) and cap == 8192
    assert RI.kv_row_bytes({name: small}) == pytest.approx(per) and RI.kv_rows_held({name: small}) == 8192
    assert BV.lane_growth_bytes(sess, 200_000) == SI.state_growth_bytes({name: small}, 200_000)


def test_a_pooled_index_grows_by_its_ratio():
    st = {"gt_buf": torch.zeros(32, 4), "ik_buf": torch.zeros(32, 4), "pk": torch.zeros(256, 4), "_gend": torch.zeros(256, dtype=torch.int64), "n": 0}
    per, have, bound, _ = SI.store_rows(st)
    assert per == pytest.approx((4 * 4 + 8) / 32) and have == 256 * 32 and bound is None


def test_a_windowed_latent_store_stops_at_its_bound():
    st = _latent(1024, 0, _swin=512, _base=0)
    lim = window_store_rows(512)
    assert SI.state_growth_bytes({"w": st}, lim) == SI.state_growth_bytes({"w": st}, 200_000) == 32 * (lim - 1024)
    assert RI.kv_row_bytes({"w": st}) == 0


def test_spec_fit_counts_kv_growth_for_every_family(monkeypatch):
    from kyojin_core.backends import caps
    from kyojin_core.spec import batch_spec as BS
    monkeypatch.setattr(caps, "current", lambda: SimpleNamespace(accel=True))
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    ex = SimpleNamespace(state={"kv": _stores(8192)["gqa"]})
    per = SI.store_rows(ex.state["kv"])[0]
    graph = SimpleNamespace(config={})                                # no hybrid layer types
    need = per * (100_000 + 4 + 2 - 8192)
    monkeypatch.setattr(BS, "alloc_free_bytes", lambda: int(need + 0.75 * BS.GIB) - 1024)
    assert not BS.spec_fits_delta(graph, [(ex, 100_000)], 3)
    monkeypatch.setattr(BS, "alloc_free_bytes", lambda: int(need + 0.75 * BS.GIB) + 1024)
    assert BS.spec_fits_delta(graph, [(ex, 100_000)], 3)


def test_the_plan_bounds_windowed_latent_stores_by_their_window():
    st = {"kv0": {"kind": "kv", "kv_lora": 512, "rope_dim": 64, "window": 512}, "kv1": {"kind": "kv", "kv_lora": 512, "rope_dim": 64}}
    row, lim = 576 * 2, window_store_rows(512)
    c = CP.state_cost(st, {}, window_ctx=200_000)
    assert c.per_token == row and c.fixed == row * lim
    p = CP.plan(st, {"model_max_length": 200_000}, row * (200_000 + lim))
    assert p.ctx == 200_000 and p.limit == "declared"
    room = row * (50_000 + lim)
    p = CP.plan(st, {"model_max_length": 200_000}, room)
    assert p.ctx == 50_000 // CP.ALIGN * CP.ALIGN and p.per_token * p.ctx + p.fixed <= room
    assert CP.lane_bytes(st, {}, 100_000, 0, fmt=lambda: "fp16", overhead=0) == row * (100_000 + lim)


DONOR, N = 262_144, 3000


@pytest.mark.parametrize("q8", [False, True])
def test_a_latent_clone_takes_the_prefix_not_the_donor(q8):
    src = _latent(DONOR, N + 50)
    if q8:
        src.update(k=src["k"].to(torch.int8), ks=torch.full((DONOR, 3), 2.0, dtype=torch.float16), _q8=(12, 4))
    dst = {}
    assert SI.clone_prefix({"a": src}, {"a": dst}, N, src_pos=N + 50)
    assert dst["n"] == N and dst["k"].shape[0] == cap_bucket(N + 1) and torch.equal(dst["k"][:N], src["k"][:N])
    if q8:
        assert dst["ks"].shape[0] == cap_bucket(N + 1) and bool((dst["ks"][:N] == 2).all()) and bool((dst["ks"][N:] == 1).all())


def test_packed_and_tq_clones_take_the_prefix_in_whole_pages():
    packed = {"kk": torch.zeros(1, DONOR, 6, dtype=torch.int32), "vv": torch.zeros(1, DONOR, 6, dtype=torch.int32), "sk": torch.zeros(1, DONOR, 1),
              "sv": torch.zeros(1, DONOR, 1), "_kvx": ("sk", "sv"), "_kvpage": 256, "_kvfmt": (6, 6), "n": N + 50}
    packed["kk"][0, :N] = 7
    tq = dict(_stores(DONOR)["tq"], n=N + 50, tq_hi=N + 50)
    tq["tq_kw"][0, :, :N] = 5
    a, b = {}, {}
    assert SI.clone_prefix({"a": packed, "b": tq}, {"a": a, "b": b}, N, src_pos=N + 50)
    assert [a[k].shape[1] for k in ("kk", "vv", "sk", "sv")] == [3072] * 4 and bool((a["kk"][0, :N] == 7).all())
    assert [b[k].shape[2] for k in ("tq_kw", "tq_vw", "tq_ks", "tq_vs")] == [3072] * 4 and bool((b["tq_kw"][0, :, :N] == 5).all())
    assert b["tq_sk"].shape == tq["tq_sk"].shape and a["n"] == b["n"] == N


def test_a_windowed_latent_clone_is_kept_whole():
    src = _latent(4096, N, _swin=512, _base=0, base=torch.zeros(1, dtype=torch.int32))
    dst = {}
    assert SI.clone_prefix({"a": src}, {"a": dst}, N, src_pos=N)
    assert dst["k"].shape[0] == 4096


def _sess(n, ids=None, rows=8192):
    ids = list(range(n)) if ids is None else ids
    state = {"kv0": _latent(rows, n)}
    return {"ex": SimpleNamespace(state=state, rope_delta=0), "psnap": (ids, {"kv0": ("n", n)}), "pos": n}


def _park():
    return HP.HostPark(log=lambda *_: None, free=lambda: 1 << 30)


def test_a_latent_store_parks_only_the_rows_it_gained(monkeypatch):
    read = []
    real = HP._to_device
    monkeypatch.setattr(HP, "_to_device", lambda x, dev: (read.append(x.shape[0]), real(x, dev))[1])
    park = _park()
    a = _sess(1000)
    assert park.save(a, list(range(1000)), [], keep=4, least=4)
    buf = park.held[0][4]["kv0", "k"]
    read.clear()
    a["ex"].state["kv0"] = _latent(8192, 1500)
    a.update(psnap=(list(range(1500)), {"kv0": ("n", 1500)}), pos=1500, park_rows=(park.held[0][0], park.held[0][4]))
    assert park.save(a, list(range(1500)), [], keep=4, least=4)
    assert read == [500] and park.held[0][4]["kv0", "k"] is buf


def test_every_client_of_a_parked_prefix_loads_it_and_a_diverged_one_cannot_overwrite_it():
    park = _park()
    assert park.save(_sess(1000), list(range(1000)), [], keep=4, least=4)
    want = park.held[0][4]["kv0", "k"][:1000].clone()
    for user in range(16):
        tree, _ = park.load(list(range(1000)) + [5000 + user], 1000)
        assert tree is not None
    assert len(park) == 1 and park.stats["taken"] == 16
    other = list(range(600)) + [7] * 300                               # restores the entry, diverges under its end, parks again
    b = _sess(900, other)
    b["ex"].state["kv0"]["k"][600:900] = 7
    b["park_rows"] = park.held[0][0], park.held[0][4]
    assert park.save(b, other, list(range(1001)), keep=4, least=4)
    assert len(park) == 2 and torch.equal(park.held[0][4]["kv0", "k"][:1000], want)


def test_the_extra_marks_go_before_any_parked_conversation_does():
    torch = pytest.importorskip("torch")
    seen = [(n, {"ring": ("ring", torch.zeros(1000))}) for n in (900, 700, 500, 300, 100)]     # 4000 B a mark
    park = HP.HostPark(log=lambda *a: None, free=lambda: 0)
    park.held = [(list(range(900)), list(seen), False, 20000, {})]
    assert park._thin(6000) == 8000 and [m for m, _ in park.held[0][1]] == [900, 700, 100] and park.held[0][3] == 12000
    assert park._thin(1) == 0                                                          # the two deepest and the lead stay


def test_a_latent_copy_survives_a_full_card(monkeypatch):
    real = HP._to_device

    def tight(x, dev):
        if x.shape[0] > HP.OOM_ROW_CHUNK:
            raise RuntimeError("CUDA out of memory")
        return real(x, dev)
    monkeypatch.setattr(HP, "_to_device", tight)
    park, a = _park(), _sess(3000)
    assert park.save(a, list(range(3000)), [], keep=4, least=4)
    assert torch.equal(park.held[0][4]["kv0", "k"][:3000], a["ex"].state["kv0"]["k"][:3000])


def test_an_evicted_park_keeps_every_mark_the_host_has_room_for(monkeypatch):
    seen = [(n, {"kv0": None}) for n in (900, 700, 500, 100)]
    monkeypatch.setattr(HP, "held_marks", lambda sess, ids, why=None: (list(seen), list(range(900)), False))
    park = _park()
    assert park.save({}, list(range(900)), [], keep=4, least=4)
    assert [m for m, _ in park.held[0][1]] == [900, 700, 500, 100]


class _Eng(S.EngineLifecycleMixin):
    nslots = 4

    def __init__(self, queued, fits):
        self.q, self.ctl, self.stats, self.fits, self.tried, self.busy = collections.deque(queued), (), {}, fits, [], True

    def _admit_gate(self):
        return 1, self.nslots, False

    def _busy(self):
        return self.busy

    def _admit_allow(self, s):
        self.tried.append((s, self._no_evict))
        return s in self.fits


def test_a_request_behind_a_held_head_goes_first_without_evicting():
    eng = _Eng(["big", "small", "small2"], {"small", "small2"})
    assert eng._next_request() == "small"
    assert eng.tried == [("big", False), ("small", True)] and list(eng.q) == ["big", "small2"] and not eng._no_evict


def test_a_held_head_is_passed_a_bounded_number_of_times(monkeypatch):
    names = [f"s{i}" for i in range(40)]
    eng = _Eng(["big", *names], set(names))
    got = [eng._next_request() for _ in range(20)]
    assert sum(g is not None for g in got) == S.HOL_BYPASS_PER_SLOT * eng.nslots and eng.q[0] == "big"
    eng = _Eng(["big", "s0"], {"s0"})
    t = [100.0]
    monkeypatch.setattr(S.time, "monotonic", lambda: t[0])
    eng._hol = ["big", 0, 100.0 - S.PF_AGE_HALF_S]
    assert eng._next_request() is None


def test_nothing_is_passed_on_an_idle_engine():
    eng = _Eng(["big", "small"], {"small"})
    eng.busy = False
    assert eng._next_request() is None


def _ops(kept, free, reclaim, evict=True):
    ops = kv_budget.NoRoom(free, 1)
    ops.kept, ops.spare, ops.evicted = lambda: len(kept), lambda: [], []
    ops.evict_one = lambda spare: bool(kept) and (ops.evicted.append(kept.pop()) or True)
    ops.drop_kept = lambda: (ops.evicted.extend(kept), kept.clear())
    ops.reclaimable, ops.evict = lambda: reclaim, evict
    return ops


def test_no_kept_session_is_evicted_for_a_head_that_still_would_not_fit():
    ops = _ops(["a", "b"], free=100, reclaim=50)
    assert not kv_budget.admit_ladder(500, 500, 500, 0, 0, 0, ops) and not ops.evicted
    ops = _ops(["a", "b"], free=100, reclaim=500)
    kv_budget.admit_ladder(500, 500, 500, 0, 0, 0, ops)
    assert ops.evicted
    ops = _ops(["a"], free=100, reclaim=500, evict=False)
    assert not kv_budget.admit_ladder(500, 500, 500, 0, 0, 0, ops) and not ops.evicted
    assert kv_budget.admit_ladder(50, 50, 50, 0, 0, 0, ops)


def _build_until(progs, key, exc, calls):
    def build():
        calls.append("build")
        if exc:
            raise exc.pop(0)
        return "entry", "out"
    return progs.call(key, run=lambda e: "run", build=build, eager=lambda warm: "eager", msg="{exc_type} {exc_msg}")


def test_a_capture_that_ran_out_of_memory_is_tried_again():
    progs, exc, calls = Programs({}, {}, set()), [RuntimeError("CUDA out of memory")], []
    assert _build_until(progs, "k", exc, calls) == ("eager", False)
    for _ in range(OOM_RETRY_USES):
        assert _build_until(progs, "k", exc, calls) == ("eager", False)
    assert calls == ["build"] and not progs.pinned
    assert _build_until(progs, "k", exc, calls) == ("out", True)


def test_a_capture_that_failed_otherwise_stays_eager():
    progs, exc, calls = Programs({}, {}, set()), [RuntimeError("op not permitted")], []
    for _ in range(3 * OOM_RETRY_USES):
        _build_until(progs, "k", exc, calls)
    assert calls == ["build"] and progs.pinned == {"k"}


def test_only_a_transient_arena_refusal_is_asked_again(monkeypatch):
    from kyojin_core.server import batch_engine as BE
    free, now = [(0, 0)], [0.0]
    monkeypatch.setattr(BV, "device_free", lambda: free[0])
    monkeypatch.setattr(BE.time, "monotonic", lambda: now[0])
    eng = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    ar = SimpleNamespace(off_why="needs 3 GiB", off_transient=True)
    eng.pool = SimpleNamespace(arena_plain_off=True)
    eng.pool.__dict__["_arena"] = ar
    eng._abad, eng._abad_retry = "needs 3 GiB", (30.0, 0)
    assert eng._arena_refused()
    free[0] = (BV.VRAM_ROW_MARGIN_BYTES, 0)                            # memory came back
    assert not eng._arena_refused() and ar.off_why is None and eng.pool.arena_plain_off is False
    eng._abad, eng._abad_retry = "needs 3 GiB", (30.0, free[0][0])
    now[0] = 31.0                                                      # or the wait is over
    assert not eng._arena_refused()
    eng._abad, eng._abad_retry = "drafter without an arena draft graph", None
    now[0] = 1e9
    assert eng._arena_refused()


def test_a_kda_rewind_never_wipes_from_a_snapshot_without_its_keys():
    st = {"hist": torch.ones(4), "S": torch.ones(4)}
    assert SI.KdaRecurrent().rewind(st, {}, 0) is False
    assert bool(st["hist"].all()) and bool(st["S"].all())


def test_an_image_piece_runs_after_the_decoding_rows():
    from kyojin_core.graph.sessions import SessionPool
    order = []
    pool = SimpleNamespace(sess={1: {"pos": 0}, 2: {"pos": 0}}, max_ctx=100, _image_rows=lambda sid, n: sid == 1,
                           prefill=lambda sid, ids, chunk=None: order.append("image") or "img")
    pool.step_mixed = lambda items: order.append("decode") or {2: "dec"}
    out = SessionPool.step_mixed(pool, [(1, [0, 1], True), (2, [3], True)])
    assert order == ["decode", "image"] and out == {1: "img", 2: "dec"}


def test_a_failed_capture_reports_whether_memory_was_the_cause():
    from kyojin_core.engine.graph_decode_ops import Unwound
    for oom, pinned in ((True, set()), (False, {"k"})):
        progs = Programs({}, {}, set())
        assert _build_until(progs, "k", [Unwound("k", oom)], []) == ("eager", False) and progs.pinned == pinned


def test_a_clean_completion_under_load_takes_the_oom_margin_back(monkeypatch):
    from kyojin_core.server import batch_engine as BE
    base = next(c for c in BE.BatchGraphEngine.__mro__[1:] if "_finish" in c.__dict__)
    monkeypatch.setattr(base, "_finish", lambda self, s, reason, extra=None: None)
    eng = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    eng.q, eng.pool = collections.deque(["next"]), SimpleNamespace(sess={})
    req = SimpleNamespace(admit_sid=None, vl=None)
    for reason, left in (("memory", 2), ("error", 2), ("length", 1), ("stop", 0), ("stop", 0)):
        eng._oom_extra = eng.__dict__.get("_oom_extra", 2 * BE.OOM_EXTRA)
        eng._finish(req, reason)
        assert eng._oom_extra == left * BE.OOM_EXTRA


def test_the_fork_point_window_follows_the_slot_count():
    from kyojin_core.server import engine as E
    for slots, want in ((1, E.FORK_RECENT), (16, 16 * E.FORK_RECENT_PER_SLOT)):
        eng = SimpleNamespace(nslots=slots, fork_cuts=True, _recent=collections.deque(maxlen=E.FORK_RECENT))
        E.Engine._fork_cut(eng, [1, 2, 3], ())
        assert eng._recent.maxlen == want


def test_a_packed_store_with_an_exact_window_still_grows():
    st = {"kk": torch.zeros(1, 512, 6, dtype=torch.int32), "vv": torch.zeros(1, 512, 6, dtype=torch.int32), "_kvwin": object(), "n": 0}
    assert RI.kv_row_bytes({"a": st}) == 48 and RI.kv_rows_held({"a": st}) == 512
    assert RI.kv_row_bytes({"a": dict(st, _ring=1024)}) == 0                  # an SWA ring is bounded


def test_rows_held_are_those_of_the_kv_not_of_a_pool():
    pool = {"gt_buf": torch.zeros(32, 4), "ik_buf": torch.zeros(32, 4), "pk": torch.zeros(1024, 4), "_gend": torch.zeros(1024, dtype=torch.int64), "n": 0}
    assert RI.kv_rows_held({"kv": _stores(8192)["gqa"], "pool": pool}) == 8192


def test_a_dip_in_free_memory_pauses_drafting_and_keeps_the_drafters():
    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    lost, disarmed = [], []
    host = SimpleNamespace(_bs_no_fit=None, _round_from=lambda dec: 0.0, _past_spec_bound=lambda dec, m: False, _bs_gates={"adapt": None},
                           _draft_rows_reclaimed=lambda new, want: 0, _draft_rows_free=lambda capture: 0, _free_spec_graphs=lambda: None,
                           _reclaim_dead=lambda: None, _bs=None, stats=collections.Counter(), pool=SimpleNamespace(be=None),
                           _drafter_lost=lost.append, _disarm=disarmed.append)
    store = TorchLaneStore.__new__(TorchLaneStore)
    store.host = host
    dec = [SimpleNamespace(sid=s, dr=SimpleNamespace(depth=3)) for s in (1, 2)]
    assert store.spec_plan(dec) is None
    assert not lost and disarmed == [1, 2] and host.stats["batch_spec_vram_plain"] == 1


@pytest.mark.parametrize("rows, evicts", [(4096, True), (16, False)])
def test_admission_sizes_the_kept_sessions_before_it_evicts_one(monkeypatch, rows, evicts):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=65536, slots=4, log=lambda *a: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))
    kv = lambda n: {"kv": {"kk": torch.zeros(2, n, 64), "vv": torch.zeros(2, n, 64), "n": 0}}
    eng.pool.sess = {1: {"ex": SimpleNamespace(state=kv(1024)), "pos": 512}, 2: {"ex": SimpleNamespace(state=kv(rows)), "pos": rows}}
    eng.act = {1: SimpleNamespace(sid=1, dr=None, s=SimpleNamespace(ids=[0] * 100, max_new=100))}
    eng.kept = [[2, list(range(rows))]]
    row = 2 * 2 * 64 * 4
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: ((1 << 30) + 1024 * row, 24 << 30))    # room for 1024 rows beside the margin
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    dropped = []
    eng._evict_victim = lambda spare=(): False
    eng._drop_kept = lambda: (dropped.append(1), eng.kept.clear())
    eng._vram_admits(SimpleNamespace(ids=[0] * 3000, max_new=1000))                                     # needs 4000 rows
    assert bool(dropped) is evicts and not eng.stats.get("admit_vram_error")


def test_an_arena_refusal_is_classified_by_its_cause(monkeypatch):
    from tests.graph import test_arena_head_refusal as A
    eng, pool, dec = A._fake(monkeypatch, 0.05)                        # no room for the head KV arena
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None and eng._abad_retry is not None
    eng, pool, dec = A._fake(monkeypatch, 8.0)
    for sl in dec:
        sl.dr = type("Own", (), {"batch_draft": object})()
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None and eng.__dict__.get("_abad_retry") is None
