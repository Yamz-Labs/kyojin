"""(ii) no silent eager engine: a graph warm-up that runs out of memory at the requested context finds the largest context that warms; an
explicit -c that does not fit is refused (naming the -c that does), a defaulted -c is clamped (one log line), any other failed warm-up is
refused. CPU: a fake allocator = a warm-up that OOMs above a context budget."""
import pytest

from kyojin_core.server import fit


def _oom():
    torch = pytest.importorskip("torch")
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 82.00 MiB")


class Budget:
    """attempt(n) 'allocates' a KV for n rows: OOM above `limit`"""

    def __init__(self, limit):
        self.limit, self.tried, self.warm = limit, [], None

    def __call__(self, n):
        self.tried.append(n)
        if n > self.limit:
            self.warm = None
            raise _oom()
        self.warm = n


@pytest.mark.parametrize("limit,ctx,want", [(20000, 36864, 19456), (16384, 36864, 16384), (36000, 36864, 35840), (1024, 36864, 1024),
                                            (500, 36864, None), (8191, 8192, 7168)])
def test_fit_ctx_finds_the_largest_context_that_warms_and_stays_warmed_there(limit, ctx, want):
    b = Budget(limit)
    assert fit.fit_ctx(b, ctx) == want
    assert b.warm == want                                               # the engine is left warmed at the answer, not at the last try
    assert len(b.tried) <= 8                                            # a binary search (start-up cost), not a scan


def test_fit_ctx_lets_a_non_oom_error_through():
    def bad(n):
        raise ValueError("a real bug")
    with pytest.raises(ValueError):
        fit.fit_ctx(bad, 36864)


def test_need_gb_is_linear_in_ctx():
    pts = [(1024, 18 * fit.GB), (17408, 22 * fit.GB)]
    assert fit.need_gb(pts, 33792) == pytest.approx(26.0)
    assert fit.need_gb(pts[:1], 33792) is None


REP = {"ctx": 36864, "oom": True, "error": "OutOfMemoryError: CUDA out of memory", "fit": 19456, "need_gb": 26.3, "free_gb": 5.1}


def test_explicit_ctx_that_does_not_fit_is_refused_with_the_ctx_that_does():
    serve, msg = fit.startup_decision(REP, explicit=True)
    assert not serve and msg == "-c 36864 does not fit this device (needs ~26.3 GB, 5.1 GB free after load); use -c <= 19456"


def test_default_ctx_that_does_not_fit_is_clamped_with_one_line():
    serve, msg = fit.startup_decision(REP, explicit=False)
    assert serve and "clamped to ctx 19456" in msg


@pytest.mark.parametrize("rep", [{**REP, "fit": None}, {**REP, "oom": False, "error": "RuntimeError: capture failed", "fit": None}])
def test_any_other_failed_warmup_is_refused(rep):
    for explicit in (True, False):
        serve, msg = fit.startup_decision(rep, explicit=explicit)
        assert not serve and "refusing to serve without the graph decoder" in msg


def test_a_warmed_engine_serves():
    assert fit.startup_decision(None, explicit=True) == (True, None)


# ------------------------------------------------------------------ the engine side: BatchGraphEngine._warm with the toy pool

@pytest.fixture
def toy_engine(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_graph_engine import ToyPool
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    from kyojin_core.server import fit as _fit
    monkeypatch.setattr(_fit, "reserve_bytes", lambda: 0.0)            # the prefill reserve has its own test

    def build(limit, ctx=36864):
        class BudgetEngine(BatchGraphEngine):
            warms = []

            def warmup(self):
                self.warms.append(self.pool.max_ctx)
                if self.pool.max_ctx > limit:
                    raise _oom()
                super().warmup()
        pool = ToyPool()
        pool.max_ctx = ctx
        return BudgetEngine(pool, slots=1, ctx=ctx, log=lambda *a: None, warm_ids=[5, 6, 7])
    return build


def test_engine_warm_oom_searches_and_ends_warmed_at_the_fit(toy_engine):
    eng = toy_engine(16384)
    eng._warm()
    rep = eng.warm_report
    assert rep["oom"] and rep["ctx"] == 36864 and rep["fit"] == 16384
    assert eng.ctx == eng.pool.max_ctx == 16384 and eng.warms[-1] == 16384
    assert eng.sid in eng.pool.sess                                     # a live session to serve with
    assert rep["tries"] == len(eng.warms) - 1 and rep["search_s"] >= 0  # every warm-up after the failed one is counted
    serve, msg = fit.startup_decision(rep, explicit=False)
    assert serve and f"fit search: {rep['tries']} warm-ups" in msg


def test_engine_fit_attempts_start_from_a_fresh_session(toy_engine):
    eng = toy_engine(16384)
    opened = []
    orig = eng.pool.open
    eng.pool.open = lambda: opened.append(1) or orig()
    eng._warm()
    assert len(opened) >= eng.warm_report["tries"]                      # a reset (new session) before every try, not only after a failed one


def test_engine_warm_ok_has_no_report(toy_engine):
    eng = toy_engine(65536)
    eng._warm()
    assert eng.warm_report is None and eng.ctx == 36864 and eng.warms == [36864]


@pytest.fixture
def toy_engine_hooks(monkeypatch):
    """like toy_engine, with a hook(n, nth_try_at_n) that may raise before the budget check"""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_graph_engine import ToyPool
    monkeypatch.setenv("KYOJIN_SPEC", "0")

    def build(limit, hook, ctx=36864):
        class HookEngine(BatchGraphEngine):
            warms = []

            def warmup(self):
                n = self.pool.max_ctx
                self.warms.append(n)
                hook(n, self.warms.count(n))
                if n > limit:
                    raise _oom()
                super().warmup()
        pool = ToyPool()
        pool.max_ctx = ctx
        return HookEngine(pool, slots=1, ctx=ctx, log=lambda *a: None, warm_ids=[5, 6, 7])
    return build


# a fit search is ~10 warm-ups, each a reset (gc.collect + empty_cache): sub-second alone, but gc scales with the heap a full-suite run
# has built up (ROCm): the bound only catches a real hang
START_S = 120


def _raise_at(n0, k0=1):
    def hook(n, k):
        if n == n0 and k == k0:
            raise RuntimeError("capture assert")
    return hook


def test_a_non_oom_error_inside_the_search_is_refused_not_a_dead_thread(toy_engine_hooks):
    eng = toy_engine_hooks(1500, _raise_at(2048))                       # 1024 warms, the search reaches 2048 and that try crashes
    eng.start()
    assert eng.ready.wait(START_S)                                            # never a start-up hang
    rep = eng.warm_report
    assert rep["fit"] is None and not rep["oom"] and "fit search failed: RuntimeError: capture assert" in rep["error"]
    serve, msg = fit.startup_decision(rep, explicit=False)
    assert not serve and "refusing to serve without the graph decoder" in msg
    eng.stop()


def test_a_failed_final_rewarm_is_refused(toy_engine_hooks):
    eng = toy_engine_hooks(16384, _raise_at(16384, 2))                  # 16384 warms in the search, the re-warm at the fit crashes
    eng.start()
    assert eng.ready.wait(START_S)
    assert eng.warm_report["fit"] is None and "fit search failed" in eng.warm_report["error"]
    eng.stop()


def test_run_sets_ready_even_if_the_warm_up_crashes_unexpectedly(toy_engine, monkeypatch):
    eng = toy_engine(65536)

    def boom():
        raise RuntimeError("bug in _warm")
    monkeypatch.setattr(eng, "_warm", boom)
    eng.start()
    assert eng.ready.wait(START_S) and "bug in _warm" in eng.warm_report["error"]
    assert not fit.startup_decision(eng.warm_report, explicit=True)[0]
    eng.stop()


def test_the_failed_warm_up_memory_is_released_before_the_search(toy_engine_hooks):
    """the first OOM's traceback must not be kept: its frames hold what the failed reserve allocated (on a GPU: the KV / graphs, so even
    ctx 1024 would not fit). Here a blob allocated inside the failing warm-up must be gone when the search's first try runs."""
    import gc
    import weakref
    refs, seen = [], []

    class Blob:
        pass

    def hook(n, k):
        if refs:
            gc.collect()
            seen.append(refs[0]() is None)
        if n == 36864:
            blob = Blob()                                               # noqa: F841  (a local of the failing frame, like the KV of reserve())
            refs.append(weakref.ref(blob))
            raise _oom()
    eng = toy_engine_hooks(16384, hook)
    eng._warm()
    assert eng.warm_report["fit"] == 16384 and seen and all(seen)


def test_kv_state_readers():
    torch = pytest.importorskip("torch")
    from kyojin_core.server.fit import kv_row_bytes, kv_rows_held
    st = {"L0": {"kk": torch.zeros(4, 10, 128, dtype=torch.float16), "vv": torch.zeros(4, 10, 128, dtype=torch.float16)},
          "L1": {"kk": torch.zeros(4, 10, 128, dtype=torch.float16), "vv": torch.zeros(4, 10, 128, dtype=torch.float16)},
          "gdn": {"S": torch.zeros(8, 64, 64)}}                          # fixed-size state: not per token
    assert kv_row_bytes(st) == 2 * 2 * 4 * 128 * 2                          # 2 layers x (K + V) x 4 heads x 128 x fp16
    assert kv_row_bytes({"gdn": {"S": torch.zeros(4)}}) == 0 and kv_rows_held(st) == 10


class KVDevice:
    """a device whose free memory after warm-up shrinks with the context (graph pools sized by ctx) and whose KV grows per request: the
    (room, growing per token) the engine hands to ctx_plan.after_load"""

    def __init__(self, free0, per_ctx, per_row):
        self.free0, self.per_ctx, self.per_row = free0, per_ctx, per_row

    def room(self, n, startup=True):
        from kyojin_core.server.fit import GB
        return self.free0 - self.per_ctx * n + self.per_row * 256 - (GB if startup else 0)

    def inputs(self, eng, startup):
        return self.room(eng.pool.max_ctx, startup), self.per_row


def _kv_engine(toy_engine, monkeypatch, dev, ctx):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    eng = toy_engine(10 ** 9, ctx)                                          # the graph warm-up itself always fits: only the context plan decides
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_plan_inputs", lambda self, startup: dev.inputs(self, startup))
    return eng


class LoadHeldDevice(KVDevice):
    """the session opened at load holds memory a fresh session does not (measured on q35: 0.3 GiB less free at the first start-up reading than in a
    fit-search try holding the same KV rows), released by _reset_session"""

    def __init__(self, *a, held):
        super().__init__(*a)
        self.held, self.first = held, {}

    def inputs(self, eng, startup):
        first = self.first.setdefault(id(eng), eng.sid)
        room, grow = super().inputs(eng, startup)
        return room - (self.held if eng.sid == first else 0), grow


def test_the_fitted_context_is_a_fixed_point_of_a_fresh_start(toy_engine, monkeypatch):
    """the context the fit search answers is accepted by a fresh start at it (-c <fit> is served, not refused with 'use -c <= fit - 1024')"""
    dev = LoadHeldDevice(3 * fit.GB, 8 * 1024, 20 * 1024, held=int(0.3 * fit.GB))
    eng = _kv_engine(toy_engine, monkeypatch, dev, 89088)
    eng._warm()
    fit_n = eng.warm_report["fit"]
    assert fit_n and fit_n < 89088
    fresh = _kv_engine(toy_engine, monkeypatch, dev, fit_n)
    fresh._warm()
    assert fresh.warm_report is None and fresh.ctx == fresh.pool.max_ctx == fit_n and fresh.ctx_plan["ctx"] == fit_n


def test_startup_fit_clamps_to_the_context_one_request_can_reach(toy_engine, monkeypatch):
    from kyojin_core.engine import ctx_plan as CP
    dev = KVDevice(free0=3 * fit.GB, per_ctx=8 * 1024, per_row=20 * 1024)  # q35-like: 20 KiB per token, pools grow with ctx
    eng = _kv_engine(toy_engine, monkeypatch, dev, 89088)
    eng._warm()
    rep = eng.warm_report
    fit_n = rep["fit"]
    assert rep["oom"] and rep["ctx"] == 89088 and fit_n and fit_n < 89088
    assert dev.per_row * fit_n <= dev.room(fit_n)                          # ctx_plan.after_load: a full prompt's KV at the fit fits its room
    assert dev.per_row * (fit_n + 1024) > dev.room(fit_n + 1024)           # and the next step does not (the largest)
    assert CP.after_load(fit_n, dev.room(fit_n), dev.per_row, 0, explicit=True)[2] != "explicit-over"
    assert eng.ctx == eng.pool.max_ctx == fit_n and eng.ctx_plan["ctx"] == fit_n
    serve, msg = fit.startup_decision(rep, explicit=True)
    assert not serve and f"use -c <= {fit_n}" in msg
    serve, msg = fit.startup_decision(rep, explicit=False)
    assert serve and f"clamped to ctx {fit_n}" in msg


def test_startup_fit_keeps_a_context_the_kv_reaches(toy_engine, monkeypatch):
    dev = KVDevice(free0=10 * fit.GB, per_ctx=0, per_row=4 * 1024)
    eng = _kv_engine(toy_engine, monkeypatch, dev, 262144)
    eng._warm()
    assert eng.warm_report is None and eng.ctx == 262144


def test_request_admission_uses_the_same_rule(toy_engine, monkeypatch):
    from kyojin_core.server.api import PromptTooLong
    from kyojin_core.server.app import App
    dev = KVDevice(free0=3 * fit.GB, per_ctx=0, per_row=1024 * 1024)        # 1 MiB per token: 3 GiB free + 256 rows held - 1 GiB admission margin
    eng = _kv_engine(toy_engine, monkeypatch, dev, 4096)
    app = App(eng, None, None, "m")
    app.admit(2200)                                                         # fits with the admission margin: admitted
    with pytest.raises(PromptTooLong, match="device memory"):
        app.admit(2400)
    assert app.mem_refused == 1


def test_plan_inputs_count_the_rows_already_held(toy_engine, monkeypatch):
    """the CUDA readings -> ctx_plan inputs: room = capacity - allocated + the rows the session holds (a store sized at start-up holds the
    whole context: q27 262144 rows of 18 KiB already allocated must not be counted twice); the start-up side keeps the reserve"""
    import types

    import torch
    from kyojin_core.server import batch_engine as BE
    G = fit.GB
    eng = toy_engine(10 ** 9, 262144)
    st = {"L0": {"kk": torch.zeros(2, 300, 64, dtype=torch.float16), "vv": torch.zeros(2, 300, 64, dtype=torch.float16)}}
    kv = 2 * 2 * 64 * 2
    eng.pool.sess[eng.sid] = {"ex": types.SimpleNamespace(state=st)}
    monkeypatch.setattr(fit, "reserve_bytes", lambda: float(fit.GB))
    monkeypatch.setattr(eng, "_unified", lambda: False)
    monkeypatch.setattr(BE._caps, "current", lambda t: types.SimpleNamespace(accel=True))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (2 * G, 24 * G))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 21 * G)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 20 * G)
    room, grow = eng._plan_inputs(True)
    assert grow == kv and room == pytest.approx(3 * G + kv * 300 - G)
    room, grow = eng._plan_inputs(False)                                  # a request: no reserve
    assert room == pytest.approx(3 * G + kv * 300)
    assert eng._ctx_over(4096, True) is None and eng.ctx_plan == {"ctx": 4096, "limit": "fits", "room_gb": round((2 * G + kv * 300) / G, 2),
                                                                   "growth_kib_per_token": 0.5}
    assert "out of memory for the context" in eng._ctx_over(8 * 2 ** 20, True)


def test_kv_fits_before_the_states_take_the_lazy_weights(monkeypatch):
    """the torch pre-allocation fit: room = free - device-bound pack bytes not yet allocated - reserve; fp16 MLA latent 1152 B/token/layer"""
    from kyojin_core.server import fit
    from kyojin_core.weights import residency
    GiB = 2 ** 30
    st = {f"kv{i}": {"kind": "kv", "kv_lora": 512, "rope_dim": 64} for i in range(10)}     # 11520 B/token fp16, 5940 q8
    monkeypatch.setattr(residency, "PACK_DEVICE_BYTES", 40 * GiB, raising=False)
    f = fit.kv_fits(st, {}, 1_000_000, 4, free=100 * GiB, log=lambda m: None)            # room 59 GiB: fp16 4 x 10.7 = 42.9 GiB fits
    assert f("fp16") is True
    f = fit.kv_fits(st, {}, 2_000_000, 4, free=100 * GiB, log=lambda m: None)            # fp16 85.8 GiB no, q8 44.3 GiB yes
    assert f("fp16") is False and f("q8") is True
    monkeypatch.setattr(residency, "PACK_DEVICE_BYTES", 80 * GiB, raising=False)         # the weights still to come shrink the room
    assert fit.kv_fits(st, {}, 1_000_000, 4, free=100 * GiB, log=lambda m: None)("fp16") is False
    monkeypatch.setattr("kyojin_core.server.slots.free_bytes", lambda device=None: None)
    assert fit.kv_fits(st, {}, 1_000_000, 4, log=lambda m: None)("fp16") is None           # free memory unknown: no verdict (fp16 kept)


def test_the_copies_reserve_only_a_kv_plan_the_device_can_hold_in_its_served_format(monkeypatch):
    from kyojin_core.graph import block_exp as BX
    from kyojin_core.server import fit
    GiB = 2 ** 30
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    st = {f"kv{i}": {"kind": "kv", "kv_lora": 512, "rope_dim": 64} for i in range(12)}
    quiet = dict(free=100 * GiB, log=lambda m: None)                                  # room 99 GiB
    q8 = fit.plan_copies(st, {}, 2_000_000, 4, "q8", **quiet)                         # q8 fits where fp16 (103 GiB) does not
    assert q8 == BX.KV_PLANNED == 4 * 2_000_000 * 12 * 594
    assert fit.plan_copies(st, {}, 2_000_000, 4, "fp16", **quiet) == 0 == BX.KV_PLANNED
    assert fit.plan_copies(st, {}, 1_000_000, 4, "explicit", **quiet) == 4 * 1_000_000 * 12 * 1152    # no cost row: fp16
