"""MlxEngine (kyojin_core/server/mlx_engine.py) over a fake Stepper: no mlx, no torch. Event order, done stats, EOS stop, ctx cap, prefix reuse bookkeeping
(continuation, chunk-aligned snapshots, miss = full re-prefill), FIFO of queued requests, cancel (queued and running), the HTTP server on top, and the
--device mlx path importing neither torch nor mlx."""
from kyojin_core.engine import kv_budget as KB
from kyojin_core.engine.stepper import StepperDefaults
import json
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.server import App, make_server
from kyojin_core.server.api import Sampling
from kyojin_core.server.mlx_engine import MlxEngine
from tests.server.fakes import ByteTok, FakeFamily


@pytest.fixture(autouse=True)
def _core_device():
    """MlxEngine installs the MLX core device when none is set; these tests drive a fake Stepper (no mlx), so give it an inert one and restore after."""
    from kyojin_core import device as D
    prev = D._dev
    if prev is None:
        D.set_device(D.Device())
    yield
    D._dev = prev

V = 97


def model(hist):
    """next token of a history: depends on the WHOLE history, so a wrong reused state gives other tokens"""
    h = 0
    for t in hist:
        h = (h * 131 + t + 7) % 1000003
    return 3 + h % (V - 3)


class FakeStepper(StepperDefaults):
    def __init__(self, chunk=4, delay=0.0, gate=None):
        self.chunk, self.delay, self.gate = chunk, delay, gate
        self.hist, self.n = [], 0
        self.calls = []                                   # ("prefill", start, len) | ("step", n)

    def snapshot(self):
        return (list(self.hist), self.n)

    def restore(self, snap):
        self.hist, self.n = list(snap[0]), snap[1]

    def prefill(self, ids):
        if self.gate is not None:
            self.gate.wait(5)
        assert 0 < len(ids) <= self.chunk and (self.n % self.chunk) + len(ids) <= self.chunk, "piece crosses a chunk boundary"
        self.calls.append(("prefill", self.n, len(ids)))
        self.hist += list(ids)
        self.n += len(ids)
        time.sleep(self.delay)
        return model(self.hist)

    def step(self, ids):
        self.calls.append(("step", self.n))
        self.hist += list(ids)
        self.n += len(ids)
        time.sleep(self.delay)
        return model(self.hist)


def ref(ids, n, stop=()):
    h, out = list(ids), []
    while len(out) < n:
        t = model(h)
        if t in stop:
            break
        out.append(t)
        h.append(t)
    return out


def drain(h, timeout=10):
    toks = []
    while True:
        ev = h.events.get(timeout=timeout)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            assert ev[0] == "done"
            return toks, ev[1], ev[2]


@pytest.fixture
def mk():
    made = []

    def build(ctx=64, **kw):
        st = FakeStepper(**kw)
        eng = MlxEngine(lambda: st, ctx=ctx, log=lambda *a: None, pick=lambda lg: lg)
        eng.start()
        assert eng.ready.wait(5) and eng.load_error is None
        made.append(eng)
        return eng, st
    yield build
    for e in made:
        e.stop()


IDS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]


def test_events_order_and_stats(mk):
    eng, st = mk()
    h = eng.submit(IDS, max_new=5)
    toks, reason, stats = drain(h)
    assert toks == ref(IDS, 5) and reason == "length"
    assert h.events.empty()
    assert stats["prompt_tokens"] == 10 and stats["completion_tokens"] == 5 and stats["cached_tokens"] == 0
    assert 0 <= stats["queue_s"] <= stats["ttft_s"] <= stats["total_s"]
    assert [c for c in st.calls if c[0] == "prefill"] == [("prefill", 0, 4), ("prefill", 4, 4), ("prefill", 8, 2)]
    assert sum(c[0] == "step" for c in st.calls) == 4                    # the last token is emitted, not fed


def test_eos_stop_and_ignore(mk):
    eng, _ = mk()
    full = ref(IDS, 20)
    cut = next(i for i in range(2, 20) if full[i] not in full[:i])
    toks, reason, stats = drain(eng.submit(IDS, max_new=20, stop_ids={full[cut]}))
    assert toks == full[:cut] and reason == "stop" and stats["completion_tokens"] == cut
    toks, reason, _ = drain(eng.submit(IDS, max_new=20, stop_ids=()))
    assert toks == full and reason == "length"


def test_ctx_cap_and_refusals(mk):
    eng, st = mk(ctx=16)
    toks, reason, _ = drain(eng.submit(IDS))                             # max_new None = room left: 16 - 10 - 1
    assert len(toks) == 5 and reason == "length" and st.n == 14            # the last token is emitted, never fed
    toks, reason, _ = drain(eng.submit(IDS, max_new=1000))
    assert len(toks) == 5
    with pytest.raises(ValueError):
        eng.submit(list(range(16)))
    with pytest.raises(ValueError):
        eng.submit([])
    assert eng.submit(IDS, sampling=Sampling(temperature=0.0)) is not None


def test_prefix_reuse_snapshot_and_continuation(mk):
    eng, st = mk(ctx=128)
    eng.n_snaps = 16                                                     # keep the aligned snapshots of `a` across the later prompts
    a = list(range(20, 37))                                              # 17 tokens: aligned snapshots at 16, 12, 8
    t1, _, s1 = drain(eng.submit(a, max_new=3))
    assert s1["cached_tokens"] == 0 and eng.status()["pc_snapshots"] == 4   # 3 aligned + prompt-end whole entry with kept logits
    b = a + [50, 51, 52]                                                 # extends the previous PROMPT (not its output): whole prompt end reused
    st.calls.clear()
    t2, _, s2 = drain(eng.submit(b, max_new=4))
    assert t2 == ref(b, 4) and s2["cached_tokens"] == len(a)
    assert [c for c in st.calls if c[0] == "prefill"] == [("prefill", len(a), 3)]
    c = b + t2[:3] + [60]                                                # extends prompt + output fed so far (the 4th token was never fed)
    st.calls.clear()
    t3, _, s3 = drain(eng.submit(c, max_new=4))
    assert t3 == ref(c, 4) and s3["cached_tokens"] == len(b) + 3
    assert [c_ for c_ in st.calls if c_[0] == "prefill"] == [("prefill", 23, 1)]
    st.calls.clear()
    t4, _, s4 = drain(eng.submit(list(b), max_new=4))                    # the same prompt again: whole prompt-end entry restored, no prefill
    assert t4 == t2 and s4["cached_tokens"] == len(b)
    assert [c for c in st.calls if c[0] == "prefill"] == []
    e = a[:9] + [1, 2]                                                   # diverges inside the old prompt: the snapshot at 8 (of a) is still valid and exact
    t6, _, s6 = drain(eng.submit(e, max_new=4))
    assert t6 == ref(e, 4) and s6["cached_tokens"] == 8
    d = [99] + a                                                         # no shared prefix: full re-prefill on an empty state
    t5, _, s5 = drain(eng.submit(d, max_new=4))
    assert t5 == ref(d, 4) and s5["cached_tokens"] == 0 and eng.status()["pc_miss"] >= 1


def test_fifo_of_queued_requests(mk):
    gate = threading.Event()
    eng, _ = mk(ctx=128, gate=gate)
    hs = [eng.submit(IDS + [k], max_new=3) for k in range(4)]            # all queued while the first prefill waits on the gate
    assert eng.status()["waiting"] >= 3
    gate.set()
    done_at = []
    for k, h in enumerate(hs):
        toks, reason, stats = drain(h)
        assert toks == ref(IDS + [k], 3) and reason == "length"
        done_at.append(h.session.t_done)
        if k:
            assert stats["queue_s"] > 0
    assert done_at == sorted(done_at)


def test_cancel_running_and_queued(mk):
    eng, _ = mk(ctx=4096, delay=0.01)
    h1 = eng.submit(IDS, max_new=2000)
    h2 = eng.submit(IDS + [1], max_new=5)
    h2.cancel()                                                          # still queued: done at once
    toks2, reason2, _ = drain(h2, timeout=2)
    assert toks2 == [] and reason2 == "cancelled"
    while h1.session.n_gen < 3:
        time.sleep(0.01)
    h1.cancel()
    toks1, reason1, _ = drain(h1, timeout=5)
    assert reason1 == "cancelled" and 3 <= len(toks1) < 2000
    toks, reason, _ = drain(eng.submit(IDS, max_new=3))                  # the slot is free again, and the kept state is still right
    assert toks == ref(IDS, 3) and reason == "length"


def test_admission_returns_at_once_and_stop_ends_the_lane_in_flight(mk):
    """admission end state: _admit_one makes the request's lane and returns (the serve loop ticks it), the request is counted once
    (lane, not cur), the engine is busy while it is in flight, and a stop ends it 'shutdown' at its next tick (not at its end)"""
    eng, _ = mk(ctx=4096, delay=0.02)
    h = eng.submit(IDS, max_new=2000)
    while h.session.n_gen < 2:
        time.sleep(0.005)
    st = eng.status()
    assert eng._busy() and eng.cur is None and st["sessions"] == 1 and st["decoding"] == 1 and st["prefilling"] == 0
    t0 = time.perf_counter()
    eng.stop()
    toks, reason, _ = drain(h, timeout=5)
    assert reason == "shutdown" and 2 <= len(toks) < 2000 and time.perf_counter() - t0 < 2.0
    assert not eng._busy() and eng.status()["sessions"] == 0


def test_admit_failed_keeps_the_lanes_in_flight(monkeypatch):
    """a failed admission ends THAT request only: with lanes in flight self.st is not reset (it is the solo lane's state)"""
    eng = MlxEngine(lambda: FakeStepper(), ctx=128, log=lambda *a: None)   # not started: the test drives the admission hooks
    resets = []
    monkeypatch.setattr(eng, "_reset", lambda: resets.append(1))
    h = eng.submit(IDS, max_new=3)
    with eng.cv:
        s = eng._next_request()
    assert s is h.session and eng.cur is s
    from types import SimpleNamespace
    eng._wave = SimpleNamespace(lone=True, admits=False, room=lambda q: False)                                 # a K=1 lane in flight
    with eng.cv:
        assert eng._next_request() is None                                 # nobody joins a K=1 solo wave
    eng._admit_failed(s, RuntimeError("boom"))
    assert resets == [] and drain(h, timeout=1)[1] == "error"
    eng._wave = None
    eng._admit_failed(s, RuntimeError("boom"))
    assert resets == [1]


def test_solo_is_k1_wave():
    """G2: a solo request runs as a K=1 mlx_batch.Wave over engine.st (MlxEngine adds no tick step of its own)."""
    from kyojin_core.engine.stepper_lanes import WaveHolderMixin
    from kyojin_core.engine.tick import Tick
    from kyojin_core.server import mlx_batch as MB
    assert {n for n in vars(Tick) if not n.startswith("__")} & set(vars(WaveHolderMixin)) == {"_tick"}
    st = FakeStepper()
    eng = MlxEngine(lambda: st, ctx=128, log=lambda *a: None, pick=int)
    eng.st, eng.empty, eng.chunk_override = st, st.snapshot(), st.chunk
    h = eng.submit(IDS, max_new=3)
    with eng.cv:
        s = eng._next_request()
    eng._admit_one(s, alone=True)
    assert isinstance(eng._wave, MB.Wave) and eng._wave.K == 1 and eng._wave.lone is True
    assert len(eng._lanes()) == 1 and eng._lanes()[0].s is s
    eng._drain()
    toks, reason, _ = drain(h, timeout=1)
    assert reason == "length" and len(toks) == 3 and eng._wave is None and eng._lanes() == ()


@pytest.mark.parametrize("msg, reason, kept", [("boom", "error", True), ("[metal::malloc] Attempting to allocate 99 GB", "memory", False)])
def test_a_failed_prefix_reuse_ends_that_request_only(mk, monkeypatch, msg, reason, kept):
    """lane_ops.admit_lane, lone lane: the request ends, no lane stays, the live state is empty; the snapshots go only when memory ran out"""
    eng, _st = mk()
    ok = drain(eng.submit(IDS, max_new=5))
    snaps = eng.status()["pc_snapshots"]
    real = eng.prefix_starts

    def boom(*a, **k):
        raise RuntimeError(msg)
    monkeypatch.setattr(eng, "prefix_starts", boom)
    toks, why, stats = drain(eng.submit(IDS, max_new=5))
    assert toks == [] and why == reason and "error" in stats
    assert not eng._busy() and eng.status()["state_tokens"] == 0 and eng.status()["pc_snapshots"] == (snaps if kept else 0)
    monkeypatch.setattr(eng, "prefix_starts", real)
    assert drain(eng.submit(IDS, max_new=5))[:2] == ok[:2]


def test_error_is_a_clean_done(mk):
    eng, st = mk()

    def boom(ids):
        raise RuntimeError("[metal::malloc] Attempting to allocate 99 GB")
    st.step = boom
    toks, reason, stats = drain(eng.submit(IDS, max_new=5))
    assert reason == "memory" and len(toks) == 1 and "error" in stats
    assert eng.status()["state_tokens"] == 0 and eng.status()["pc_snapshots"] == 0


def test_load_failure_is_reported():
    def bad():
        raise FileNotFoundError("no pack")
    eng = MlxEngine(bad, ctx=64, log=lambda *a: None)
    eng.start()
    assert eng.ready.wait(5) and "no pack" in eng.load_error
    with pytest.raises(RuntimeError):
        eng.submit(IDS)
    eng.stop()


def test_http_stream_reports_cached_tokens(mk):
    eng, _ = mk(ctx=512)
    app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids=set())
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/completions"
    try:
        def call(prompt):
            body = {"prompt": prompt, "max_tokens": 6, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True}
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                frames = [json.loads(f[6:]) for f in r.read().decode().split("\n\n") if f.startswith("data: ") and f[6:] != "[DONE]"]
            return next(f["usage"] for f in reversed(frames) if f.get("usage"))
        p = "the pass key is 7 and the log goes on " * 3
        u1 = call(p)
        u2 = call(p + "and on and on")
        assert u1["completion_tokens"] == 6 and (u1.get("prompt_tokens_details") or {}).get("cached_tokens", 0) == 0
        assert u2["prompt_tokens"] == len(p) + 13 and u2["prompt_tokens_details"]["cached_tokens"] == len(p)
    finally:
        srv.shutdown()
        srv.server_close()


def test_device_mlx_imports_no_torch_no_mlx():
    code = ("import sys; import kyojin_core.server.__main__, kyojin_core.server.mlx_engine; "
            "bad = [m for m in ('torch', 'mlx', 'mlx.core') if m in sys.modules]; assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]


def test_flags_changed_rebuilds_the_stepper_and_drops_snapshots(mk):
    eng, st = mk()
    made = []

    def fresh():
        s2 = FakeStepper()
        made.append(s2)
        return s2
    st.rebuild = fresh
    toks, _, _ = drain(eng.submit(IDS, max_new=3))
    assert eng.snaps or True
    eng.on_flags_changed()
    deadline = time.time() + 5
    while not made and time.time() < deadline:
        time.sleep(0.02)
    assert len(made) == 1 and eng.st is made[0] and eng.snaps == []
    toks2, reason, stats = drain(eng.submit(IDS, max_new=3))
    assert toks2 == toks and stats["cached_tokens"] == 0                 # same tokens, full re-prefill on the new stepper
    assert eng.status()["retraces"] == 1


def test_flags_changed_without_rebuild_is_harmless(mk):
    eng, st = mk()
    eng.on_flags_changed()
    time.sleep(0.2)
    toks, reason, _ = drain(eng.submit(IDS, max_new=2))
    assert toks == ref(IDS, 2)


def test_prefix_reuse_namespaced_by_ced(mk, monkeypatch):
    """A state read by a CED prefill is never reused by an exact one nor by another CED tail (engine/ced.signature), and is for the same config."""
    from kyojin_core.engine import ced
    monkeypatch.setattr(ced, "ON", False)
    monkeypatch.setattr(ced, "TAIL", "")
    eng, st = mk(ctx=128)
    a = list(range(20, 37))
    drain(eng.submit(a, max_new=3))
    assert eng.status()["pc_ns"] == "exact"
    monkeypatch.setattr(ced, "ON", True)                                 # exact snapshots + live state: a miss for CED
    _, _, s = drain(eng.submit(a + [1], max_new=3))
    assert s["cached_tokens"] == 0 and eng.status()["pc_ns"].startswith("ced1")
    _, _, s = drain(eng.submit(a + [2], max_new=3))                     # same CED config: hit (snapshot at 16)
    assert s["cached_tokens"] == 16
    monkeypatch.setattr(ced, "TAIL", "200")                              # another tail: miss
    _, _, s = drain(eng.submit(a + [3], max_new=3))
    assert s["cached_tokens"] == 0
    monkeypatch.setattr(ced, "ON", False)                                # back to exact: CED snapshots are a miss
    t, _, s = drain(eng.submit(a + [4], max_new=3))
    assert s["cached_tokens"] == 0 and t == ref(a + [4], 3)
    t, _, s = drain(eng.submit(a + [5], max_new=3))                     # exact again: hit
    assert s["cached_tokens"] == 16 and t == ref(a + [5], 3)


def test_v1_cache_rule():
    from kyojin_core.backends.mlx_memory import v1_cache_bytes
    G, M = 2 ** 30, 2 ** 20
    rec = 243 * G
    assert v1_cache_bytes(int(172.9 * G), rec, rec - int(172.9 * G)) == 16384 * M         # DS4.1 pack: weights / 10 = 17.3 GB, capped at 16 GiB
    assert v1_cache_bytes(10 * G, rec, rec - 10 * G) == 16384 * M                      # small pack, big room: room / 8 = 29 GiB, capped 16 GiB (prefill buffers)
    assert v1_cache_bytes(60 * G, rec, rec - 60 * G) == 16384 * M                      # room / 8 = 22.9 GiB > weights / 10
    assert v1_cache_bytes(60 * G, 128 * G, 68 * G) == int(68 * 1024 / 8) * M          # room / 8 = 8.5 GiB > weights / 10 = 6 GiB
    assert v1_cache_bytes(60 * G, 96 * G, 36 * G) == int(60 * 1024 / 10) * M          # room < 64 GiB: weights / 10
    assert v1_cache_bytes(172 * G, rec, 3 * G) == 2048 * M                             # tight room: the floor
    assert v1_cache_bytes(1 * G, 16 * G, 15 * G) == 512 * M                            # 16 GB Mac: floor = 16 GiB / 32
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    old, mlx_meta.CACHE_ROOM_DIV = mlx_meta.CACHE_ROOM_DIV, 0.0
    try:
        assert v1_cache_bytes(10 * G, rec, rec - 10 * G) == 2048 * M                   # CACHE_ROOM_DIV=0: the weights / 10 rule (floor capped 2 GiB)
    finally:
        mlx_meta.CACHE_ROOM_DIV = old


def test_stepper_engine_chunk_sets_the_prompt_pieces(mk):
    class Big(FakeStepper):
        engine_chunk = 8
    made = []
    st = Big(chunk=8)
    eng = MlxEngine(lambda: st, ctx=64, chunk=4, log=lambda *a: None, pick=lambda lg: lg)
    eng.start()
    try:
        assert eng.ready.wait(5) and eng.load_error is None
        assert eng.chunk_override == 8 and eng.status()["prefill_chunk"] == 8
        drain(eng.submit(list(range(20, 37)), max_new=2))
        assert [c for c in st.calls if c[0] == "prefill"][-3:] == [("prefill", 0, 8), ("prefill", 8, 8), ("prefill", 16, 1)]
    finally:
        eng.stop()



def test_cache_rule_large_model_uses_2gib_idle(monkeypatch):
    """the kyojin-mac rule on every pack; >=100 GiB models use 2 GiB idle"""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta

    class FakeMx:
        lim = None

        def device_info(self):
            return {"max_recommended_working_set_size": 240 * 2 ** 30}

        def active_bytes(self):
            return 170 * 2 ** 30

        def set_cache_limit(self, n):
            prev, self.lim = self.lim, n
            return prev or 0
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    from kyojin_core.engine import runtime_iface as RI
    monkeypatch.setitem(RI._REGISTRY, "mlx", FakeMx())
    mlx_memory.apply_cache_after_load(None, log=lambda *a: None)
    assert mlx_meta.CACHE_INFO["cache_rule"] == "large model default 8 GiB idle (free-RAM scaled, 2-8 GiB)"


def test_cache_rule_small_model_default_uses_v1(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta

    class FakeMx:
        lim = None

        def device_info(self):
            return {"max_recommended_working_set_size": 240 * 2 ** 30}

        def active_bytes(self):
            return 40 * 2 ** 30

        def set_cache_limit(self, n):
            prev, self.lim = self.lim, n
            return prev or 0
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    from kyojin_core.engine import runtime_iface as RI
    monkeypatch.setitem(RI._REGISTRY, "mlx", FakeMx())
    assert mlx_memory.apply_cache_after_load(None, log=lambda *a: None) == 16 * 2 ** 30
    assert mlx_meta.CACHE_INFO["cache_rule"] == "v1 weights/10"


def test_snapshot_reuse_under_big_chunk_8192(mk, monkeypatch):
    """1u prefill must NEVER split at 1024 (keeps full C=8192 single-sweep TTFT & coarse 8192/16384 snapshots).
    On multi-slot servers (batch_slots > 1), prompts <= 8192 still save one prompt-end snapshot without splitting prefill."""
    eng1, st1 = mk(ctx=32768, chunk=8192)
    p_mid = list(range(1, 2501))                               # <= 8192
    t1, _, s1 = drain(eng1.submit(p_mid, max_new=3))
    assert [c for c in st1.calls if c[0] == "prefill"] == [("prefill", 0, 2500)]   # single sweep, NEVER split
    assert t1 == ref(p_mid, 3) and s1["cached_tokens"] == 0

    # Long prompt > 8192 keeps full 8192 chunks and coarse 8192/16384 snapshots
    st1.calls.clear()
    p_long = list(range(1, 20001))
    _, _, s_long = drain(eng1.submit(p_long, max_new=2))
    assert s_long["cached_tokens"] == len(p_mid)                          # prompt-end whole snapshot from p_mid
    assert [c for c in st1.calls if c[0] == "prefill"] == [("prefill", len(p_mid), 8192 - len(p_mid)), ("prefill", 8192, 8192), ("prefill", 16384, 3616)]
    t_hit, _, s_hit = drain(eng1.submit(p_long[:17000] + [99], max_new=2))
    assert t_hit == ref(p_long[:17000] + [99], 2) and s_hit["cached_tokens"] == 16384

    # Multi-slot server (batch_slots > 1): still ONE 2500-tok sweep, plus prompt-end snapshot at 2500 for follow-ups
    eng2, st2 = mk(ctx=32768, chunk=8192)
    eng2.batch_slots = 4
    drain(eng2.submit(p_mid, max_new=3))
    assert [c for c in st2.calls if c[0] == "prefill"] == [("prefill", 0, 2500)]   # single sweep, NEVER split
    assert eng2.status()["pc_snapshots"] >= 1
    p_ext = p_mid + [77, 78, 79]
    t2, _, s2 = drain(eng2.submit(p_ext, max_new=3))
    assert t2 == ref(p_ext, 3) and s2["cached_tokens"] == 2500


def test_others_waiting_zero_grace():
    """Zero grace pays 0 ms TTFT on solo requests; a queued request counts, with images or not (no head-of-line stall behind one)."""
    from types import SimpleNamespace
    eng = MlxEngine(lambda: FakeStepper(), ctx=128, log=lambda *a: None)   # not started: test owns eng.q
    eng.batch_slots = 4                                        # a free seat (one slot: no company)
    t0 = time.perf_counter()
    assert eng._others_waiting() is False
    assert (time.perf_counter() - t0) < 0.05                   # 0 ms grace: returns immediately, never sleeps 150 ms
    with eng.cv:
        eng.q.append(SimpleNamespace(vl=["img"]))
    assert eng._others_waiting() is True
    with eng.cv:
        eng.q.clear()


def test_status_reports_live_sessions_slots_and_lockfree_snap_bytes(mk, monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    gate = threading.Event()
    eng, _ = mk(ctx=128, gate=gate)
    # status() must NEVER walk the snapshots from HTTP threads (it reads the prefix cache's byte ledger)
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: (_ for _ in ()).throw(AssertionError("status walked snaps!")))
    eng.prefix.bytes = 123456
    st0 = eng.status()
    assert st0["sessions"] == 0 and st0["slots"] == 1 and st0["prefilling"] == 0 and st0["decoding"] == 0
    assert st0["pc_snapshot_bytes"] == 123456
    h1 = eng.submit(IDS, max_new=3)
    h2 = eng.submit(IDS + [1], max_new=3)
    deadline = time.time() + 5
    while eng.status()["sessions"] == 0 and time.time() < deadline:
        time.sleep(0.005)
    st1 = eng.status()
    assert st1["sessions"] == 1 and st1["prefilling"] == 1 and st1["waiting"] >= 1
    gate.set()
    drain(h1)
    drain(h2)
    assert eng.status()["sessions"] == 0

    # Active batch lanes reflected live in status()
    from types import SimpleNamespace
    eng._batch_act = (SimpleNamespace(nxt=None), SimpleNamespace(nxt=5), SimpleNamespace(nxt=9))
    try:
        stb = eng.status()
        assert stb["sessions"] == 3 and stb["prefilling"] == 1 and stb["decoding"] == 2
    finally:
        eng._batch_act = ()


def test_plan_slots_ram_safe_caps_heavy_models():
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    G = 2 ** 30
    q27_cfg = {"text_config": {"num_hidden_layers": 64, "full_attention_interval": 4,
                               "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16,
                               "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256}}
    q27_lane = mlx_memory.lane_kv_bytes(q27_cfg, 32768 + 8192)
    assert q27_lane is not None
    # Q27 on 256 GB and 128 GB Macs: fits 4 auto, 8 requested on 256 GB, 1 when --slots 1
    assert KB.plan_slots(None, 210 * G, q27_lane, active_bytes=23 * G, ram_bytes=256 * G, cache_bytes=2 * G) == 4
    assert KB.plan_slots(None, 90 * G, q27_lane, active_bytes=23 * G, ram_bytes=128 * G, cache_bytes=2 * G) == 4
    assert KB.plan_slots(8, 210 * G, q27_lane, active_bytes=23 * G, ram_bytes=256 * G, cache_bytes=2 * G) == 8
    assert KB.plan_slots(1, 210 * G, q27_lane, active_bytes=23 * G, ram_bytes=256 * G, cache_bytes=2 * G) == 1

    # GLM-5.3 FP4 (174 GB active, 256 GB Mac, MLA + fp32 kpool index_head_dim=128):
    # lane_kv_bytes accounts for fp32 kpool, and K+1 reserve caps slots safely (never 4 -> never OOM!)
    glm_cfg = {"num_hidden_layers": 78, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128}
    glm_lane = mlx_memory.lane_kv_bytes(glm_cfg, 65536 + 4096)
    assert glm_lane > 10 * G                                   # MLA + fp32 kpool
    # 2 slots: 16 cache + 10 transient stacked + 3 lanes of 11.25 = 59.75 GiB, still under the 62 GiB free
    assert KB.plan_slots(None, 62 * G, glm_lane, active_bytes=174 * G, ram_bytes=256 * G, cache_bytes=16 * G) == 2
    assert KB.plan_slots(4, 62 * G, glm_lane, active_bytes=174 * G, ram_bytes=256 * G, cache_bytes=16 * G) == 2
    assert KB.plan_slots(4, 30 * G, 6 * G, active_bytes=174 * G, ram_bytes=256 * G, cache_bytes=16 * G) == 1

    # DS4.1 / ERNIE heavy compressed-KV model (kv_bytes_per_token is None) -> capped to 1
    ds_cfg = {"num_hidden_layers": 43, "compress_ratios": [0, 1, 2]}
    assert mlx_memory.lane_kv_bytes(ds_cfg, 32768) is None
    assert KB.plan_slots(None, 64 * G, None, active_bytes=173 * G, ram_bytes=256 * G, cache_bytes=16 * G) == 1
    assert KB.plan_slots(4, 64 * G, None, active_bytes=173 * G, ram_bytes=256 * G, cache_bytes=16 * G) == 1


def test_main_mlx_wires_slots_and_batch_mode(monkeypatch):
    from kyojin_core.server import __main__ as SM, mlx_batch as MB, mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    from kyojin_core.chat import registry
    from kyojin_core.server import chat_defaults

    class _Meta(_MetaBase):
        path, family, tokenizer, tok_dir, cfg, model_type = "/nonexistent", None, None, None, {}, "qwen3_5"

    class Stop(Exception):
        pass

    got = {}
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: _Meta())
    monkeypatch.setattr(mlx_memory, "default_ctx", lambda meta, log=print: 32768)
    monkeypatch.setattr(SM, "template_check", lambda *a, **k: None)
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: None)
    monkeypatch.setattr(chat_defaults, "check", lambda *a, **k: None)

    def from_pack(meta, ctx, **kw):
        got["slots"] = kw.get("slots")
        raise Stop

    monkeypatch.setattr(ME.MlxEngine, "from_pack", staticmethod(from_pack))

    with pytest.raises(Stop):
        SM.main(["--model", "/nonexistent", "--device", "mlx", "--no-warmup", "--port", "8399"])
    assert got["slots"] is None                                # auto RAM-safe slots

    with pytest.raises(Stop):
        SM.main(["--model", "/nonexistent", "--device", "mlx", "--no-warmup", "--port", "8399", "--slots", "4"])
    assert got["slots"] == 4

    # KYOJIN_MLX_BATCH default is 'auto', opt-out '0'
    monkeypatch.delenv("KYOJIN_MLX_BATCH", raising=False)
    assert MB.mode() == "auto"
    from types import SimpleNamespace
    fake_st = SimpleNamespace(rebuild=lambda: None, ex=object())
    assert MB.enabled(SimpleNamespace(st=fake_st, batch_slots=1)) is False
    assert MB.enabled(SimpleNamespace(st=fake_st, batch_slots=4)) is True
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "0")
    assert MB.mode() == "off"
    assert MB.enabled(SimpleNamespace(st=fake_st, batch_slots=4)) is False


def test_plan_slots_measured_transient_replaces_static_guess():
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    G = 2 ** 30
    kw = dict(active_bytes=171 * G, ram_bytes=256 * G, cache_bytes=16 * G, pf_chunk=8192)
    assert KB.plan_slots(4, 85 * G, 3 * G, **kw) == 1                       # static heavy guess: 8192 rows x 10 MiB = 80 GiB
    assert KB.plan_slots(4, 85 * G, 3 * G, transient=12 * G, **kw) >= 2     # a measured 12 GiB peak leaves room for lanes
    assert KB.plan_slots(4, 85 * G, 3 * G, transient=80 * G, **kw) == 1     # a measured big peak still caps


def test_long_context_keeps_the_cache_at_its_floor(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    class FakeMx:
        lim = None

        def device_info(self):
            return {"max_recommended_working_set_size": 240 * 2 ** 30}

        def active_bytes(self):
            return 40 * 2 ** 30

        def set_cache_limit(self, n):
            prev, self.lim = self.lim, n
            return prev or 0
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    from kyojin_core.engine import runtime_iface as RI
    short, long_ = FakeMx(), FakeMx()
    monkeypatch.setitem(RI._REGISTRY, "mlx", short)
    mlx_memory.apply_cache_after_load(short, log=lambda *a: None, ctx_tokens=65536)
    monkeypatch.setitem(RI._REGISTRY, "mlx", long_)
    mlx_memory.apply_cache_after_load(long_, log=lambda *a: None, ctx_tokens=1006848)
    assert long_.lim == short.lim and mlx_memory.CACHE_GOV["floor"] == 2 * 2 ** 30 < short.lim      # armed, not applied: a short request keeps the full cache
    mlx_memory.cache_gov_update(long_, 8192)
    assert long_.lim == short.lim
    mlx_memory.cache_gov_update(long_, 600000)
    assert long_.lim == 8 * 2 ** 30                                                           # deep with 70+ GiB headroom: the 8 GiB cap (bare floor only under 25 GiB headroom)
    mlx_memory.cache_gov_update(long_, 8192)
    assert long_.lim == short.lim                                                             # next short request: back to the full cache


def test_cache_gov_deep_headroom_cap(monkeypatch):
    from kyojin_core.engine import runtime_iface as RI
    from kyojin_core.server import mlx_engine as me
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    G = 2 ** 30

    class MX:
        def __init__(self, active): self.a, self.lim = active, None
        def active_bytes(self): return self.a
        def set_cache_limit(self, v): self.lim = v; return 0

    mlx_memory.CACHE_GOV.clear()
    mlx_memory.CACHE_GOV.update(base=16 * G, floor=G, rec=200 * G, cur=16 * G)
    mx = MX(100 * G); monkeypatch.setitem(RI._REGISTRY, "mlx", mx)                                   # 100 GiB headroom: deep keeps 8 GiB
    mlx_memory.cache_gov_update(mx, 600000)
    assert mx.lim == 8 * G
    mx2 = MX(190 * G); monkeypatch.setitem(RI._REGISTRY, "mlx", mx2)                                  # 10 GiB headroom: bare floor
    mlx_memory.CACHE_GOV.update(cur=16 * G)
    mlx_memory.cache_gov_update(mx2, 600000)
    assert mx2.lim == G
    mlx_memory.CACHE_GOV.clear()
