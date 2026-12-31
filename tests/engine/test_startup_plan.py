"""The start-up plan as a table, both backends: the same measurements give the same context and slots (engine/startup)."""
import sys
import types

import pytest


GiB = 2 ** 30
DSA = {f"kv{i}": {"kind": "kv", "heads": 1, "mla_dsa": {}} for i in range(4)}       # grows with the prompt: measured, not modeled
GQA = {f"kv{i}": {"kind": "kv", "n_kv": 8, "head_dim": 128} for i in range(8)}      # allocated at the context size

# MLX: active / free GiB, lane GiB, wanted ctx, planned?, states, probe (bytes/token, fixed GiB, transient/key KiB), wanted slots, mode
#      -> served ctx, users, limit, batch slots, full-chunk prefill, snapshot budget GiB
MLX = [
    ((30, 200, 1, 262144, True, GQA, (0, 1, 0), 4, "auto"), (262144, 10, "fits", 4, True, 64.0)),
    ((30, 40, 1, 1048576, True, DSA, (200, 6, 0), 4, "auto"), (101376, 1, "memory", 1, False, 3.0)),
    ((30, 40, 1, 1048576, False, DSA, None, 4, "auto"), (1048576, None, "unmeasured", 4, True, 0.0)),
    ((175, 55, 6, 65536, True, GQA, (0, 40, 96), 4, "auto"), (57344, 1, "memory", 1, False, 0.0)),
    ((110, 120, 6, 262144, True, DSA, (20, 6, 0), None, "auto"), (262144, 7, "fits", 4, True, 26.0)),
    ((5, 20, 1, 65536, True, GQA, (0, 1, 0), 10, "on"), (65536, 8, "fits", 7, False, 0.0)),
    ((5, 90, 1, 65536, True, GQA, (0, 1, 0), 10, "off"), (65536, 10, "fits", 1, False, 40.0)),
]


@pytest.mark.parametrize("meas,want", MLX)
def test_mlx_table(monkeypatch, meas, want):
    pytest.importorskip("mlx")
    from kyojin_core.engine.runtime_iface import get_runtime
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_meta
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.engine import kv_budget as KB
    from kyojin_core.server import mlx_batch
    active, free, lane, ctx, planned, states, probe, slots, mode = meas
    for k in ("KYOJIN_TQ", "KYOJIN_KV_BITS", "KYOJIN_ROW_CACHE_MB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_MLX_BATCH", mode)
    monkeypatch.setitem(sys.modules, "mlx.core", types.ModuleType("mlx.core"))
    monkeypatch.setattr(get_runtime("mlx"), "active_bytes", lambda: active * GiB)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: free * GiB)
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * GiB)
    monkeypatch.setattr(mlx_memory, "cache_limit_bytes", lambda: 2 * GiB)
    monkeypatch.setattr(mlx_memory, "system_memory_budget", lambda mx=None: None)
    monkeypatch.setattr(mlx_memory, "lane_kv_bytes", lambda cfg, cap, sb=0, states=None: lane * GiB)
    monkeypatch.setitem(mlx_meta.CACHE_INFO, "cache_limit_gb", None)
    monkeypatch.setattr(KB, "wired_bytes", lambda: None)                  # the table's memory is the only one read, never this machine's
    monkeypatch.setattr(mlx_batch, "_pf_headroom_ok", lambda: False)
    eng = ME.MlxEngine(lambda: None, ctx=ctx, log=lambda *a: None, pick=lambda lg: lg, chunk=8192, slots=slots, ctx_auto=planned)
    eng.st = types.SimpleNamespace(rebuild=lambda: None, ex=object(), engine_chunk=None)
    eng.chunk_override, eng._measured_state_bytes, eng._graph_states, eng._cfg = 8192, lane * GiB, states, {}
    got = None if probe is None else (probe[0] * 1024, probe[1] * GiB, probe[2] * 1024.0)
    monkeypatch.setattr(eng, "_probe_memory", lambda piece, growing: got)
    monkeypatch.setattr(eng, "_measure_prefill_transient", lambda rows: 4 * GiB)
    eng._plan_after_load()
    eng._configure_batch_and_pc()
    snap = None if eng._snap_budget_bytes is None else round(eng._snap_budget_bytes / GiB, 0)
    assert (eng.ctx, eng.ctx_plan["users"], eng.ctx_plan["limit"], eng.batch_slots, eng.batch_pf_full, snap) == want


# torch: device free MiB after load, graph pools KiB per context row, KV KiB per token, wanted ctx, slots -> served ctx, slots, fit, clamped?
TORCH = [
    ((8192, 8, 20, 36864, 1), (36864, 1, None)),
    ((3072, 8, 20, 89088, 1), (74752, 1, 74752)),
    ((3072, 0, 100, 262144, 4), (20480, 4, 20480)),
    ((1100, 0, 100, 65536, 8), (1024, 8, 1024)),
]


@pytest.mark.parametrize("meas,want", TORCH)
def test_torch_table(monkeypatch, meas, want):
    pytest.importorskip("torch")
    from kyojin_core.server import fit
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_graph_engine import ToyPool
    free, per_ctx, per_row, ctx, slots = meas
    monkeypatch.setenv("KYOJIN_SPEC", "0")

    def inputs(self, startup):
        room = free * 2 ** 20 - per_ctx * 1024 * self.pool.max_ctx + per_row * 1024 * 256 - (fit.GB if startup else 0)
        return room, per_row * 1024
    monkeypatch.setattr(BatchGraphEngine, "_plan_inputs", inputs)
    pool = ToyPool()
    pool.max_ctx = ctx
    eng = BatchGraphEngine(pool, slots=slots, ctx=ctx, log=lambda *a: None, warm_ids=[5, 6, 7])
    eng._warm()
    assert (eng.ctx, eng.nslots, (eng.warm_report or {}).get("fit")) == want


# torch default slots (no --slots): free GiB after load, probe session fixed GiB and MiB per 1K tokens, ctx -> slots
TORCH_SLOTS = [((16, 0.1, 20, 65536), 4), ((8, 0.5, 40, 65536), 1), ((12, 0.1, 30, 65536), 3), ((24, 1, 100, 65536), 1), ((0, 1, 1, 65536), 1)]


@pytest.mark.parametrize("meas,want", TORCH_SLOTS)
def test_session_slot_table(meas, want):
    from kyojin_core.server import slots
    free, fixed, per_k, ctx = meas
    assert slots.plan_slots(free * GiB, fixed * GiB, per_k * 2 ** 20 / 1000, ctx) == want


# MLX static prefill piece: RAM GiB -> the guarded stepper's piece, the unguarded stepper's piece
@pytest.mark.parametrize("ram,want", [(64, (64, 64)), (128, (8192, 512)), (192, (8192, 512)), (256, (8192, 8192)), (512, (8192, 8192))])
def test_ram_chunk_table(ram, want):
    from kyojin_core.engine import startup
    assert (startup.ram_chunk(ram * GiB, 8192), startup.ram_chunk_stepped(ram * GiB, 8192)) == want


def test_wait_for_room_waits_says_what_is_missing_and_never_blocks():
    from kyojin_core.engine import startup
    G = 2 ** 30
    for rooms, ok, slept in (([210], True, 0), ([None], True, 0), ([190, 190, 210], True, 2), ([190] * 99, False, 30)):
        it, naps, logs = iter(rooms), [], []
        assert startup.wait_for_room(198 * G, lambda: (lambda r: None if r is None else r * G)(next(it)), 256 * G, log=logs.append, sleep=naps.append) is ok
        assert len(naps) == slept and bool(logs) == bool(slept)
        assert not slept or "206 GiB wanted, 190 GiB" in logs[0]
