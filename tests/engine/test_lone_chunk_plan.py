"""engine.tick: a lone prefiller's chunk rows are the adapter's solo plan (_lone_chunk over _lone_rows), cut at the lane's next split point;
graph_spec.prefill_big_chunk is the shared MemoryPlan rule (engine.chunk.solo_chunk); batch_engine._lone_chunk delegates to it."""
import types

import pytest

from kyojin_core.engine.tick import Tick


class _Ids:
    def __init__(self, n):
        self.ids = list(range(n))


class _Lane:
    def __init__(self, n, off=0):
        self.s = _Ids(n)
        self.off = off


class _T(Tick):
    def __init__(self, rows, plan, cut=0):
        self.rows, self.plan, self.cut = rows, plan, cut

    def _next_cut(self, pre):
        return self.cut

    def _lone_rows(self, budget):
        return self.rows

    def _lone_chunk(self, pre, rows):
        return self.plan(pre, rows)


def test_lone_prefill_chunk_uses_the_solo_plan():
    seen = []
    t = _T(4096, lambda pre, r: (seen.append((len(pre.s.ids), pre.off, r)), 8192)[1])
    assert t._prefill_end(_Lane(20000), 4096) == 8192                  # solo plan 8192 rows over the 4096 base
    assert seen == [(20000, 0, 4096)]
    assert t._prefill_end(_Lane(5000), 4096) == 5000                  # the prompt end inside the plan
    assert _T(4096, lambda pre, r: 8192, cut=6000)._prefill_end(_Lane(20000), 4096) == 6000   # cut at the next split point
    assert _T(4096, lambda pre, r: 8192)._prefill_end(_Lane(20000, off=16000), 4096) == 20000  # last rows of the prompt
    assert Tick()._lone_chunk(None, 4096) == 4096                     # default: the base rows


def test_default_tick_has_no_solo_plan():
    class _D(Tick):
        def _next_cut(self, pre):
            return 0

        def _lone_rows(self, budget):
            return 2048

    assert _D()._prefill_end(_Lane(10000), 512) == 2048


def test_big_chunk_is_the_shared_solo_rule(monkeypatch):
    from kyojin_core.engine.chunk import solo_chunk
    from kyojin_core.spec import graph_spec as GS

    class _Caps:
        vram_prefill = True
        accel = True

    class _NoVram:
        vram_prefill = False
        accel = False

    monkeypatch.setattr("kyojin_core.backends.caps.current", lambda *a, **k: _Caps())
    monkeypatch.setattr("kyojin_core.backends.caps.of", lambda dk=None, *a, **k: _NoVram() if dk == "cpu" else _Caps())
    be = types.SimpleNamespace(device_kind="cuda")
    row = GS.PF_BIG_ROW_MIB * 2 ** 20
    for free in (1.6, 2.4, 3.2, 8.0):
        monkeypatch.setattr(GS, "alloc_free_bytes", lambda f=free: int(f * 2 ** 30))
        want = solo_chunk(4096, int(free * 2 ** 30), row, GS.PF_BIG_MARGIN_GIB * 2 ** 30, candidates=(8192,))
        assert GS.prefill_big_chunk(4096, 32768, be=be) == want
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(8.0 * 2 ** 30))
    assert GS.prefill_big_chunk(4096, 4096, be=be) == 4096            # one chunk left: the base rows
    assert GS.prefill_big_chunk(4096, 32768, be=types.SimpleNamespace(device_kind="cpu")) == 4096   # no vram_prefill build
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "4096")                 # a user-set chunk keeps it
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "0")
    assert GS.prefill_big_chunk(4096, 32768, be=be) == 4096


def test_batch_engine_lone_chunk_delegates_to_the_solo_plan(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    calls, roomed = [], []

    def fake(be=None, prompt_len=0, rows_left=0, ex=None):
        calls.append((be, prompt_len, rows_left, ex))
        return 8192

    monkeypatch.setattr("kyojin_core.spec.graph_spec.solo_prefill_chunk", fake)
    me = types.SimpleNamespace(pool=types.SimpleNamespace(sess={3: {"ex": "EX"}}, be="BE"), _read_room=lambda *a: roomed.append(a))
    lane = types.SimpleNamespace(sid=3, off=0, s=types.SimpleNamespace(ids=list(range(30000))))
    assert BatchGraphEngine._lone_chunk(me, lane, 2048) == 8192
    assert calls == [("BE", 30000, 30000, "EX")] and roomed == [(30000, 3)]       # room is made for what is left, before the plan
    lane2 = types.SimpleNamespace(sid=3, off=10000, s=types.SimpleNamespace(ids=list(range(30000))))
    assert BatchGraphEngine._lone_chunk(me, lane2, 2048) == 8192
    assert calls[-1] == ("BE", 30000, 20000, "EX")

    def boom(*a, **k):
        raise RuntimeError("no plan")

    monkeypatch.setattr("kyojin_core.spec.graph_spec.solo_prefill_chunk", boom)
    assert BatchGraphEngine._lone_chunk(me, lane, 2048) == 2048     # a failed plan keeps the base rows


def test_solo_plan_keeps_the_raw_gguf_moe_chunk(monkeypatch):
    from kyojin_core.spec import graph_spec as GS

    class _Caps:
        vram_prefill = True
        accel = True

    monkeypatch.setattr("kyojin_core.backends.caps.build", lambda *a, **k: _Caps())
    monkeypatch.setattr("kyojin_core.backends.caps.current", lambda *a, **k: _Caps())
    class _NoVram:
        vram_prefill = False
        accel = False
    monkeypatch.setattr("kyojin_core.backends.caps.of", lambda dk=None, *a, **k: _NoVram() if dk == "cpu" else _Caps())
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    be = types.SimpleNamespace(device_kind="cuda", _moe_raw_gguf=True)
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(3.0 * 2 ** 30))
    ex = types.SimpleNamespace(g=types.SimpleNamespace(required_blocks=lambda: ["moe"]))
    rm = GS.raw_moe_chunk(be)
    assert rm in (2048, 4096)                                         # the VRAM plan picks the raw-MoE chunk
    assert GS.solo_prefill_chunk(be, 8512, 8512, ex) == rm           # the lone lane keeps it (not the 2048 prefill budget): 8192 rows need 3.72 GiB
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(6.0 * 2 ** 30))
    assert GS.raw_moe_chunk(be) == 8192
    assert GS.solo_prefill_chunk(be, 8512, 8512, ex) == 8512          # a tail <= PF_TAIL_ROWS over the big chunk is ONE chunk when the extra rows fit
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(1.05 * 2 ** 30))    # extra rows over 8192 (320 x 0.33 MiB = 0.10 GiB) + 1.0 GiB margin does not fit
    assert GS.prefill_big_chunk(8192, 8512, be=be, ex=ex) == 8192
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(6.0 * 2 ** 30))
    assert GS.prefill_big_chunk(8192, 8512 + GS.PF_TAIL_ROWS + 1, be=be, ex=ex) == 8192   # a longer prompt keeps the chunked plan
    assert GS.prefill_big_chunk(8192, 8512, be=types.SimpleNamespace(device_kind="cpu"), ex=ex) == 8192   # no vram_prefill build


def test_fixed_rows_build_at_the_big_chunk_takes_the_short_tail(monkeypatch):
    from kyojin_core.spec import graph_spec as GS

    class _Fixed:
        vram_prefill = False
        accel = True
        prefill_rows = 2048

    monkeypatch.setattr("kyojin_core.backends.caps.of", lambda *a, **k: _Fixed())
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    be = types.SimpleNamespace(device_kind="rocm")
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(6.0 * 2 ** 30))
    assert GS.prefill_big_chunk(8192, 8196, be=be) == 8196
    assert GS.prefill_big_chunk(8192, 8192 + GS.PF_TAIL_ROWS + 1, be=be) == 8192
    assert GS.prefill_big_chunk(2048, 8196, be=be) == 2048            # a memory-tight fixed-rows chunk is not raised
    monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(0.5 * 2 ** 30))
    assert GS.prefill_big_chunk(8192, 8196, be=be) == 8192
