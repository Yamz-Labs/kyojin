"""Per-row verify records (state_iface REC: KDA _hrec / _srec, kpool, ...) are armed only by the verify that reads them: a plain batched slot
holds none, the admission guard does not count them as fixed decode state, spec_fits_delta sizes them, and a disarm + re-arm recaptures."""
from __future__ import annotations

from kyojin_core.engine.state_iface import SlotHead
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import state_iface as si


def _kda(h=2, dk=4, dv=4, c=8):
    return {"hist": torch.zeros(3, c), "S": torch.zeros(h, dk, dv)}


def test_arm_bytes_disarm_rec_keys():
    st = _kda()
    states = {"kda0": st, "kv": {"k": torch.zeros(4, 2), "n": 0}}
    from kyojin_core.spec.kda_rec import xrec_width
    H, DK, DV = st["S"].shape
    need = lambda r: r * st["hist"].numel() * 4 + st["S"].numel() * 4 + r * xrec_width(H, DK, DV) * 4   # S0 once + per-row inputs, not S per row
    assert si.arm_bytes(states, 8) == need(8)
    assert si.rec_keys(st) == ("_hrec", "_srec", "_xrec") and si.rec_keys(states["kv"]) == ()
    assert si.arm_states(states, 8) == 1
    assert si.arm_bytes(states, 8) == 0 and si.arm_bytes(states, 9) == need(9)
    assert st["_srec"].shape[0] == 1 and st["_xrec"].shape == (8, xrec_width(H, DK, DV))
    assert si.disarm_states(states) == 1
    assert set(st) == {"hist", "S"}
    assert si.disarm_states(states) == 0
    assert si.arm_bytes(states, 8) == need(8)


def test_graph_key_changes_on_rearm():
    from kyojin_core.backends.cuda.graph_decode import _state_caps
    st = _kda()
    states = {"kda0": st}
    si.arm_states(states, 4)
    k0 = _state_caps(states)
    keep = st["_srec"]                                               # hold the old buffer: the re-arm cannot reuse its address
    si.disarm_states(states)
    assert _state_caps(states) != k0
    si.arm_states(states, 4)
    assert st["_srec"].data_ptr() != keep.data_ptr()
    assert _state_caps(states) != k0                                 # same rows, new buffer: a captured graph must not replay the old pointer


def _eng_ns(sess):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    ns = types.SimpleNamespace(pool=types.SimpleNamespace(sess=sess), _bs=None)
    for name in ("_kv_rows", "_disarm", "_spec_drop", "_drop_bs", "_empty_cache", "_mark_dead"):
        setattr(ns, name, types.MethodType(getattr(BatchGraphEngine, name), ns))
    ns._bs_no_fit, ns._dead_gen = None, 0
    return ns


def test_kv_rows_fixed_excludes_records():
    st = _kda()
    ex = types.SimpleNamespace(state={"kda0": st})
    eng = _eng_ns({1: {"ex": ex}})
    fixed0 = eng._kv_rows(1)[2]
    si.arm_states(ex.state, 8)
    assert eng._kv_rows(1)[2] == fixed0                              # an armed slot does not charge every queued request ~1 GiB (GLM) more


def test_spec_drop_disarms_batch_slots():
    st1, st2 = _kda(), _kda()
    ex1, ex2 = types.SimpleNamespace(state={"a": st1}), types.SimpleNamespace(state={"a": st2})
    eng = _eng_ns({1: {"ex": ex1}, 2: {"ex": ex2}})
    si.arm_states(ex1.state, 4)
    si.arm_states(ex2.state, 4)
    eng._bs = {"sids": (1,)}
    eng._spec_drop()
    assert eng._bs is None and "_srec" not in st1
    assert "_srec" in st2                                            # not in the dropped verify set: untouched


@pytest.mark.parametrize("live, room, kept", [(True, 1 << 20, True), (False, 1 << 20, False), (True, 16, False)])
def test_the_records_the_session_s_own_graphs_read_stay(monkeypatch, live, room, kept):
    """freed at the end of an answer, they come back elsewhere and every width is captured again in the next one; large ones are freed all the same"""
    st = _kda()
    ex = types.SimpleNamespace(state={"a": st})
    eng = _eng_ns({1: {"ex": ex, "gspec": types.SimpleNamespace(ex=ex, _g={1: types.SimpleNamespace(live=lambda: live)})}})
    eng.KEEP_RECORDS = 1.0
    monkeypatch.setattr("kyojin_core.backends.caps.alloc_free_bytes", lambda dev: room)
    si.arm_states(ex.state, 4)
    at = st["_srec"].data_ptr()
    eng._disarm(1)
    assert ("_srec" in st) == kept and (not kept or st["_srec"].data_ptr() == at)


def test_init_slot_dr_does_not_arm(monkeypatch):
    """the drafter attach (admission) leaves the state unarmed: only a batched verify (_step_batch_spec) arms it"""
    from kyojin_core.server import batch_engine as be
    from kyojin_core.spec import batch_spec as bs_mod
    from kyojin_core.backends.cuda import graph_decode as gd_mod
    calls = []
    monkeypatch.setattr(si, "arm_states", lambda *a, **k: calls.append(a) or 1)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **k: True)
    monkeypatch.setattr(gd_mod, "reserve", lambda *a, **k: None)

    class Dr(SlotHead):
        m, depth = object(), 3

        def pending(self):
            return None

        def reset(self, ids):
            self.ids = list(ids)

    st = _kda()
    ex = types.SimpleNamespace(state={"a": st})
    pool = types.SimpleNamespace(sess={1: {"ex": ex, "pos": 3}}, spec_head=(Dr, []), _batch_spec_ok=lambda: True, g=None, arena_holds=lambda rows: ())
    eng = be.BatchGraphEngine.__new__(be.BatchGraphEngine)
    eng.pool, eng.ctx, eng.reserve_ahead, eng.stats = pool, 64, 16, {"batch_spec_no_drafter": 0, "batch_spec_off": 0}
    s = types.SimpleNamespace(ids=[1, 2, 3], max_new=8, n_gen=0)
    sl = types.SimpleNamespace(sid=1, s=s, pick=None, dr=None)
    eng._feed = lambda s: s.ids
    eng._init_slot_dr(sl, cached=0)
    assert isinstance(sl.dr, Dr)
    assert calls == [] and "_srec" not in st


def _kda_call(st, x, heads=2, dk=4, dv=4, conv_k=4):
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.rec_rows import delta_rows
    mixed, z, beta, g, conv, o_norm = x
    return delta_rows(TorchRef(), (mixed, z, g, beta), st, n_k=heads, n_v=heads, dk=dk, dv=dv, conv_k=conv_k, eps=1e-6, conv=conv, norm=o_norm,
                      gate_act="sigmoid", dtype=torch.float32)


def _rows(T, heads=2, dk=4, dv=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    C = heads * (2 * dk + dv)
    r = lambda *sh: torch.randn(*sh, generator=gen)
    return [r(T, C), r(T, heads, dv), torch.sigmoid(r(T, heads)), (-torch.rand(T, heads, dk, generator=gen)).to(torch.bfloat16)]


def _sl(rows, a, b, fixed):
    return tuple(t[a:b] for t in rows) + fixed


@pytest.mark.parametrize("keep", [1, 3, 5])
def test_kda_rewind_by_replay_matches_a_call_of_keep_rows(keep):
    """an armed verify of T rows rewound to `keep` (S0 + input rows replayed) == the state a call of the first `keep` rows leaves: the conv
    history bitwise; outputs and S to fp32 rounding (the projections / conv before the recurrence run over T vs keep rows, and some CPU
    kernels round by width: x86 torch 2.11 differs by <= 2e-7, Apple CPU is bitwise); the next rows decode the same from both. The
    replay-vs-record bitwise proof is the GPU test tests/backends/test_kda_replay_triton.py."""
    heads, dk, dv, ck = 2, 4, 4, 4
    C = heads * (2 * dk + dv)
    gen = torch.Generator().manual_seed(1)
    fixed = (torch.randn(C, ck, generator=gen), torch.randn(dv, generator=gen))
    pre, ver, nxt = _rows(5, seed=2), _rows(6, seed=3), _rows(2, seed=4)
    a = {}
    _kda_call(a, _sl(pre, 0, 5, fixed))
    b = {k: v.clone() for k, v in a.items()}
    si.arm_states({"x": a}, 8)
    snap = si.KdaRecurrent().snapshot_light(a)
    ya = _kda_call(a, _sl(ver, 0, 6, fixed))
    assert si.KdaRecurrent().rewind_rows(a, snap, keep, 6)
    yb = _kda_call(b, _sl(ver, 0, keep, fixed))
    close = dict(rtol=1e-5, atol=1e-6)
    assert torch.equal(a["hist"], b["hist"])
    assert torch.allclose(ya[:keep], yb, **close)
    assert torch.allclose(a["S"], b["S"], **close)
    assert torch.allclose(_kda_call(a, _sl(nxt, 0, 2, fixed)), _kda_call(b, _sl(nxt, 0, 2, fixed)), **close)
