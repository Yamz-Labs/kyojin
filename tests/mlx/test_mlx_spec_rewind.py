"""MLX in-place rewind + the production lone wave (MlxEngine -> Wave lone, tools/mac_spec_wave.serve_lone) on tiny shapes (CPU-safe, no pack): swa rewind_state / rewind_mla vs the state of a run over the kept rows only, and the spec driver
(n-gram drafts, depth 4, fixed-depth rounds: KYOJIN_SPEC_GATE=0) producing exactly the plain greedy tokens through a toy executor built from the REAL swa_pool / MLA blocks."""
import importlib.util
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
os.environ["KYOJIN_MAC_SPEC"] = "1"
mx.set_default_device(mx.cpu)                      # tiny shapes, exact fp32 matmul, and the GPU stays free
from kyojin_core.backends import mlx_swa_pool as sp
from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV, mla_graph, rewind_mla
from kyojin_core.backends.mlx_stepper import Stepper
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import rewind_state

_spec = importlib.util.spec_from_file_location("mac_spec_wave", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "mac_spec_wave.py"))
WAVE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WAVE)


def serve(st, ids, n, drafter=None, depth=4, **kw):
    """ONE greedy request through the production lone wave (MlxEngine -> Wave(engine, 1, lone=True)) with fixed-depth rounds (the measured gate off) ->
    (tokens, counters named as the old driver's stats(): rounds / drafted / accepted / rewinds / replays, the SimpleNamespace result)"""
    from kyojin_core.spec.drafters import CopyDrafter
    old = os.environ.get("KYOJIN_SPEC_GATE")
    os.environ["KYOJIN_SPEC_GATE"] = "0"
    try:
        r = WAVE.serve_lone(st, ids, n, CopyDrafter() if drafter is None else drafter, depth, **kw)
    finally:
        if old is None:
            os.environ.pop("KYOJIN_SPEC_GATE", None)
        else:
            os.environ["KYOJIN_SPEC_GATE"] = old
    assert r.reason == "length" and r.n == len(r.fed), (r.reason, r.n, len(r.fed))      # the state the next request reuses is exactly what was fed
    return r.tokens, WAVE.spec_counts(r), r


H, HD, RD, W, RATIO, D, V = 2, 16, 4, 8, 8, 12, 32
A = dict(n_head=H, head_dim=HD, rope_dim=RD, window=W, ratio=RATIO, eps=1e-6, base=10000.0, yarn=None)
rng = np.random.default_rng(1)
WT = dict(sinks=mx.array(rng.normal(size=H).astype(np.float32)), ckv=mx.array((rng.normal(size=(HD, D)) / 4).astype(np.float32)), cgate=mx.array((rng.normal(size=(HD, D)) / 4).astype(np.float32)),
          cape=mx.array(rng.normal(size=(RATIO, HD)).astype(np.float32)), cnorm=mx.array((1 + rng.normal(size=HD) / 10).astype(np.float32)))
N = 40
Q = mx.array(rng.normal(size=(N, H * HD)).astype(np.float32))
KV = mx.array(rng.normal(size=(N, HD)).astype(np.float32))
X = mx.array(rng.normal(size=(N, D)).astype(np.float32))
BE = sp.MlxSwaPool()


def call(st, a, b):
    o = BE.attn_swa_pool(Q[a:b], KV[a:b], X[a:b], mx.arange(a, b, dtype=mx.int32), state=st, **A, **WT)
    mx.eval(o, st)
    return o


def same(s1, s2, keys=("wk", "wpos", "pk", "ps", "pool")):
    for k in keys:
        np.testing.assert_allclose(np.array(s1[k]), np.array(s2[k]), atol=1e-5, rtol=1e-5, err_msg=k)


@pytest.mark.parametrize("p0,T,keep", [(10, 5, 1), (10, 5, 3), (11, 5, 2), (13, 6, 4), (3, 8, 7), (9, 1, 1), (14, 8, 2), (7, 8, 1), (15, 8, 8), (22, 8, 3)])
def test_rewind_swa_equals_kept_rows(p0, T, keep):
    st = {}
    call(st, 0, p0)                                   # prefill (T > 8 possible)
    snap = dict(st)
    call(st, p0, p0 + T)                              # verify pass
    assert rewind_state(get_ops("mlx"), st, snap, keep)
    ref = {}
    call(ref, 0, p0)
    call(ref, p0, p0 + keep)
    same(st, ref)
    # and the next rows read the rewound state like the reference
    o1, o2 = call(st, p0 + keep, p0 + keep + 3), call(ref, p0 + keep, p0 + keep + 3)
    np.testing.assert_allclose(np.array(o1), np.array(o2), atol=1e-4, rtol=1e-4)


def test_rewind_mla_growing_and_fixed():
    kw = dict(n_head=H, kv_lora=8, rope_dim=4, window=0, rope_base=1e4)
    kb, vb = mx.array(rng.normal(size=(H, 8, 6)).astype(np.float32)), mx.array(rng.normal(size=(H, 6, 8)).astype(np.float32))
    q = mx.array(rng.normal(size=(N, H * 10)).astype(np.float32))
    kva = mx.array(rng.normal(size=(N, 12)).astype(np.float32))
    for mk in (lambda: MlaKV(), lambda: FixedMlaKV(64)):
        st, ref = mk(), mk()
        for s, a, b in ((st, 0, 9), (st, 9, 14), (ref, 0, 9), (ref, 9, 11)):
            mla_graph(q[a:b], kva[a:b], mx.arange(a, b, dtype=mx.int32), k_b=kb, v_b=vb, state=s, **kw)
        assert rewind_mla(st, 9, 2)
        o1 = mla_graph(q[11:13], kva[11:13], mx.arange(11, 13, dtype=mx.int32), k_b=kb, v_b=vb, state=st, **kw)
        o2 = mla_graph(q[11:13], kva[11:13], mx.arange(11, 13, dtype=mx.int32), k_b=kb, v_b=vb, state=ref, **kw)
        np.testing.assert_allclose(np.array(o1), np.array(o2), atol=1e-4, rtol=1e-4)


class ToyEx:
    """tokens -> embedding -> swa_pool attention + MLA -> logits, state as a real graph would hold it"""
    def __init__(self, fixed):
        r = np.random.default_rng(7)
        self.E = mx.array(r.normal(size=(V, D)).astype(np.float32))
        self.Wq, self.Wkv = mx.array((r.normal(size=(D, H * HD)) / 3).astype(np.float32)), mx.array((r.normal(size=(D, HD)) / 3).astype(np.float32))
        self.Wm, self.Wo = mx.array((r.normal(size=(D, H * 10)) / 3).astype(np.float32)), mx.array((r.normal(size=(D, 12)) / 3).astype(np.float32))
        self.Wl = mx.array(r.normal(size=(H * HD + H * 6, V)).astype(np.float32))
        self.kb, self.vb = mx.array(r.normal(size=(H, 8, 6)).astype(np.float32)), mx.array(r.normal(size=(H, 6, 8)).astype(np.float32))
        self.state = {"kv0": {}, "kv1": FixedMlaKV(256) if fixed else MlaKV()}
        self.hook = None

    def run(self, tokens, pos, head_rows="last"):
        x = self.E[tokens]
        a = BE.attn_swa_pool(x @ self.Wq, x @ self.Wkv, x, pos, state=self.state["kv0"], **A, **WT)
        m = mla_graph(x @ self.Wm, x @ self.Wo, pos, n_head=H, kv_lora=8, rope_dim=4, window=0, rope_base=1e4, k_b=self.kb, v_b=self.vb, state=self.state["kv1"])
        lg = mx.concatenate([a, m], -1) @ self.Wl
        return {"logits": lg if head_rows == "all" else lg[-1:]}


def plain(fixed, ids, n):
    st = Stepper(ToyEx(fixed), chunk=7, compile=False)
    lg = st.prefill(ids)
    nxt, out = int(mx.argmax(lg[-1]).item()), []
    for _ in range(n):
        out.append(nxt)
        nxt = int(mx.argmax(st.step([nxt])[-1]).item())
    return out


@pytest.mark.parametrize("fixed", [True, False])
def test_spec_equals_plain(fixed):
    ids = [3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7]
    ref = plain(fixed, ids, 40)
    out, s, _ = serve(Stepper(ToyEx(fixed), chunk=7, compile=False), ids, 40)
    assert out == ref
    assert s["replays"] == 0 and s["drafted"] > 0, s
    print(s)


def test_spec_compiled_steps_equal_plain():
    """Stepper(compile=True): the recorded rows live in the compiled state tree; still identical to plain greedy and with at least one in-place rewind"""
    ids = [3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7, 11, 3, 5, 7]
    ref = plain(True, ids, 40)
    out, s, _ = serve(Stepper(ToyEx(True), chunk=7, compile=True), ids, 40)
    assert out == ref
    assert s["rewinds"] > 0 and s["replays"] == 0


def test_flag_default_on_and_off_switches(monkeypatch):
    from kyojin_core.server import mlx_meta                       # copies of earlier text are the headless default; both load-time switches kill them
    for k in ("KYOJIN_MAC_SPEC", "KYOJIN_SPEC", "KYOJIN_SPEC_HEAD", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_DEPTH"):
        monkeypatch.delenv(k, raising=False)

    def bind():
        return mlx_meta._bind_drafter("/absent", {"model_type": "x"}, None, None, set(), 64, log=lambda m: None)
    b, copy_only = bind()
    assert copy_only and b.head is None and b.new().copy_only
    for k in ("KYOJIN_MAC_SPEC", "KYOJIN_SPEC"):
        monkeypatch.setenv(k, "0")
        assert bind() == (None, False)
        monkeypatch.delenv(k)
    monkeypatch.setenv("KYOJIN_SPEC", "1")                        # the live "on": still copies only
    assert bind()[1]
    monkeypatch.setenv("KYOJIN_SPEC", "lookup")
    b, copy_only = bind()
    assert b is not None and not copy_only


def test_swa_state_is_not_retained_after_its_session():
    """the rewind registry must not hold the state: its ring and pool would outlive the request"""
    st = {}
    before = sys.getrefcount(st)
    call(st, 0, 10)
    assert "wk" in st and sys.getrefcount(st) == before
