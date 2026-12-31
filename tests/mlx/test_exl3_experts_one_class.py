"""D1: ONE EXL3 routed-expert class on MLX (backends/mlx_exl3.Exl3MlxExperts), bound by format for every family. CPU, no kernel runs:
- the family resolver (per-expert parts, stacked on first use) and the generic binder (pread stacks, weights/pack_bind) give the same Stacks
  and build the same MoeGather (activation, coefficients, limit, fake quant) for an ERNIE layer: same bits by construction;
- the dispatch is one formula of the geometry: default = the served ERNIE dispatch (prefill from 8 rows, gather calls of MAX_PAIRS // k rows),
  mlx_exact_rows' floor 9 and PIN_ROWS apply to every family, the env knobs reproduce the former generic binding (16 / 0.5 E/k / 16)."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import exl3_experts as XE  # noqa: E402
from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts  # noqa: E402

@pytest.fixture(autouse=True)
def clean(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(Exl3MlxExperts, "PIN_ROWS", None)
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 8)
    monkeypatch.setattr(Exl3MlxExperts, "PF_SCALE", 0.0)
    monkeypatch.setattr(Exl3MlxExperts, "GATHER_STEP", None)


class Rec:
    """records every MoeGather built and every call (rows, kind)"""
    def __init__(self):
        self.built, self.calls = [], []
        rec = self

        class Gather:
            pin_rows = None

            def __init__(self, g, u, d, topk, **kw):
                self.stacks, self.topk, self.kw = (g, u, d), topk, kw
                rec.built.append(self)

            def __call__(self, x, ids, w, fq8=False, max_pairs=None, out_dtype=None):
                rec.calls.append(("g", int(x.shape[0]), fq8, self.pin_rows))
                return mx.zeros((x.shape[0], x.shape[1]), mx.float32)

            def prefill(self, x, ids, w):
                rec.calls.append(("p", int(x.shape[0])))
                return mx.zeros((x.shape[0], x.shape[1]), mx.float32)
        self.mod = types.SimpleNamespace(MoeGather=Gather, MAX_PAIRS=256, MAX_PAIRS_BIG=1024)


@pytest.fixture
def rec(monkeypatch):
    r = Rec()
    real = XE.load_mlx_kernel

    def km(m):
        if m == "moe":
            return r.mod
        if m == "metal_src":
            return types.SimpleNamespace()                                   # no situ_ab: alpha = beta, beta = linear_beta (as served)
        return real(m)
    monkeypatch.setattr(XE, "load_mlx_kernel", km)
    return r


def stacked(E=512):
    st = types.SimpleNamespace(kt=1, nt=1, cb="mul1")
    return Exl3MlxExperts(stacks={"gate": st, "up": st, "down": st}, n_expert=E)


def run(ex, T, k=10, **kw):
    x = mx.zeros((T, 16), mx.float16)
    sel, w = mx.zeros((T, k), mx.int32), mx.ones((T, k), mx.float32)
    return ex(x, sel, w, **kw)


def test_default_dispatch_is_the_served_ernie_one(rec):
    ex = stacked()
    run(ex, 25, act="situ", beta=4.0, linear_beta=25.0)
    assert rec.calls == [("g", 25, False, None)]                               # one gather call (MAX_PAIRS // 10 = 25)
    rec.calls.clear()
    run(ex, 26, act="situ", beta=4.0, linear_beta=25.0)
    assert rec.calls == [("p", 26)]
    assert Exl3MlxExperts.pf_rows(512, 10) == 26 and Exl3MlxExperts.gather_step(10) == 102


def test_former_generic_binding_and_exact_floor(rec, monkeypatch):
    ex = stacked()
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 16)
    monkeypatch.setattr(Exl3MlxExperts, "PF_SCALE", 0.5)
    monkeypatch.setattr(Exl3MlxExperts, "GATHER_STEP", 16)
    assert Exl3MlxExperts.pf_rows(512, 10) == 26 and Exl3MlxExperts.pf_rows(256, 8) == 33 and Exl3MlxExperts.gather_step(10) == 16
    run(ex, 20, act="swiglu")
    assert [c[:2] for c in rec.calls] == [("g", 16), ("g", 4)]
    rec.calls.clear()
    run(ex, 26, act="swiglu")
    assert rec.calls == [("p", 26)]
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 8)
    monkeypatch.setattr(Exl3MlxExperts, "PF_SCALE", 0.0)
    monkeypatch.setattr(Exl3MlxExperts, "GATHER_STEP", None)
    from kyojin_core.backends import mlx_exact_rows
    with mlx_exact_rows.scope():                                              # the verify scope: 8 rows stay on the gather path, k-split pinned to 1 row
        rec.calls.clear()
        run(ex, 8, act="swiglu")
        assert rec.calls == [("g", 8, False, 1)]
    rec.calls.clear()
    run(ex, 26, act="swiglu")
    assert rec.calls == [("p", 26)]


def test_one_moegather_per_activation_with_the_right_arguments(rec):
    ex = stacked()
    run(ex, 2, act="swiglu_clamp", clamp=10.0)
    run(ex, 2, act="situ", beta=4.0, linear_beta=25.0)
    run(ex, 3, act="situ", beta=4.0, linear_beta=25.0)                        # same key: no new MoeGather
    assert [(b.topk, b.kw["act"], b.kw["limit"], b.kw["alpha"], b.kw["beta"], b.kw["wpre"], b.kw["fq"]) for b in rec.built] == [
        (10, "swiglu", 10.0, 1.0, 0.0, False, False), (10, "situ", 1e30, 4.0, 25.0, False, False)]
    fq = Exl3MlxExperts(stacks={"gate": 1, "up": 1, "down": 1}, n_expert=256, fq_in=True)
    rec.calls.clear()
    run(fq, 3, k=6, act="swiglu_clamp", clamp=10.0)
    assert rec.built[-1].kw["wpre"] and rec.built[-1].kw["fq"] and rec.calls == [("g", 3, True, None)]


def test_family_call_without_act_is_situ_with_the_constructor_coefficients(rec):
    st = types.SimpleNamespace(kt=1, nt=1, cb="mul1")
    ex = Exl3MlxExperts({"w1": {0: 0}, "w3": {0: 0}, "w2": {0: 0}}, 4.0, 25.0)
    ex.stacks = {"gate": st, "up": st, "down": st}                             # already stacked (stack_experts is a Metal-free numpy pack, tested below)
    run(ex, 3)
    b = rec.built[-1]
    assert (b.kw["act"], b.kw["alpha"], b.kw["beta"], b.kw["limit"]) == ("situ", 4.0, 25.0, 1e30)


def test_family_and_generic_binders_build_the_same_stacks(tmp_path, monkeypatch):
    """the ERNIE resolver stacks its per-expert parts (exl3_moe_experts.stack_experts); the generic binder preads them (pack_bind): same words,
    offsets, K, suh, svh, tile counts and codebook, so the same MoeGather input"""
    from kyojin_core.graph import config_strict
    monkeypatch.setattr(config_strict, "RANGE_CHECKS", False)
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    from tests.ernie55.hf_pack import write_pack
    from tests.ernie55.test_table_generic import _Rec
    d = str(tmp_path)
    write_pack(d)
    old = HcHybridExl3Weights(d, backend="mlx", linear=_Rec)
    new = MlxPackWeights(d, family="ernie5_5_moe", exl3_factory=_Rec)
    for L in ("layers.1", "layers.3", "mtp.0"):
        a = old(f"{L}.moe.experts.gate.weight")
        b = new(f"{L}.moe.experts.gate.weight")
        assert type(a) is Exl3MlxExperts and isinstance(b, Exl3MlxExperts) and a.n_expert == b.n_expert
        sa, sb = a._stacked(), b._stacked()
        for p in ("gate", "up", "down"):
            x, y = sa[p], sb[p]
            assert (x.kt, x.nt, x.cb) == (y.kt, y.nt, y.cb), (L, p)
            for f in ("words", "offset", "k", "suh", "svh"):
                u, v = np.array(getattr(x, f)), np.array(getattr(y, f))
                assert u.dtype == v.dtype and u.shape == v.shape and np.array_equal(u, v), (L, p, f)
        assert (a.beta, a.lb, a.fq_in) == (float(old.cfg["activation_situ_beta"]), float(old.cfg["activation_situ_linear_beta"]), False)
        assert b.fq_in is False


def test_geglu_has_no_fused_kernel_and_runs_expert_by_expert(rec):
    """a gated activation without a gather kernel goes one expert at a time, as on the torch backends, at decode and prompt row counts"""
    rs = np.random.RandomState(0)
    W = {r: rs.normal(0, 0.3, (4, 16, 16)).astype(np.float32) for r in ("w1", "w3", "w2")}
    ex = Exl3MlxExperts({r: dict.fromkeys(range(4), 0) for r in W}, 0.0, 0.0, mm=lambda r, e, x: x.astype(mx.float32) @ mx.array(W[r][e]).T)
    for T in (3, 40):
        x, sel = rs.normal(0, 1, (T, 16)).astype(np.float32), rs.randint(0, 4, (T, 2))
        w = rs.uniform(0.1, 1, (T, 2)).astype(np.float32)
        y = np.array(ex(mx.array(x), mx.array(sel.astype(np.int32)), mx.array(w), act="geglu", beta=0.0, linear_beta=0.0))
        gelu = lambda v: 0.5 * v * (1 + np.tanh((2 / np.pi) ** 0.5 * (v + 0.044715 * v ** 3)))   # noqa: E731
        ref = np.stack([sum(w[t, j] * (W["w2"][e] @ (gelu(W["w1"][e] @ x[t]) * (W["w3"][e] @ x[t]))) for j, e in enumerate(sel[t])) for t in range(T)])
        assert np.abs(y - ref).max() < 5e-3 * np.abs(ref).max()
    assert not rec.calls
