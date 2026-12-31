"""Zero-sync skew-adaptive MoE dispatch (KYOJIN_MOE_AUTO_SKEW / Exl3MlxExperts.AUTO_SKEW)."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import exl3_experts as XE  # noqa: E402
from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts  # noqa: E402


class _Rec:
    def __init__(self, pf_active=None):
        self.calls = []
        self.ucount_calls = 0
        self.pf_active = pf_active
        rec = self

        class _PF:
            def __init__(self):
                self.last = {}

        class Gather:
            pin_rows = None

            def __init__(self, g, u, d, topk, **kw):
                self._pf = _PF()

            def __call__(self, x, ids, w, fq8=False, max_pairs=None, out_dtype=None):
                rec.calls.append(("g", int(x.shape[0])))
                return mx.zeros((x.shape[0], x.shape[1]), mx.float32)

            def prefill(self, x, ids, w):
                T = int(x.shape[0])
                rec.calls.append(("p", T))
                if rec.pf_active is not None:
                    self._pf.last = {"active": rec.pf_active, "pairs": T * int(ids.shape[1])}
                return mx.zeros((T, x.shape[1]), mx.float32)

        def count_unique(ids, experts):
            rec.ucount_calls += 1
            u = int(len(set(np.array(ids).tolist())))
            return mx.array([u], dtype=mx.uint32)

        self.moe = types.SimpleNamespace(MoeGather=Gather, MAX_PAIRS=256, MAX_PAIRS_BIG=1024, AUTO_SKEW=False)
        self.moe_sort = types.SimpleNamespace(count_unique=count_unique)


def _patch(monkeypatch, rec):
    real = XE.load_mlx_kernel

    def km(mod):
        if mod == "moe":
            return rec.moe
        if mod == "moe_sort":
            return rec.moe_sort
        return real(mod)

    monkeypatch.setattr(XE, "load_mlx_kernel", km)


def _ex(E=384):
    st = types.SimpleNamespace(kt=1, nt=1, cb="mul1")
    return Exl3MlxExperts(stacks={"gate": st, "up": st, "down": st}, n_expert=E)


def _run(ex, T, ids_np, k=6):
    x = mx.zeros((T, 16), mx.float16)
    sel = mx.array(ids_np, dtype=mx.int32)
    w = mx.ones((T, k), mx.float32)
    return ex(x, sel, w, act="swiglu")


def test_auto_skew_off_keeps_static_dispatch(monkeypatch):
    rec = _Rec()
    _patch(monkeypatch, rec)
    mx.set_default_device(mx.cpu)
    ex = _ex(384)
    # T=42, high skew (only 6 unique experts out of 252 pairs -> U/P = 0.024)
    ids = np.tile(np.arange(6, dtype=np.int32), (42, 1))
    _run(ex, 42, ids)
    _run(ex, 42, ids)
    assert rec.calls == [("g", 42), ("g", 42)]
    assert rec.ucount_calls == 0


def test_auto_skew_adapts_gather_to_prefill(monkeypatch):
    rec = _Rec(pf_active=6)
    _patch(monkeypatch, rec)
    mx.set_default_device(mx.cpu)
    rec.moe.AUTO_SKEW = True
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 24)
    ex = _ex(384)
    ids_hot = np.tile(np.arange(6, dtype=np.int32), (42, 1))  # U=6, P=252, U/P=0.024
    # Step 1: cold start uses static pf_rows (43) -> gather, schedules async u_count.
    _run(ex, 42, ids_hot)
    assert rec.calls[-1] == ("g", 42) and rec.ucount_calls == 1
    # Step 2: harvests U/P=0.024 <= 0.53 -> switches to prefill! No extra u_count in prefill.
    _run(ex, 42, ids_hot)
    assert rec.calls[-1] == ("p", 42) and rec.ucount_calls == 1
    # Step 3: stays in prefill via free MoePrefill.last.
    _run(ex, 42, ids_hot)
    assert rec.calls[-1] == ("p", 42) and rec.ucount_calls == 1


def test_auto_skew_adapts_prefill_to_gather(monkeypatch):
    rec = _Rec(pf_active=200)  # U=200, P=288 -> U/P = 0.694 > 0.53
    _patch(monkeypatch, rec)
    mx.set_default_device(mx.cpu)
    rec.moe.AUTO_SKEW = True
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 24)
    ex = _ex(384)
    ids_flat = np.arange(48 * 6, dtype=np.int32).reshape(48, 6) % 384
    # Step 1: cold start T=48 >= 43 -> prefill (populates last.active=200).
    _run(ex, 48, ids_flat)
    assert rec.calls[-1] == ("p", 48)
    # Step 2: harvests free last["active"]=200 -> U/P=0.694 > 0.53 -> switches to gather!
    _run(ex, 48, ids_flat)
    assert rec.calls[-1] == ("g", 48)


def test_auto_skew_pigeonhole_forces_prefill(monkeypatch):
    rec = _Rec()
    _patch(monkeypatch, rec)
    mx.set_default_device(mx.cpu)
    rec.moe.AUTO_SKEW = True
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 24)
    ex = _ex(384)
    # T=128, k=6 -> P=768; E/P = 384/768 = 0.50 <= 0.53 -> guaranteed prefill with zero u_count launch.
    ids = np.arange(128 * 6, dtype=np.int32).reshape(128, 6) % 384
    _run(ex, 128, ids)
    assert rec.calls == [("p", 128)] and rec.ucount_calls == 0


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel test")
def test_count_unique_metal_matches_numpy():
    from kyojin_core.ext.mlx import moe_sort as MS

    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(7)
    for E, P in [(384, 96), (384, 252), (384, 576)]:
        ids_np = rng.integers(0, E, size=(P,), dtype=np.int32)
        u = MS.count_unique(mx.array(ids_np), E)
        mx.eval(u)
        assert int(u.item()) == int(len(np.unique(ids_np)))
