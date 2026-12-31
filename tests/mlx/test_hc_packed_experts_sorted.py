"""weights/hc_hybrid_hf.PackedExperts (MLX, all experts of a layer mxfp4-packed): from SORT_MIN slots the slots are grouped by expert and
gather_qmm runs sorted (grouped GEMM) - before, every (row, expert) slot was its own 1-row GEMV (Mac 1024-row prefill: 55.7 -> 10.9 ms per
layer). The sorted path returns the per-slot result (accumulation order only); fewer slots keep the per-slot path."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_moe_experts import SORT_MIN
from kyojin_core.backends.mlx_pack_backend import PackedExperts

E, K, N, k = 16, 64, 128, 4


def _experts():
    rng = np.random.default_rng(1)
    pe = PackedExperts.__new__(PackedExperts)
    pe.beta, pe.lb = 8.0, 8.0
    pe.W, pe.S = {}, {}
    for w, (n, kk) in (("w1", (N, K)), ("w3", (N, K)), ("w2", (K, N))):
        pe.W[w] = mx.array(rng.integers(0, 2 ** 32, size=(E, n, kk // 8), dtype=np.uint32))
        pe.S[w] = mx.array(rng.integers(118, 124, size=(E, n, kk // 32), dtype=np.uint8))
    return pe, rng


def _per_slot(pe, x, sel, w):
    """The per-slot maths, one expert slot at a time (dequantised weights, fp32)."""
    out = np.zeros((x.shape[0], K), np.float32)
    deq = {m: np.array(mx.dequantize(pe.W[m], pe.S[m], group_size=32, bits=4, mode="mxfp4").astype(mx.float32)) for m in pe.W}
    xs, ss, ws = np.array(x.astype(mx.float32)), np.array(sel), np.array(w)
    for t in range(x.shape[0]):
        for j in range(k):
            e = ss[t, j]
            g, u = deq["w1"][e] @ xs[t], deq["w3"][e] @ xs[t]
            a = pe.beta * np.tanh(g / pe.beta) / (1 + np.exp(-g)) * (pe.lb * np.tanh(u / pe.lb))
            out[t] += ws[t, j] * (deq["w2"][e] @ a)
    return out


@pytest.mark.parametrize("T", [2, SORT_MIN // k + 3])
def test_packed_experts_sorts_slots_from_sort_min_and_keeps_the_result(T, monkeypatch):
    pe, rng = _experts()
    x = mx.array(rng.standard_normal((T, K)).astype(np.float32))
    sel = mx.array(np.stack([rng.choice(E, k, replace=False) for _ in range(T)]).astype(np.int32))
    w = mx.softmax(mx.array(rng.standard_normal((T, k)).astype(np.float32)), axis=-1)
    seen = []
    real = mx.gather_qmm

    def spy(*a, **kw):
        seen.append(bool(kw.get("sorted_indices", False)))
        return real(*a, **kw)

    monkeypatch.setattr(mx, "gather_qmm", spy)
    out = np.array(pe(x, sel, w).astype(mx.float32))
    assert seen == [T * k >= SORT_MIN] * 3                       # w1, w3, w2: grouped by expert exactly from SORT_MIN slots
    ref = _per_slot(pe, x, sel, w)
    assert np.abs(out - ref).max() <= 2e-3 * (np.abs(ref).max() + 1e-6)
