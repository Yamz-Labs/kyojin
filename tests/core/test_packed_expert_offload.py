# SPDX-License-Identifier: MIT
"""graph/expert_offload: experts paged from disk give the bits of the resident stack, on every backend."""
import numpy as np
import pytest

from kyojin_core.graph import expert_offload as OF, packed_experts as PX
from kyojin_core.graph.ops import get_ops

E, H, FF, K = 16, 128, 64, 4


def _port(lib):
    if lib == "mlx":
        pytest.importorskip("mlx.core")
        from kyojin_core.backends.mlx_moe_experts import MlxPacked
        return MlxPacked, None
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a cuda / rocm device")
    from kyojin_core.backends.modelopt_moe import TorchPacked
    return TorchPacked, "cuda"


def _pair(o, dev, lib, seed, factor=True):
    """an NVFP4 (gate_up, down) pair: random nibbles, scales in a sane exponent range"""
    rng, out = np.random.default_rng(seed), []
    for n, k in ((2 * FF, H), (H, FF)):
        q = rng.integers(0, 256, (E, n, k // 2), dtype=np.uint8)
        s = rng.integers(0x18, 0x30, (E, n, k // 16), dtype=np.uint8)
        f = o.put(rng.uniform(0.5, 1.5, E).astype(np.float32), dev) if factor else None
        out.append(PX.PackedExperts(o.put(q.view("<u4") if lib == "mlx" else q, dev), o.put(s, dev), "nvfp4", f))
    return out


def _inputs(o, dev, T, seed):
    rng = np.random.default_rng(seed)
    return (o.put(rng.standard_normal((T, H)).astype(np.float32), dev), o.put(np.stack([rng.permutation(E)[:K] for _ in range(T)]).astype(np.int32), dev),
            o.put(rng.uniform(0.1, 1.0, (T, K)).astype(np.float32), dev))


KW = dict(act="swiglu", clamp=7.0, n_expert=E)


@pytest.mark.parametrize("lib", ["mlx", "torch"])
@pytest.mark.parametrize("T", [1, 3, 40])
@pytest.mark.parametrize("factor", [True, False])
def test_offload_equals_resident(tmp_path, monkeypatch, lib, T, factor):
    port, dev = _port(lib)
    o = get_ops(lib)
    calls = [_inputs(o, dev, T, 10 + i) for i in range(3)]
    gu, dn = _pair(o, dev, lib, 1, factor)
    want = [o.host(PX.run(port(), *c, gate_up=gu, down=dn, **KW)) for c in calls]
    assert all(np.isfinite(w).all() and np.abs(w).max() > 0 for w in want)
    monkeypatch.setenv(OF.ENV, "1")
    monkeypatch.setenv(OF.ENV + "_DIR", str(tmp_path))
    for c, w in zip(calls, want):
        assert np.array_equal(o.host(PX.run(port(), *c, gate_up=gu, down=dn, **KW)), w)
    assert gu.q is None and dn.scales is None and gu.offloaded.cache.stats.misses > 0        # the resident arrays are gone


@pytest.mark.parametrize("lib", ["mlx", "torch"])
def test_small_cache_evicts_and_splits_rows(tmp_path, monkeypatch, lib):
    port, dev = _port(lib)
    o = get_ops(lib)
    if lib == "mlx":
        import mlx.core as mx
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
    try:
        gu, dn = _pair(o, dev, lib, 2)
        calls = [_inputs(o, dev, 12, 20 + i) for i in range(4)]                             # 12 rows touch > 6 experts: split by rows
        size = sum(a.nbytes for st in (gu, dn) for a in st.arrays()) // E
        off = OF.OffloadedPair(o, gu, dn, str(tmp_path / "x"), 6 * size)                    # 6 of 16 experts resident, K = 4 per token
        for x, sel, w in calls:
            cuts = []

            def op(x_, *a, **k):
                cuts.append(int(x_.shape[0]))
                return PX._run(port(), x_, *a, **k)

            got, lo, want = o.host(off.run(op, x, sel, w, act="swiglu")), 0, []
            for n in cuts:                                                                  # the resident stacks on the same row cuts
                want.append(o.host(PX._run(port(), x[lo:lo + n], sel[lo:lo + n], w[lo:lo + n], act="swiglu", gate_up=gu, down=dn)))
                lo += n
            assert lo == 12 and len(cuts) > 1 and np.array_equal(got, np.concatenate(want))
        st = off.cache.stats
        assert st.evictions > 0 and st.misses > 0 and off.cache.resident_bytes <= 6 * size
    finally:
        if lib == "mlx":
            mx.set_default_device(prev)


def test_directory_is_required(monkeypatch):
    monkeypatch.delenv(OF.ENV + "_DIR", raising=False)
    with pytest.raises(ValueError, match="_DIR"):
        OF.of(None, PX.PackedExperts(None, None, "nvfp4", shape=(1, 2, 32)), None)


def test_capture_is_refused(monkeypatch):
    from types import SimpleNamespace as NS

    from kyojin_core.graph.moe_plan import plan_experts
    st = PX.PackedExperts(None, None, "nvfp4", shape=(1, 2, 32))
    g = NS(nodes=[NS(block="moe_experts", weights={"gate_up": "a", "down": "b"}, params={})])
    assert plan_experts(g, lambda n: st, blocks=("moe_experts",))[0]
    monkeypatch.setenv(OF.ENV, "1")
    assert not plan_experts(g, lambda n: st, blocks=("moe_experts",))[0]
