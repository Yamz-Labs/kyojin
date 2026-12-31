"""Non-absorbed MLA prompt rows (graph/mla_forward.heads_prefill: per-head K / V built from the latent, one fused causal SDPA)
equal the score-tile path, fixed (FixedMlaKV) and growing (mla_graph) state, with / without sinks, first chunk and a chunk after 1100 context rows
(the "causal" mask must be aligned bottom-right). Windowed / masked layers never take it; DECOMP_MAX caps the key count. mx.cpu, fp32;
plus one GPU fp16 case at ERNIE-like head dims (fused SDPA kernel) against the absorbed SDPA path."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_mla as M  # noqa: E402
from kyojin_core.graph import mla_forward as F  # noqa: E402

H, KV, RD, NOPE, VD = 4, 8, 4, 6, 6


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


_REAL_ON = M._decomp_on


def _run(decomp, monkeypatch, fixed, sinks=False, window=0, masked=False, T=200, P=1100):
    monkeypatch.setattr(M, "_decomp_on", _REAL_ON if decomp else (lambda S: False))     # off: the absorbed SDPA / score-tile reference
    rng = np.random.default_rng(7)
    kb = mx.array(rng.normal(size=(H, KV, NOPE)).astype(np.float32) * 0.3)
    vb = mx.array(rng.normal(size=(H, VD, KV)).astype(np.float32) * 0.3)
    kw = dict(n_head=H, kv_lora=KV, rope_dim=RD, window=window, rope_base=1e4, k_b=kb, v_b=vb)
    if sinks:
        kw["sinks"] = mx.array(rng.normal(size=(H,)).astype(np.float32))
    st = M.new_state_fixed(P + T + 64)("kv0", {"kind": "kv", "kv_lora": KV}) if fixed else M.MlaKV()
    q0 = mx.array(rng.normal(size=(P, H * (NOPE + RD))).astype(np.float32)); kv0 = mx.array(rng.normal(size=(P, KV + RD)).astype(np.float32))
    M.mla_graph(q0, kv0, mx.arange(P, dtype=mx.int32), state=st, **kw)
    q = mx.array(rng.normal(size=(T, H * (NOPE + RD))).astype(np.float32)); kva = mx.array(rng.normal(size=(T, KV + RD)).astype(np.float32))
    allow = None
    if masked:
        allow = mx.array(rng.random((1, 1, T, P + T)) > 0.2) | mx.eye(T, P + T, P, dtype=mx.bool_)
    return np.array(M.mla_graph(q, kva, mx.arange(P, P + T, dtype=mx.int32), allow, masked=masked, state=st, **kw))


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("sinks", [False, True])
def test_decomp_equals_score_tiles(fixed, sinks, monkeypatch):
    a, b = _run(True, monkeypatch, fixed, sinks), _run(False, monkeypatch, fixed, sinks)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)


def test_first_chunk_from_empty_state(monkeypatch):
    for fixed in (False, True):
        a, b = _run(True, monkeypatch, fixed, True, P=16, T=120), _run(False, monkeypatch, fixed, True, P=16, T=120)
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)


def _count(monkeypatch):
    seen = []
    real = F.heads_prefill
    monkeypatch.setattr(F, "heads_prefill", lambda *a, **k: seen.append(1) or real(*a, **k))
    return seen


@pytest.mark.parametrize("kw, n_ctx", [(dict(window=300), 0), (dict(masked=True), 1)])
def test_windowed_or_masked_layers_keep_their_path(kw, n_ctx, monkeypatch):
    seen = _count(monkeypatch)
    for fixed in (False, True):
        seen.clear()
        _run(True, monkeypatch, fixed, **kw)
        assert len(seen) == n_ctx                                      # only the unmasked context chunk of a masked layer


def test_routing_and_cap(monkeypatch):
    seen = _count(monkeypatch)
    _run(True, monkeypatch, True)
    assert len(seen) == 2                                              # on: context chunk + query chunk
    seen.clear(); _run(False, monkeypatch, True)
    assert not seen
    monkeypatch.setattr(M, "DECOMP_MAX", 1200)
    seen.clear(); _run(True, monkeypatch, False)
    assert len(seen) == 1                                              # S = 1100 takes it, S = 1300 falls back to the absorbed SDPA
    assert M._decomp_on(1200) and not M._decomp_on(1201)


def test_default_cap():
    assert M._decomp_on(262144) and not M._decomp_on(262145)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")
@pytest.mark.parametrize("off", [0, 512])
def test_gpu_fp16_real_dims_match_absorbed(off):
    """ERNIE-like dims (H 64, kv_lora 512, rope 64, nope 192, vd 256) on the GPU fused SDPA, fp16: same as the absorbed SDPA path within fp16 noise."""
    mx.set_default_device(mx.gpu)
    h, r, p, nope, vd, T = 64, 512, 64, 192, 256, 384
    S = off + T
    rng = np.random.default_rng(3)
    f16 = lambda a: mx.array(a.astype(np.float32)).astype(mx.float16)  # noqa: E731
    q_nope, q_pe = f16(rng.normal(size=(1, h, T, nope)) * 0.5), f16(rng.normal(size=(1, h, T, p)) * 0.5)
    lat, kpe = f16(rng.normal(size=(S, r)) * 0.5), f16(rng.normal(size=(S, p)) * 0.5)
    kb, vb = f16(rng.normal(size=(h, r, nope)) * r ** -0.5), f16(rng.normal(size=(h, vd, r)) * r ** -0.5)
    sinks = mx.array(rng.normal(size=(h,)).astype(np.float32))
    scale = (nope + p) ** -0.5
    ref = M._sdpa_prefill(q_nope @ kb.swapaxes(-1, -2), q_pe, lat, kpe, off, sinks, scale).astype(mx.float16) @ vb.swapaxes(-1, -2)
    s = F.MlaStep(M._O, q_nope, q_pe, kb, vb, scale)
    s.lat, s.kpe = lat, kpe
    got, ref = F.heads_prefill(M._O, s, sinks), F.rows_out(ref, T)
    a, b = np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32))
    assert a.shape == b.shape == (T, h * vd)
    assert np.abs(a - b).max() <= 4e-3 * max(1.0, np.abs(b).max()) and np.abs(a - b).mean() <= 5e-5


@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("P,T,window", [(1100, 600, 300), (0, 700, 257), (900, 520, 2048)])
def test_window_rows_decompress_only_their_keys(P, T, window, fixed, sinks, monkeypatch):
    """many window rows on the GPU: the fused kernel with its window argument over the keys the rows can see, the fp32 values of the masked route"""
    from kyojin_core.backends.mlx_dense_ops import _window_arg
    if not _window_arg() or not mx.metal.is_available():
        pytest.skip("this MLX has no window argument")
    seen, kw, limit = _count(monkeypatch), dict(sinks=sinks, window=window, T=T, P=max(P, 1)), M.HEADS_MIN

    def rows(device, new):
        monkeypatch.setattr(M, "HEADS_MIN", limit if new else 1 << 30)
        mx.set_default_device(device)
        seen.clear()
        y = _run(True, monkeypatch, fixed, **kw)
        assert bool(seen) == new
        return y
    want, masked, got = rows(mx.cpu, False), rows(mx.gpu, False), rows(mx.gpu, True)
    assert np.abs(got - masked).max() < 2e-3
    assert np.abs(got - want).max() < 1.25 * np.abs(masked - want).max() + 1e-4             # not further from the CPU math than the masked GPU route
