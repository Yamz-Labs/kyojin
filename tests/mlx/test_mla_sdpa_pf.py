"""MLA prompt rows through mx.fast.scaled_dot_product_attention (mlx_mla._sdpa_prefill) for fixed
(FixedMlaKV) and growing (mla_graph) state; windowed / masked layers never take it. mx.cpu, fp32."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_mla as M  # noqa: E402

H, KV, RD, NOPE, VD = 4, 8, 4, 6, 6


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _run(monkeypatch, fixed, sinks=False, window=0, masked=False, T=200, P=1100):
    monkeypatch.setattr(M, "_decomp_on", lambda S: False)                  # the absorbed SDPA under test (the non-absorbed default: test_mlx_mla_decomp.py)
    rng = np.random.default_rng(5)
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


@pytest.mark.parametrize("kw, n_ctx", [(dict(window=300), 0), (dict(masked=True), 1)])
def test_windowed_or_masked_layers_keep_their_path(kw, n_ctx, monkeypatch):
    seen = []
    real = M._sdpa_prefill
    monkeypatch.setattr(M, "_sdpa_prefill", lambda *a, **k: seen.append(1) or real(*a, **k))
    for fixed in (False, True):
        seen.clear()
        _run(monkeypatch, fixed, **kw)
        assert len(seen) == n_ctx                                      # only the unmasked context chunk of a masked layer; never the masked / windowed rows


def test_full_layer_takes_sdpa(monkeypatch):
    seen = []
    real = M._sdpa_prefill
    monkeypatch.setattr(M, "_sdpa_prefill", lambda *a, **k: seen.append(1) or real(*a, **k))
    _run(monkeypatch, True)
    assert len(seen) == 2                                              # the context chunk + the query chunk
