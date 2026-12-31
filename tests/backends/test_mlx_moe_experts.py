# SPDX-License-Identifier: MIT
"""backends/mlx_moe_experts (`moe_experts` of the MLX backend on PackedExperts stacks) tested directly against
the float64 numpy dequant reference on the native-format twin (inkling2_twin.py: NVFP4 layers 0..5, MXFP8 layers 6..7).
Zero dependency on legacy `backends/ink2`."""
import glob
import json
import os
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import inkling2_twin as TW                                    # noqa: E402
from kyojin_core.backend import get_backend                   # noqa: E402
from kyojin_core.backends import mlx_moe_experts as MQ        # noqa: E402
from kyojin_core.graph.packed_experts import PackedExperts    # noqa: E402

GPU = os.environ.get("KYOJIN_GPU_SMOKE") == "1"
if not GPU:
    mx.set_default_device(mx.cpu)
B = get_backend("mlx")
RTOL, ATOL = 2e-4, 5e-4


def _pfx(L):
    return f"model.llm.layers.{L}.mlp.experts."


class _Ckpt:
    """Minimal safetensors loader for twin fixtures (replaces legacy I2.Ckpt)."""

    def __init__(self, d):
        self._d = {}
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            self._d.update(mx.load(p))

    def __contains__(self, name):
        return name in self._d

    def has(self, name):
        return name in self._d

    def get(self, name):
        return self._d[name]

    def np(self, name):
        a = self._d[name]
        return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)


def _weights(ck, prefix):
    """{'gate_up', 'down'} stacks of one twin layer; the mode follows from the byte ratio weight / scale columns"""
    out = {}
    for role, tag, rows in (("gate_up", "w13", "interleaved"), ("down", "w2", "concat")):
        w, s = (np.ascontiguousarray(ck.np(f"{prefix}{tag}_weight{x}")) for x in ("", "_scale"))
        mode, fac = {8: "nvfp4", 32: "mxfp8"}[w.shape[-1] // s.shape[-1]], None
        if mode == "nvfp4":
            fac = mx.array(ck.np(f"{prefix}{tag}_weight_amax").astype(np.float32) / float(ck.np(f"{prefix}{tag}_weight_outer_scale_denominator")[0]))
        out[role] = PackedExperts(mx.array(w.view("<u4")), mx.array(s), mode, fac, rows)
    return out


def _load_cfg(d):
    raw = json.load(open(os.path.join(d, "config.json")))
    tc = raw.get("llm_config") or raw.get("text_config") or raw
    return types.SimpleNamespace(
        hidden=int(tc["hidden_size"]),
        n_experts=int(tc.get("num_experts") or tc.get("n_routed_experts") or tc["moe_num_experts"]),
        top_k=int(tc.get("num_experts_per_tok") or tc["moe_top_k"]),
        gate_cap=float(tc.get("moe_gate_cap") or tc.get("situ_beta") or 4.0),
        up_cap=float(tc.get("moe_up_cap") or tc.get("situ_linear_beta") or 25.0),
    )


@pytest.fixture(scope="module")
def twin(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("twin"))
    TW.make_twin(d, 0)
    return d, _Ckpt(d), _load_cfg(d)


def _routing(T, E, k, seed):
    r = np.random.default_rng(seed)
    sel = np.stack([r.choice(E, k, replace=False) for _ in range(T)]).astype(np.int32)
    w = r.uniform(0.2, 4.0, (T, k)).astype(np.float32)
    return mx.array(sel), mx.array(w)


def _x(T, H, seed):
    return mx.array(np.random.default_rng(seed).normal(0, 1.0, (T, H)).astype(np.float32)).astype(mx.bfloat16)


def _new(cfg, x, sel, w, wts, **kw):
    return B.moe_experts(x, sel, w, act="situ", n_expert=cfg.n_experts, beta=cfg.gate_cap, linear_beta=cfg.up_cap, **wts, **kw)


def _dequant(qe):
    """float64 [E, N, K] of a PackedExperts stack (numpy: e2m1 x e4m3 / 16 values, or e4m3 x e8m0 / 32 values) x factor."""
    q, s = np.array(qe.q), np.array(qe.scales)
    E, N, _ = q.shape
    if qe.mode == "nvfp4":
        nib = ((q[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(E, N, -1)
        v = TW.E2M1[nib].astype(np.float64)
        sc = np.repeat(TW.E4M3[s].astype(np.float64), 16, axis=-1)
    else:
        v = TW.E4M3[q.view(np.uint8).reshape(E, N, -1)].astype(np.float64)
        sc = np.repeat(2.0 ** (s.astype(np.float64) - 127), 32, axis=-1)
    f = np.ones(E) if qe.factor is None else np.array(qe.factor, np.float64)
    return v * sc * f[:, None, None]


@pytest.mark.parametrize("L", [0, 3, 6, 7])
@pytest.mark.parametrize("T", [1, 5])
def test_sorted_and_unsorted_paths_match(twin, L, T, monkeypatch):
    """T = 1 and T = 5 rows, NVFP4 (0, 3) and MXFP8 (6, 7) layers: sorted and unsorted gather_qmm agree."""
    _, ck, cfg = twin
    wts = _weights(ck, _pfx(L))
    x, (sel, w) = _x(T, cfg.hidden, 10 + T), _routing(T, cfg.n_experts, cfg.top_k, 20 + T + L)
    a = np.array(_new(cfg, x, sel, w, wts))
    monkeypatch.setattr(MQ, "SORT_MIN", 1)
    b = np.array(_new(cfg, x, sel, w, wts))
    assert a.shape == (T, cfg.hidden) and a.dtype == np.float32
    np.testing.assert_allclose(b, a, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("L", [2, 6])
def test_matches_float_reference(twin, L):
    """unit: the op against a float64 numpy dequant + situ GLU + weighted sum (bf16 rounding of h between the projections)"""
    _, ck, cfg = twin
    wts = _weights(ck, _pfx(L))
    W13, W2 = _dequant(wts["gate_up"]), _dequant(wts["down"])
    T = 3
    x, (sel, w) = _x(T, cfg.hidden, 7), _routing(T, cfg.n_experts, cfg.top_k, 8)
    xn, sn, wn = np.array(x.astype(mx.float32), np.float64), np.array(sel), np.array(w, np.float64)
    ref = np.zeros((T, cfg.hidden))
    for t in range(T):
        for j in range(cfg.top_k):
            e = sn[t, j]
            gu = W13[e] @ xn[t]
            g, u = gu[0::2], gu[1::2]
            h = cfg.gate_cap * np.tanh(g / cfg.gate_cap) / (1 + np.exp(-g)) * cfg.up_cap * np.tanh(u / cfg.up_cap)
            h = np.array(mx.array(h.astype(np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
            ref[t] += wn[t, j] * (W2[e] @ h)
    got = np.array(_new(cfg, x, sel, w, wts), np.float64)
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    assert rel < 2e-2, rel


def test_concat_rows(twin):
    """gate_up row layout 'concat' (gate rows then up rows) gives the interleaved result"""
    _, ck, cfg = twin
    wts = _weights(ck, _pfx(0))
    gu = wts["gate_up"]
    q2 = mx.concatenate([gu.q[:, 0::2], gu.q[:, 1::2]], axis=1)
    s2 = mx.concatenate([gu.scales[:, 0::2], gu.scales[:, 1::2]], axis=1)
    cat = PackedExperts(q2, s2, "nvfp4", gu.factor, "concat")
    x, (sel, w) = _x(4, cfg.hidden, 1), _routing(4, cfg.n_experts, cfg.top_k, 2)
    a = np.array(_new(cfg, x, sel, w, wts))
    np.testing.assert_array_equal(np.array(_new(cfg, x, sel, w, {"gate_up": cat, "down": wts["down"]})), a)


def test_contract_errors(twin):
    _, ck, cfg = twin
    wts = _weights(ck, _pfx(0))
    x, (sel, w) = _x(1, cfg.hidden, 0), _routing(1, cfg.n_experts, cfg.top_k, 0)
    with pytest.raises(ValueError, match="n_expert"):
        B.moe_experts(x, sel, w, act="situ", n_expert=cfg.n_experts + 1, beta=4.0, linear_beta=25.0, **wts)
    with pytest.raises(ValueError, match="act"):
        B.moe_experts(x, sel, w, act="gelu", n_expert=cfg.n_experts, **wts)
    assert "PackedExperts" in B.blocks()["moe_experts"]


def test_tile_layout_rejects_twin_down_shape(twin):
    """the twin's down projection has K = ff = 32 (< 32 * UB): prepare_tiles refuses, the op stays on gather_qmm"""
    _, ck, cfg = twin
    wts = _weights(ck, _pfx(0))
    assert not MQ.prepare_tiles(wts["gate_up"], wts["down"], force=True)
    assert wts["gate_up"].tiles is None and wts["gate_up"].q is not None


@pytest.mark.skipif(not GPU, reason="GPU smoke: KYOJIN_GPU_SMOKE=1 (run through mac_heavy)")
@pytest.mark.parametrize("T", [1, 5, 12])
def test_moe_experts_tile_gpu(tmp_path, monkeypatch, T):
    """fp4tile path (GPU): tiled NVFP4 stack matches untiled gather_qmm across T <= 8 and T = 12 (stored bytes dropped: the tile kernels at any of them)."""
    monkeypatch.setitem(TW.TWIN, "hidden_size", 128)
    monkeypatch.setitem(TW.TWIN, "intermediate_size", 64)
    d = str(tmp_path)
    TW.make_twin(d, 1)
    ck, cfg = _Ckpt(d), _load_cfg(d)
    wts = _weights(ck, _pfx(0))
    plain = _weights(ck, _pfx(0))
    assert MQ.prepare_tiles(wts["gate_up"], wts["down"])
    x, (sel, w) = _x(T, cfg.hidden, 30 + T), _routing(T, cfg.n_experts, cfg.top_k, 40 + T)
    calls, real = [], MQ.TileRows.down
    monkeypatch.setattr(MQ.TileRows, "down", lambda *a: (calls.append(1), real(*a))[1])
    b = np.array(_new(cfg, x, sel, w, wts))
    assert calls == [1]
    c = np.array(_new(cfg, x, sel, w, plain))
    cs = float((b.ravel() @ c.ravel()) / (np.linalg.norm(b) * np.linalg.norm(c)))
    assert cs > 0.999, cs


@pytest.mark.parametrize("L", [0, 6])
def test_pf_combine_gpu_matches_mx_tail(twin, L, monkeypatch):
    """GPU sorted path (T = 16, NVFP4 / MXFP8): the one-launch unsort + factor + weight + sum tail equals the mx tail."""
    if not mx.metal.is_available():
        pytest.skip("Metal")
    _, ck, cfg = twin
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        wts = _weights(ck, _pfx(L))
        T = 16
        x, (sel, w) = _x(T, cfg.hidden, 40 + L), _routing(T, cfg.n_experts, cfg.top_k, 50 + L)
        monkeypatch.setattr(MQ, "SORT_MIN", 1)
        a = np.array(_new(cfg, x, sel, w, wts))
        from kyojin_core.backends import mlx_moe_experts as ME
        monkeypatch.setattr(ME, "combine_ok", lambda *a: False)
        monkeypatch.setattr(ME, "wsum_ok", lambda *a: False)
        b = np.array(_new(cfg, x, sel, w, wts))
    finally:
        mx.set_default_device(prev)
    assert a.shape == (T, cfg.hidden) and a.dtype == np.float32
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
