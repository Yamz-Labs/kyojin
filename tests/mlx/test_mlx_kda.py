"""MLX kda + mean_streams (GLM-5.3 glm5_next) == V1 mlx-vlm 0.7.12 Glm5NextLinearAttention == V2 torch_ref.kda, on the CPU in fp32, random weights;
prefill then token-by-token decode through the state (conv window + S). Each implementation runs in the venv that has it (tests/mlx/_kda_ref.py): the
MLX one here, V1 through the python named by KYOJIN_V1_VLM_PY (mlx-vlm 0.7.12, the V1 Mac pin), torch_ref through KYOJIN_TORCH_PY; an unset or
missing interpreter skips its comparison (by name)."""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
V1_PY = os.environ.get("KYOJIN_V1_VLM_PY", "")                 # a python with mlx-vlm 0.7.12 (V1 Mac pin)
TORCH_PY = os.environ.get("KYOJIN_TORCH_PY", "")                 # a python with torch
ATOL = 2e-5


def _inputs(path, seed=0, H=64, heads=2, dk=32, K=4, T=9, n_pre=6):
    rng = np.random.default_rng(seed)
    P = heads * dk
    r = lambda *s, sc=1.0: (rng.standard_normal(s) * sc).astype(np.float32)               # noqa: E731
    d = dict(qkv=r(3 * P, H, sc=H ** -0.5), conv=r(3 * P, 1, K, sc=0.5), f_a=r(dk, H, sc=H ** -0.5), b=r(heads, H, sc=H ** -0.5),
             g_a=r(dk, H, sc=H ** -0.5), f_b=r(P, dk, sc=dk ** -0.5), g_b=r(P, dk, sc=dk ** -0.5), A_log=r(heads, sc=0.5), dt_bias=r(P, sc=0.5),
             o_norm=(1 + r(dk, sc=0.1)), o=r(H, P, sc=P ** -0.5), x=r(T, H), hs=r(T, 4, H),
             H=np.int64(H), heads=np.int64(heads), dk=np.int64(dk), conv_k=np.int64(K), n_pre=np.int64(n_pre), eps=np.float32(1e-5),
             lower_bound=np.float32(-5.0))
    np.savez(path, **d)
    return d


def _run(py, which, src, dst):
    if not py or not os.path.exists(py):
        pytest.skip(f"{which}: set KYOJIN_V1_VLM_PY / KYOJIN_TORCH_PY to a python for this comparison (got {py!r})")
    r = subprocess.run([py, os.path.join(HERE, "_kda_ref.py"), which, str(src), str(dst)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return dict(np.load(dst))


def _mine(src, dst):
    pytest.importorskip("mlx.core")
    return _run(sys.executable, "mlx", src, dst)


@pytest.mark.parametrize("seed", [0, 1])
def test_mlx_kda_equals_v1_mlx_vlm_prefill_and_decode(tmp_path, seed):
    _inputs(tmp_path / "in.npz", seed)
    got = _mine(tmp_path / "in.npz", tmp_path / "mlx.npz")
    ref = _run(V1_PY, "v1", tmp_path / "in.npz", tmp_path / "v1.npz")
    assert np.abs(ref["y"]).max() > 1e-3                                                     # a live output, not zeros
    np.testing.assert_allclose(got["y"], ref["y"], atol=ATOL, rtol=1e-4)
    np.testing.assert_allclose(got["mean"], ref["mean"], atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_mlx_kda_equals_torch_ref_prefill_and_decode(tmp_path, seed):
    _inputs(tmp_path / "in.npz", seed)
    got = _mine(tmp_path / "in.npz", tmp_path / "mlx.npz")
    ref = _run(TORCH_PY, "torch", tmp_path / "in.npz", tmp_path / "t.npz")
    np.testing.assert_allclose(got["y"], ref["y"], atol=ATOL, rtol=1e-4)
    np.testing.assert_allclose(got["mean"], ref["mean"], atol=1e-6)


def test_mlx_kda_decode_through_the_state_equals_one_prefill():
    """the conv window + S carried by the state: prefill 6 then 3 single tokens == one prefill of 9"""
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    import tempfile
    from kyojin_core.backends.mlx import MLXBackend
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        d = _inputs(os.path.join(td, "in.npz"), 3)
    be = MLXBackend()
    k = {n: mx.array(d[n]) for n in ("qkv", "f_a", "f_b", "g_a", "g_b", "b", "conv", "A_log", "dt_bias", "o_norm", "o")}
    p = dict(heads=2, dk=32, dv=32, conv_k=4, eps=1e-5, lower_bound=-5.0)
    x = mx.array(d["x"])
    full = np.array(be.kda(x, state={}, **k, **p))
    st = {}
    parts = [be.kda(x[:6], state=st, **k, **p)] + [be.kda(x[t:t + 1], state=st, **k, **p) for t in range(6, 9)]
    np.testing.assert_allclose(np.array(mx.concatenate(parts, 0)), full, atol=1e-5)
    assert st["hist"].shape == (3, 3 * 64) and st["S"].shape == (1, 2, 32, 32)
    np.testing.assert_allclose(np.array(st["hist"]), np.array(be._linear(x[6:], k["qkv"])), atol=1e-6)  # the window = the last K-1 raw mixed rows


def test_mlx_backend_serves_the_glm5_next_graph_blocks():
    pytest.importorskip("mlx.core")
    from kyojin_core.backend import Backend
    from kyojin_core.backends.mlx import MLXBackend
    for op in ("kda", "mean_streams"):
        assert getattr(MLXBackend, op) is not getattr(Backend, op) and op in MLXBackend().blocks()


def test_kda_nax_default_is_on_only_for_checked_16bit_streams_on_the_gpu(monkeypatch):
    """GPU check (GLM-5.3 shapes): bf16 within 1 output ulp -> chunked scan by default; fp32 stays on the sequential reference (the accuracy arm);
    fp16 checked too (max rel err ~6e-4 at GLM shapes, below bf16's) -> chunked scan; the kernel limits always hold"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_kda import nax_on
    assert nax_on(mx.bfloat16, True, 128, 128, -5.0) and nax_on(mx.float16, True, 128, 128, -5.0)
    assert not nax_on(mx.float32, True, 128, 128, -5.0)
    assert not nax_on(mx.bfloat16, False, 128, 128, -5.0)                                   # CPU: always the reference
    assert nax_on(mx.bfloat16, True, 64, 128, -5.0) and nax_on(mx.bfloat16, True, 192, 32, -5.0)
    assert nax_on(mx.bfloat16, True, 96, 128, -5.0)
    assert not nax_on(mx.bfloat16, True, 48, 128, -5.0) and not nax_on(mx.bfloat16, True, 256, 128, -5.0)      # whole 32-column tiles; threadgroup memory
    assert not nax_on(mx.bfloat16, True, 128, 128, 0.0)


@pytest.mark.parametrize("D,V", [(128, 128), (64, 128), (192, 96), (64, 32), (96, 128), (96, 48)])
def test_kda_nax_fp16_matches_the_fp32_sequential_reference(D, V):
    """the fp16 chunked scan (two carried chunks) stays within 2e-3 of the fp32 sequential rule (max |err| / max |ref|), outputs and final state"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("kda_nax runs on the GPU only")
    import numpy as np
    from kyojin_core.backends.mlx import MLXBackend
    be, H, LB, T = MLXBackend(), 4, -5.0, 64
    r = np.random.default_rng(0)
    A_log = mx.array(np.log(r.uniform(1, 16, H)).astype(np.float32))
    dt_bias = mx.array((r.standard_normal(H * D) * 0.5).astype(np.float32))
    with mx.stream(mx.gpu):
        S_ref = S_nax = mx.zeros((1, H, V, D), dtype=mx.float32)
        for _ in range(2):
            q, k, v = (mx.array(r.standard_normal((T, H, n)).astype(np.float32)) for n in (D, D, V))
            q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * D ** -0.5
            k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)
            a = mx.array((r.standard_normal((T, H * D)) * 2).astype(np.float32))
            beta = mx.sigmoid(mx.array(r.standard_normal((T, H)).astype(np.float32)))
            g = LB * mx.sigmoid(mx.exp(A_log).reshape(1, H, 1) * (a + dt_bias.reshape(1, -1)).reshape(T, H, D))
            outs = []
            for t in range(T):
                S_ref = S_ref * mx.exp(g[t])[None, :, None, :]
                delta = (v[t] - (S_ref[0] * k[t][:, None, :]).sum(-1)) * beta[t][:, None]
                S_ref = S_ref + (delta[:, :, None] * k[t][:, None, :])[None]
                outs.append((S_ref[0] * q[t][:, None, :]).sum(-1))
            ref = mx.stack(outs, 0)
            f16 = mx.float16
            out, S_nax = be.linear_attn_kda(q.astype(f16)[None], k.astype(f16)[None], v.astype(f16)[None], a.reshape(1, T, H, D).astype(f16), beta[None],
                                            A_log, dt_bias, S_nax, lower_bound=LB)
            err = (mx.abs(out[0].astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
            assert err < 2e-3, err
        assert (mx.abs(S_nax - S_ref).max() / mx.abs(S_ref).max()).item() < 2e-3


def test_kda_nax_split_follows_the_core_count(monkeypatch):
    pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import kda_nax as K
    monkeypatch.setattr(K, "gpu_cores", lambda: 10)
    assert K.split(2, 160, 128) == (4, 1) and K.split(4, 160, 128) == (2, 2)
    assert K.split(1, 128, 192) == (2, 1) and K.split(99, 128, 192) == (1, 2) and K.split(1, 128, 256) is None


@pytest.mark.parametrize("T,D,V", [(77, 128, 64), (200, 128, 128), (50, 64, 32)])
def test_kda_nax_splits_agree(T, D, V):
    """every split of the key columns / value slices gives the unsplit scan to fp32 rounding, last chunk partial, two sessions"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("kda_nax runs on the GPU only")
    from kyojin_core.ext.mlx import kda_nax as K
    with mx.stream(mx.gpu):
        r, H, f16 = (lambda *s: mx.random.normal(s, key=mx.random.key(sum(s)))), 3, mx.float16
        unit = lambda x: x / mx.linalg.norm(x, axis=-1, keepdims=True)
        args = (unit(r(2, T, H, D)).astype(f16), unit(r(2, T, H, D) + 1).astype(f16), r(2, T, H, V).astype(f16), r(2, T, H, D).astype(f16), mx.sigmoid(r(2, T, H)),
                r(H) * 0.2, r(H, D) * 0.5 - 3, -5.0, r(2, H, V, D) * 0.1)
        y0, s0 = K.kda_nax(*args, p_dvt=(1, 1))
        seen = [o for o in K._FEW if K.fits(D, *o) and V % (16 * o[1]) == 0]
        assert len(seen) > 2
        for o in seen:
            y, s = K.kda_nax(*args, p_dvt=o)
            assert (mx.abs(s - s0).max() / mx.abs(s0).max()).item() < 2e-6, o
            assert (mx.abs(y.astype(mx.float32) - y0.astype(mx.float32)).max() / mx.abs(y0.astype(mx.float32)).max()).item() < 1e-3, o
