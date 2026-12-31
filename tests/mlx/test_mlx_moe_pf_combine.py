"""backends/mlx_moe_experts.unsort_combine: the one-launch sorted-slot tail equals the mx form (fp32 cast, factor, unsort, * w, sum over k)."""
import pytest

mx = pytest.importorskip("mlx.core")


def _ref(y, idx, inv, w, factor):
    T, k = w.shape
    y2 = y.astype(mx.float32)
    if factor is not None:
        y2 = y2 * factor[idx][:, None]
    return (y2[inv].reshape(T, k, -1) * w[..., None]).sum(axis=1)


@pytest.mark.parametrize("T,k,H,E,dt,hf", [(64, 8, 4096, 288, "float16", True), (33, 4, 256, 16, "bfloat16", False), (100, 2, 128, 7, "float32", True)])
def test_unsort_combine_matches_ref(T, k, H, E, dt, hf):
    from kyojin_core.backends import mlx_moe_experts as ME
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    mx.random.seed(7)
    flat = mx.random.randint(0, E, (T * k,))
    order = mx.argsort(flat)
    inv, idx = mx.argsort(order), flat[order]
    y = mx.random.normal((T * k, H)).astype(getattr(mx, dt))
    w = mx.random.uniform(0, 1, (T, k))
    factor = mx.random.uniform(0.5, 2.0, (E,)) if hf else None
    got = ME.unsort_combine(y, idx, inv, w, factor)
    ref = _ref(y, idx, inv, w, factor)
    assert got.shape == (T, H) and got.dtype == mx.float32
    err = float(mx.abs(got - ref).max().item())
    assert err <= 1e-5 * max(1.0, float(mx.abs(ref).max().item())), err


def test_combine_gate():
    from kyojin_core.backends import mlx_moe_experts as ME
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    y, x = mx.zeros((64 * 8, 128), mx.float16), mx.zeros((64, 128), mx.float16)
    assert ME.combine_ok(y, 64, 8, x)
    assert not ME.combine_ok(mx.zeros((64 * 8, 126), mx.float16), 64, 8, x)


@pytest.mark.parametrize("T,k,H,dt,odt", [(64, 8, 4096, "float16", "float16"), (70, 4, 256, "bfloat16", "bfloat16"), (100, 2, 128, "float32", "float16")])
def test_weighted_sum_k_matches_ref(T, k, H, dt, odt):
    from kyojin_core.backends import mlx_moe_experts as ME
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    mx.random.seed(11)
    y = mx.random.normal((1, T, k, H)).astype(getattr(mx, dt)) if T == 70 else mx.random.normal((T, k, H)).astype(getattr(mx, dt))
    w = mx.random.uniform(0, 1, y.shape[:-1])
    assert ME.wsum_ok(y, w)
    got = ME.weighted_sum_k(y, w, getattr(mx, odt))
    ref = (y.astype(mx.float32) * w[..., None]).sum(-2).astype(getattr(mx, odt))
    assert got.shape == ref.shape and got.dtype == ref.dtype
    d = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    tol = mx.abs(ref.astype(mx.float32)) * (2 ** -7 if odt == "bfloat16" else 2 ** -10) + 1e-4
    assert bool(mx.all(d <= tol).item()), float(d.max().item())


def test_wsum_gate():
    from kyojin_core.backends import mlx_moe_experts as ME
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    y, w = mx.zeros((64, 8, 128), mx.float16), mx.zeros((64, 8))
    assert ME.wsum_ok(y, w)
    assert ME.wsum_ok(y[:1], w[:1])                             # decode rows too
    assert not ME.wsum_ok(y[..., :126], w)
    assert not ME.wsum_ok(y, w[:, :4])


@pytest.mark.parametrize("T", [1, 4, 8])
@pytest.mark.parametrize("k,H,dt", [(8, 2048, "float16"), (10, 4096, "bfloat16")])
def test_decode_slot_sum_and_latent_norm_are_the_chain(T, k, H, dt):
    """the one-launch sum == multiply, sum, cast: the same bits at 8 slots, the last bit of the sum order at 10; the one-launch norm behind it likewise"""
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.graph import block_math as BM
    from kyojin_core.graph.moe_block import combine
    from kyojin_core.graph.ops import get_ops
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    mx.random.seed(T)
    o, dt = get_ops("mlx"), getattr(mx, dt)
    y, w, nw = mx.random.normal((T, k, H)).astype(dt), mx.random.uniform(0, 0.3, (T, k)), mx.random.uniform(0.8, 1.2, (H,)).astype(dt)
    ref = (y.astype(mx.float32) * w[..., None]).sum(-2)
    got = combine(o, y, w)
    assert got.dtype == mx.float32 and (mx.array_equal(got, ref).item() if k == 8 else mx.allclose(got, ref, rtol=1e-5, atol=1e-6).item())
    r = combine(o, y, w, dt)
    assert r.dtype == dt and (r != ref.astype(dt)).mean().item() < 1e-3
    _, norm = MLXBackend()._latent_ops(r, None, nw)
    n = norm(r, nw, 1e-5)
    assert n.dtype == dt and (n != BM.rms_norm(o, r, nw, 1e-5)).mean().item() < 1e-3


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("k,D,dt", [(10, 768, "bfloat16"), (8, 4096, "float16"), (6, 44, "bfloat16")])
def test_slot_sum_and_norm_in_one_launch_has_the_bits_of_the_two(T, k, D, dt):
    from kyojin_core.ext.mlx import gpu_port_glue as G
    from kyojin_core.graph.moe_block import combine
    from kyojin_core.graph.ops import get_ops
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    mx.random.seed(T + D)
    dt = getattr(mx, dt)
    y, w, nw = mx.random.normal((T * k, D)).astype(dt), mx.random.uniform(0, 0.3, (T, k)), mx.random.uniform(0.8, 1.2, (D,)).astype(dt)
    ref = mx.fast.rms_norm(combine(get_ops("mlx"), y.reshape(T, k, D), w, dt), nw, 1e-5)
    assert all(mx.array_equal(G.slot_sum_norm(y, w, nw, 1e-5), ref) for _ in range(10))


@pytest.mark.parametrize("T,folds", [(1, True), (3, True), (20, False)])
def test_latent_moe_folds_the_slot_sum_into_its_norm_on_decode_rows(monkeypatch, T, folds):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.ext.mlx import gpu_port_glue as G
    from kyojin_core.graph.packed_experts import PackedExperts
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    mx.random.seed(T)
    E, H, F, D, k, b = 32, 256, 1024, 512, 4, mx.bfloat16
    stack = lambda n, m: PackedExperts(mx.random.randint(0, 2**31 - 1, (E, n, m // 8), dtype=mx.uint32), mx.random.randint(118, 122, (E, n, m // 32)).astype(mx.uint8), "mxfp4")
    dense = lambda n, m: (mx.random.normal((n, m)) * 0.05).astype(b)
    kw = dict(latent_in=dense(H, D), latent_out=dense(D, H), latent_norm=mx.random.uniform(0.8, 1.2, (H,)).astype(b), latent_eps=1e-5, act="relu2_clamp@16", n_expert=E,
              gate_up=stack(F, H), down=stack(H, F))
    x, w = mx.random.normal((T, D)).astype(b), mx.random.uniform(0, 0.4, (T, k))
    sel = mx.argsort(mx.random.uniform(0, 1, (T, E)), -1)[:, :k].astype(mx.uint32)
    be, ran, kernel = MLXBackend(), [], G.slot_sum_norm
    monkeypatch.setattr(G, "slot_sum_norm", lambda *a: ran.append(1) or kernel(*a))
    got = be.moe_latent(x, sel, w, **kw)
    assert bool(ran) == folds
    monkeypatch.setattr(MLXBackend, "_slot_norm", lambda *a: None)
    assert mx.array_equal(got, be.moe_latent(x, sel, w, **kw)) and mx.abs(got).max() > 0
