"""DS4.1 prompt glue of the native MLA-DSA block: q_rope / o_rope_inv match the stock rope chain bit for bit (V1 pf_glue parity), and the window ring
read/write by slices with the lazy mask equals the vendor Gather/Scatter window (same rows, mask built only when the dense fallback reads it)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def _f32(a):
    return np.array(a.astype(mx.float32))


def _rope(plain: bool):
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaRoPE
    yarn = {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536}
    return _MlaDsaRoPE(64, 10000 if plain else 160000, None if plain else yarn)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("S,start", [(64, 0), (200, 0), (257, 4096)])
def test_q_rope_and_o_rope_inv_bit_equal(plain, S, start):
    from kyojin_core.ext.mlx import pf_glue as PG
    mx.set_default_device(mx.gpu)
    H, D, G = 64, 512, 8
    rope = _rope(plain)
    rng = np.random.default_rng(S)
    qb = mx.array((rng.standard_normal((1, S, H * D)) * 2).astype(np.float16))
    ref = rope(qb.reshape(1, S, H, D).transpose(0, 2, 1, 3), start)
    assert np.array_equal(_f32(PG.q_rope(qb, rope, start, H, D)), _f32(ref))
    o = mx.array((rng.standard_normal((1, H, S, D)) * 2).astype(np.float16))
    r = rope(o, start, inverse=True).reshape(1, G, -1, S, D).transpose(0, 1, 3, 2, 4).flatten(-2)
    assert np.array_equal(_f32(PG.o_rope_inv(o, rope, start, G)), _f32(r))


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
@pytest.mark.parametrize("wrapped", [False, True])
def test_wq_b_rope_bit_equal(wrapped):
    from kyojin_core.ext.mlx import pf_glue as PG
    from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
    mx.set_default_device(mx.gpu)
    H, D, K, in_f = 64, 512, 4, 128
    rng = np.random.default_rng(11)
    trellis = rng.integers(0, 256, size=(in_f // 16, H * D // 16, K * 16), dtype=np.uint8)
    suh = (rng.standard_normal(in_f) * 0.1 + 1).astype(np.float16)
    svh = (rng.standard_normal(H * D) * 0.1 + 1).astype(np.float16)
    lin = Exl3Linear(trellis, suh, svh)
    if wrapped:
        from kyojin_core.backends.mlx_exl3 import Exl3MlxLinear
        lin = Exl3MlxLinear({"trellis": trellis, "suh": suh, "svh": svh}, H * D, in_f,
                            factory=lambda t, u, v, cb: Exl3Linear(t, u, v))
    S = 1025
    x = mx.array((rng.standard_normal((1, S, in_f)) * 0.5).astype(np.float16))
    assert PG.wq_b_ok(lin, x, H, D)
    rope = _rope(False)
    got = PG.wq_b_rope(lin, x, rope, 7, H, D)
    ref = rope(lin(x, fq8=True).reshape(1, S, H, D).transpose(0, 2, 1, 3), 7)
    assert np.array_equal(_f32(got), _f32(ref))


def _attn_obj(D=512, W=128):
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaAttn, _MlaDsaRoPE
    a = object.__new__(_MlaDsaAttn)                                    # the layer methods of graph/mla_dsa.DsaLayer with the MLX table
    rng = np.random.default_rng(3)
    a.layer_idx = 0
    a.window_size = W
    a.head_dim = D
    a.eps = 1e-6
    a.rope_dim = 64
    a.rope = _MlaDsaRoPE(64, 10000, None)
    a.w = {"kv": mx.array((rng.standard_normal((D, D)) * 0.05).astype(np.float16)),
           "kv_a_norm": mx.array((rng.standard_normal(D) * 0.1 + 1).astype(np.float16))}
    return a


def test_window_part_lazy_mask_and_slices_equal_vendor_window():
    from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache
    from kyojin_core.backends.mlx_act_fakequant import fake_quant_fp8_ue8m0

    class C:
        def __init__(self):
            self.window = [None]
            self._ced_nohist = False

    a = _attn_obj()
    rng = np.random.default_rng(7)
    x = mx.array((rng.standard_normal((1, 333, 512)) * 0.5).astype(np.float16))
    cache = C()
    buf = None
    offset = 0
    for n in (200, 120, 13):
        xi = x[:, offset:offset + n]
        part = a._window_part(xi, offset, cache)                                # type: ignore[arg-type]
        # reference: the vendor _window_part (Gather history, Scatter write, mask)
        kv = mx.fast.rms_norm(fake_quant_fp8_ue8m0(xi) @ a.w["kv"].T, a.w["kv_a_norm"], a.eps).astype(mx.float16)
        kv = fake_quant_fp8_ue8m0(a.rope(kv[:, None], offset).reshape(1, n, a.head_dim))
        win = a.window_size
        base = max(0, offset - win + 1)
        if buf is None:
            buf = mx.zeros((1, win, a.head_dim), dtype=kv.dtype)
        else:
            buf = buf[...]
        if offset and base < offset:
            hist = mx.take(buf[:1], mx.arange(base, offset) % win, axis=1)
            ref_part = mx.concatenate([hist, kv], axis=1)
        else:
            ref_part = kv
        end = offset + n
        retained = min(n, win)
        buf[:1, mx.arange(end - retained, end) % win] = kv[:, -retained:]
        assert np.array_equal(_f32(part), _f32(ref_part))
        wm = a._window_mask(offset, n, cache)
        pos = mx.arange(base, end)
        q = mx.arange(offset, end)
        assert np.array_equal(_f32(wm), _f32(((pos[None] <= q[:, None]) & (pos[None] > q[:, None] - win))[None, None]))
        offset += n
    assert np.array_equal(_f32(cache.window[0]), _f32(buf))


def test_window_part_ced_nohist_matches_vendor_restart():
    a = _attn_obj(W=64)
    rng = np.random.default_rng(9)
    x = mx.array((rng.standard_normal((1, 50, 512)) * 0.5).astype(np.float16))
    import types
    c = types.SimpleNamespace(window=[None], _ced_nohist=True)
    part = a._window_part(x, 100, c)                                          # type: ignore[arg-type]
    assert part.shape == (1, 50, a.head_dim)                                 # no stale ring rows are read
    wm = a._window_mask(100, 50, c)
    assert wm.shape == (1, 1, 50, 50) and bool(wm[0, 0, 0, 0]) and bool(wm[0, 0, 49, 49])
