"""NoPE absorbed-MLA prompt rows on a fixed state (glm5_next: rope_dim 0, kv_lora 512): by default `mla_graph` runs V1's fused flash kernel dsa_latent_flash over
each row's visible key list (causal, and the indexer's allow mask when given) instead of the [H, tile, S] fp32 score matrices; the
dense path is the reference (_dsa_pf_ok forced off). Golden: the dense path of the same call (fp32 softmax), with and without an allow mask, at a non-zero offset. Metal only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_mla as M  # noqa: E402
from kyojin_core.ext.mlx import sparse_attn as SA  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

H, NOPE, R, VD, CAP = 32, 64, 512, 64, 512


_REAL_OK = M._dsa_pf_ok


def _q8(shape, r):
    """a GGUF Q8_0 weight of `shape` (blocks of 32 along the last axis) as the binder's Q8Mat, scaled like the fp16 weights below"""
    rows, K = int(np.prod(shape[:-1])), shape[-1]
    d = (r.random((rows, K // 32)) * 2 + 1).astype(np.float16) * np.float16(K ** -0.5 / 64)
    i = r.integers(-127, 128, (rows, K // 32, 32)).astype(np.int8)
    raw = np.concatenate([d[..., None].view(np.uint8).reshape(rows, K // 32, 2), i.view(np.uint8)], axis=-1).reshape(rows, -1)
    return M.Q8Mat.from_q8_0(raw, shape)


def _call(monkeypatch, flag, masked, off=200, T=96, seed=0, q8=False):
    monkeypatch.setattr(M, "_dsa_pf_ok", _REAL_OK if flag else (lambda *a: False))
    r = np.random.default_rng(seed)
    f16 = mx.float16
    with mx.stream(mx.gpu):
        st = M.FixedMlaKV(CAP)
        pre = mx.array(r.normal(0, 1, (off, R)).astype(np.float16))
        st.lat, st.kpe = mx.zeros((CAP, R), f16), mx.zeros((CAP, 0), f16)
        st.lat = mx.slice_update(st.lat, pre, mx.array([0], dtype=mx.int32), (0,))
        q = mx.array(r.normal(0, 1, (T, H * NOPE)).astype(np.float16))
        kva = mx.array(r.normal(0, 1, (T, R)).astype(np.float16))
        k_b = mx.array((r.normal(0, 1, (H, R, NOPE)) * NOPE ** -0.5).astype(np.float16))
        v_b = mx.array((r.normal(0, 1, (H, VD, R)) * R ** -0.5).astype(np.float16))
        if q8:                                                              # GGUF Q8_0 absorb weights (glm5_next packs): Q8Mat, dtype fp32
            k_b, v_b = _q8((H, R, NOPE), r), _q8((H, VD, R), r)
        pos = mx.arange(off, off + T, dtype=mx.int32)
        allow = None
        if masked:                                                          # an indexer-style keep set: random columns, always the row's own key
            a = r.random((T, off + T)) < 0.3
            a[np.arange(T), off + np.arange(T)] = True
            allow = mx.array(a)
        calls = []
        real = SA.latent_attention
        monkeypatch.setattr(SA, "latent_attention", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        out = M.mla_graph(q, kva, pos, allow, n_head=H, kv_lora=R, rope_dim=0, window=0, rope_base=1e4, masked=masked, k_b=k_b, v_b=v_b, sinks=None,
                           state=st, traditional=True, rope_q=False)
        mx.eval(out)
    return np.array(out.astype(mx.float32)), bool(calls)


@pytest.mark.parametrize("masked", [False, True])
def test_nope_mla_prompt_rows_take_the_fused_kernel_and_match_the_dense_path(monkeypatch, masked):
    got, used = _call(monkeypatch, True, masked)
    ref, used_ref = _call(monkeypatch, False, masked)
    assert used and not used_ref
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert np.isfinite(got).all() and err < 5e-3, err


def test_dsa_ids_lists_each_rows_visible_columns_in_order():
    vis = np.zeros((3, 70), bool)
    vis[0, [0, 5, 69]] = True
    vis[1, :40] = True
    with mx.stream(mx.gpu):
        ids, cnt = (np.array(x) for x in M._FlashLists(M._O).lists(mx.array(vis), 0))
    assert ids.shape == (3, 64) and list(cnt) == [3, 40, 0]
    assert list(ids[0, :4]) == [0, 5, 69, -1] and (ids[0, 3:] == -1).all()
    assert list(ids[1, :40]) == list(range(40)) and (ids[1, 40:] == -1).all()
    assert (ids[2] == -1).all()


@pytest.mark.parametrize("masked", [False, True])
def test_q8_absorb_of_prompt_rows_runs_fp16_and_matches_the_fp32_path(monkeypatch, masked):
    """Q8_0 k_b / v_b (Q8Mat): the kernel path's absorb products are fp16 GEMMs (they were fp32 quantized_matmuls of every prompt row): the output stays
    fp32 (v_b's dtype) and close to the fp32-absorb path (_f16_absorb=False) and to the dense path"""
    got, used = _call(monkeypatch, "1", masked, q8=True)
    monkeypatch.setattr(M, "_f16_absorb", lambda *a: False)
    old, _ = _call(monkeypatch, "1", masked, q8=True)
    ref, _ = _call(monkeypatch, "0", masked, q8=True)
    assert used and np.isfinite(got).all()
    e_new = np.abs(got - ref).max() / np.abs(ref).max()
    e_old = np.abs(old - ref).max() / np.abs(ref).max()
    assert e_new < 5e-3 and np.abs(got - old).max() / np.abs(old).max() < 5e-3, (e_new, e_old)
    assert not np.array_equal(got, old)                                    # the fp16 products did run
