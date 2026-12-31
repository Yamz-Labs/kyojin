"""C3b per-block parity (attention variants, linear attention, hyper-connections). Tiny shapes: safe next to the DS4.1 lane.
Oracle per block: an independent mx / numpy reference when one exists, else the second kernel path or a call-splitting identity (named in each test)."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from kyojin_core.backend import get_backend  # noqa: E402
from tests import pack_ref  # noqa: E402

B = get_backend("mlx")
rng = np.random.default_rng(1)
BF16_COS = 0.9999          # bf16 pipelines: stage-wise rounding differences between two correct implementations (ulp 2^-8)


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rnd(shape, scale=1.0, dt=mx.float16):
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(dt)


def c(x):
    """Contiguous copy: a sliced array reaches a Metal kernel as a constant, which these kernels cannot bind."""
    return mx.array(np.array(x.astype(mx.float32) if x.dtype == mx.bfloat16 else x))


def km(name):
    from kyojin_core.backends.mlx import _km
    try:
        return _km(name)
    except ModuleNotFoundError as e:                 # a reference module only the old kyojin_mlx package has
        if (e.name or "").split(".")[0] != "kyojin_mlx":
            raise
        pytest.skip(str(e))


def test_new_blocks_declared():
    assert set(B.blocks()) >= {"attn_sparse_dsa_decode", "attn_sparse_dsa_rows", "attn_mla_prefill", "attn_sparse_prefill",
                               "linear_attn_gdn_pre", "linear_attn_gdn_step", "linear_attn_kda", "hc_mixes", "hc_partials", "hc_pre", "hc_expand",
                               "linear", "kv_cache", "rope_tables"}


# ---------------------------------------------------------------------------------------------------- sparse DSA attention
@pytest.mark.parametrize("K", [5, 40])
def test_dsa_decode_mma_vs_scalar_kernel(K):
    """DS4.1 decode attention (fp16 and bf16) against an fp64 numpy reference."""
    fa = km("fuse_attn")
    H, D, W, N, rd = 16, 512, 64, 50, 64
    q = rnd((1, 1, H * D), 0.5); ring = rnd((1, W, D)); pool = rnd((1, N, D))
    idx = mx.array(np.sort(rng.choice(N, K, replace=False)).astype(np.int32))
    sink = mx.array(rng.standard_normal(H).astype(np.float32))
    th = 0.3 * np.arange(rd // 2) + 1.0
    rt = mx.array(np.stack([np.cos(th), np.sin(th)], -1).reshape(-1).astype(np.float32))
    it = mx.array(np.stack([np.cos(th), -np.sin(th)], -1).reshape(-1).astype(np.float32))
    pos = mx.array([70], dtype=mx.int32)
    assert km("sparse_attn").usable(q, ring, H)
    qn, keys = np.array(q.astype(mx.float32), np.float64).reshape(H, D), np.array(mx.concatenate([ring, pool[:, idx]], 1).astype(mx.float32), np.float64)[0]
    qn[:, -rd:] = _rot(qn[:, -rd:], np.array(rt))
    sc = 0.044 * qn @ keys.T                                        # pos 70 >= W - 1: every ring slot is visible
    den = np.logaddexp(np.log(np.exp(sc - sc.max(1, keepdims=True)).sum(1)) + sc.max(1), np.array(sink, np.float64))
    ref = np.exp(sc - den[:, None]) @ keys
    ref[:, -rd:] = _rot(ref[:, -rd:], np.array(it))
    for dt, tol in ((mx.float16, 3e-3), (mx.bfloat16, 1e-2)):
        got = B.attn_sparse_dsa_decode(q.astype(dt), ring.astype(dt), pool.astype(dt), idx, sink, rt, it, pos, heads=H, rd=rd, scale=0.044)
        assert got.shape == (1, H, 1, D) and got.dtype == dt
        g = np.array(got.astype(mx.float32), np.float64).reshape(H, D)
        assert np.linalg.norm(g - ref) / np.linalg.norm(ref) < tol, dt


def _rot(x, t):
    c, s = t[0::2], t[1::2]
    out = x.copy()
    out[..., 0::2], out[..., 1::2] = x[..., 0::2] * c - x[..., 1::2] * s, x[..., 0::2] * s + x[..., 1::2] * c
    return out


def test_dsa_rows_batch_invariant():
    """Rows 0-1 of a 3-row verify pass == the same rows run in a 2-row pass (the kernel needs >= 2 rows: a 1-row idx is bound as a constant) (bit exact): rows do not leak into each other."""
    H, D, W, Cp, K, n, rd = 8, 512, 16, 6, 5, 3, 64
    q = rnd((n, H * D), 0.5); ring = rnd((1, W, D)); kvp = rnd((n, D)); pool = rnd((1, Cp, D))
    idx = np.full((n, K), -1, np.int32)
    for u in range(n):
        idx[u, :2 + u] = np.sort(rng.choice(Cp, 2 + u, replace=False))
    idx = mx.array(idx)
    rt = mx.array(rng.standard_normal((n, rd)).astype(np.float32)); it = mx.array(rng.standard_normal((n, rd)).astype(np.float32))
    pos = mx.array(np.arange(9, 9 + n, dtype=np.int32)); sink = mx.array(rng.standard_normal(H).astype(np.float32))
    full = B.attn_sparse_dsa_rows(q, ring, kvp, pool, idx, sink, rt, it, pos, heads=H, rd=rd, scale=0.044)
    one = B.attn_sparse_dsa_rows(c(q[:2]), ring, c(kvp[:2]), pool, c(idx[:2]), sink, c(rt[:2]), c(it[:2]), c(pos[:2]), heads=H, rd=rd, scale=0.044)
    mx.eval(full, one)
    assert np.isfinite(np.array(full.astype(mx.float32))).all()
    assert np.array_equal(np.array(full[:2].astype(mx.float32)), np.array(one.astype(mx.float32)))


# ---------------------------------------------------------------------------------------------------- prefill attention
def test_mla_prefill_flash():
    """Absorbed-MLA prompt attention (latent 512 + rope 64, per-row id lists, sinks): flash kernel when supported, else the module reference; vs an fp32 mx reference."""
    H, T, N, W = 32, 64, 96, 40
    qa = rnd((1, H, T, 512), 0.3); qpe = rnd((1, H, T, 64), 0.3); rows = rnd((1, 1, N, 576))
    ids = np.full((1, T, W), -1, np.int32)
    for t in range(T):
        m = min(W, N - T + t + 1)
        ids[0, t, :m] = np.sort(rng.choice(N - T + t + 1, m, replace=False))
    ids = mx.array(ids); sinks = mx.array(rng.standard_normal(H).astype(np.float32))
    got = B.attn_mla_prefill(qa, qpe, rows, ids, scale=0.04, sinks=sinks)
    r = rows[0, 0].astype(mx.float32)
    kk = r[mx.maximum(ids[0], 0)]
    sc = 0.04 * (mx.einsum("htd,twd->htw", qa[0].astype(mx.float32), kk[..., :512]) + mx.einsum("htd,twd->htw", qpe[0].astype(mx.float32), kk[..., 512:576]))
    sc = mx.where((ids[0] >= 0)[None], sc, -mx.inf)
    sc = mx.concatenate([sc, mx.broadcast_to(sinks[:, None, None], (H, T, 1))], axis=-1)
    p = mx.softmax(sc, axis=-1)[..., :W]
    ref = mx.einsum("htw,twd->htd", p, kk[..., :512])[None]
    mx.eval(got, ref)
    assert cos(got.astype(mx.float32), ref) >= 0.99999


def test_sparse_prefill_chunked():
    """DS4.1 chunked prompt attention (window + pool top-k): wrapper vs an fp32 mx reference, two chunk positions (with / without history)."""
    ap = km("attn_prefill")
    H, D, Wn, Np, topk = 32, 512, 16, 24, 8
    for hist in (0, 20):
        T = 64
        Tw = hist + T
        q = rnd((1, H, T, D), 0.3); window = rnd((1, Tw, D)); pool = rnd((1, Np, D))
        idxs = np.full((1, T, topk), -1, np.int32)
        for t in range(T):
            m = min(topk, 1 + t % topk)
            idxs[0, t, :m] = np.sort(rng.choice(Np, m, replace=False))
        idxs = mx.array(idxs); sinks = mx.array(rng.standard_normal(H).astype(np.float32))
        got = B.attn_sparse_prefill(q, window, pool, idxs, sinks, scale=0.044, win=Wn)
        ids = ap.key_ids(T, Tw, idxs, Wn)
        tab = mx.concatenate([window[0], pool[0]], 0).astype(mx.float32)
        kk = tab[mx.maximum(ids, 0)]
        sc = 0.044 * mx.einsum("htd,twd->htw", q[0].astype(mx.float32), kk)
        sc = mx.where((ids >= 0)[None], sc, -mx.inf)
        sc = mx.concatenate([sc, mx.broadcast_to(sinks[:, None, None], (H, T, 1))], -1)
        ref = mx.einsum("htw,twd->htd", mx.softmax(sc, -1)[..., :-1], kk)[None]
        mx.eval(got, ref)
        assert cos(got.astype(mx.float32), ref) >= 0.99999


# ---------------------------------------------------------------------------------------------------- linear attention
def _gdn_layer(hk, hv, h=256, seed=0):
    Q5 = pytest.importorskip("mlx_lm.models.qwen3_5")
    mx.random.seed(seed)
    args = Q5.TextModelArgs(hidden_size=h, linear_num_key_heads=hk, linear_num_value_heads=hv, linear_key_head_dim=128, linear_value_head_dim=128)
    m = Q5.GatedDeltaNet(args)
    m.set_dtype(mx.bfloat16)
    m.A_log = mx.random.normal((hv,)).astype(mx.float32) * 0.3
    m.dt_bias = mx.random.normal((hv,)).astype(mx.bfloat16)
    m.eval()
    return m


@pytest.mark.parametrize("hk,hv,S", [(2, 4, 6), (2, 2, 8)])
def test_gdn_pre_and_step_vs_stock(hk, hv, S):
    """Gated DeltaNet prompt: pre (conv + gates + split) and the fused step (1..8 rows: decode / verify; conv + delta rule + gated norm) vs the mlx_lm stock layer chain."""
    import mlx.nn as nn
    pytest.importorskip("mlx_lm")
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
    m = _gdn_layer(hk, hv)
    x = (mx.random.normal((1, S, 256)) * 0.7).astype(mx.bfloat16)
    qkv, a, b = m.in_proj_qkv(x), m.in_proj_a(x), m.in_proj_b(x)
    z = m.in_proj_z(x).reshape(1, S, hv, 128)
    cs = (mx.random.normal((1, 3, m.conv_dim)) * 0.5).astype(mx.bfloat16)
    co = nn.silu(m.conv1d(mx.concatenate([cs, qkv], axis=1)))
    q, k, v = [t.reshape(1, S, h, 128) for t, h in zip(mx.split(co, [m.key_dim, 2 * m.key_dim], -1), [hk, hk, hv])]
    q, k = normalize_qk(q, k, inv_scale=128 ** -0.5, eps=1e-6)
    q2, k2, v2, cn, g2, beta2 = B.linear_attn_gdn_pre(qkv, cs, m.conv1d.weight, a, b, m.A_log, m.dt_bias, hk=hk, hv=hv)
    mx.eval(q, q2, cn)
    assert (cn == qkv[:, -3:]).all().item()
    for got, ref in ((q2, q), (k2, k), (v2, v)):
        assert cos(got.astype(mx.float32), ref.astype(mx.float32)) >= 0.99999
    # fused step
    st0 = mx.zeros((1, hv, 128, 128), dtype=mx.float32)
    out_ref, st_ref = gated_delta_update(q, k, v, a, b, m.A_log, m.dt_bias, st0, use_kernel=False)
    y_ref = m.norm(out_ref, z).reshape(1, S, hv * 128)
    r = B.linear_attn_gdn_step(qkv, z, a, b, cs, st0, m.conv1d.weight, m.A_log, m.dt_bias, m.norm.weight, norm_eps=m.norm.eps, hk=hk, hv=hv)
    y, cs2, st2 = r[0], r[1], r[2]
    mx.eval(y, st2, y_ref, st_ref)
    assert cos(y.astype(mx.float32), y_ref.astype(mx.float32)) >= BF16_COS      # bf16 chain: the stock graph rounds each stage to bf16, the fused kernel rounds at its own points
    assert cos(st2, st_ref) >= BF16_COS
    # state carry: S rows in one call == first half then second half chained through (conv state, recurrent state)
    h1 = S // 2
    r1 = B.linear_attn_gdn_step(qkv[:, :h1], z[:, :h1], a[:, :h1], b[:, :h1], cs, st0, m.conv1d.weight, m.A_log, m.dt_bias, m.norm.weight, norm_eps=m.norm.eps, hk=hk, hv=hv)
    r2 = B.linear_attn_gdn_step(qkv[:, h1:], z[:, h1:], a[:, h1:], b[:, h1:], r1[1], r1[2], m.conv1d.weight, m.A_log, m.dt_bias, m.norm.weight, norm_eps=m.norm.eps, hk=hk, hv=hv)
    mx.eval(r1[0], r2[0], r2[2])
    assert cos(mx.concatenate([r1[0], r2[0]], 1).astype(mx.float32), y.astype(mx.float32)) >= BF16_COS and cos(r2[2], st2) >= 0.99999


@pytest.mark.parametrize("T", [16, 37])
def test_kda_vs_stock_delta_rule(T):
    """KDA chunked scan (safe gate, lower bound -5) vs the mlx_lm sequential vector-gate delta rule; chained halves == one call."""
    pytest.importorskip("mlx_lm")
    from mlx_lm.models.gated_delta import gated_delta_update
    H, D = 2, 128
    mx.random.seed(T)
    dt = mx.float16
    q = (mx.random.normal((1, T, H, D)) * 0.01).astype(dt); k = (mx.random.normal((1, T, H, D)) * 0.09).astype(dt); v = mx.random.normal((1, T, H, D)).astype(dt)
    a = (mx.random.normal((1, T, H, D)) * 2).astype(dt); b = mx.random.normal((1, T, H)).astype(dt)
    A_log = mx.log(mx.random.uniform(1, 16, (H,))); dtb = mx.random.normal((H, D)) * 0.5
    S0 = mx.random.normal((1, H, D, D)) * 0.05
    beta = mx.sigmoid(b)
    y, S = B.linear_attn_kda(q, k, v, a, beta, A_log, dtb, S0, lower_bound=-5.0)
    yr, Sr = gated_delta_update(q, k, v, a, b, A_log[:, None], dtb, S0, use_kernel=False, lower_bound=-5.0)
    mx.eval(y, S, yr, Sr)
    assert not np.isnan(np.array(y.astype(mx.float32))).any()
    assert cos(y.astype(mx.float32), yr.astype(mx.float32)) >= 0.99999 and cos(S, Sr) >= 0.99999


# ---------------------------------------------------------------------------------------------------- hyper-connections
def test_hc_mixes_vs_reference():
    """DS4.1 mHC prompt mixes: rms_norm(x.flatten) @ fn.T in fp32."""
    T, D = 48, 512
    x = rnd((1, T, 4, D)); fn = mx.array((rng.standard_normal((24, 4 * D)) * 0.02).astype(np.float32))
    got = B.hc_mixes(x, fn, norm_eps=1e-6)
    xf = x.astype(mx.float32).reshape(1, T, 4 * D)
    ref = (xf * mx.rsqrt((xf * xf).mean(-1, keepdims=True) + 1e-6)) @ fn.T
    mx.eval(got, ref)
    assert got.shape == (1, T, 24) and cos(got, ref) >= 0.99999


@pytest.mark.parametrize("T", [1, 4])
def test_hc_decode_chain_vs_vendor(T, monkeypatch):
    """GLM mHC decode chain (partials -> pre -> branch -> expand) over 3 branches vs the vendor HyperConnection.apply_branch."""
    import types
    import mlx.nn as nn
    HCm = pytest.importorskip("mlx_vlm.models.deepseek_v4.hyper_connection")
    H, nbr, dt = 1024, 3, mx.float16
    hcs = []
    for i in range(nbr):
        mx.random.seed(10 + i)
        cfg = types.SimpleNamespace(hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-5, hidden_size=H)
        hc = HCm.HyperConnection(cfg)
        hc.fn = (mx.random.normal((24, 4 * H)) * 0.02).astype(mx.float16)
        hc.base = mx.random.normal((24,)) * 0.5
        hc.scale = mx.array([0.3, 0.2, 0.4], dtype=mx.float32)
        nrm = nn.RMSNorm(H, eps=1e-5)
        nrm.weight = (1 + 0.3 * mx.random.normal((H,))).astype(dt)
        W = (mx.random.normal((H, H)) * (H ** -0.5)).astype(dt)
        hcs.append((hc, nrm, W))
    x0 = (mx.random.normal((T, 1, 4, H)) * 1.5).astype(dt)
    x = x0
    for hc, nrm, W in hcs:
        x = hc.apply_branch(x, nrm, lambda z, W=W: (z @ W.T) * 0.7)
    ref = x
    x = x0
    part = B.hc_partials(x, hcs[0][0].fn)
    for i, (hc, nrm, W) in enumerate(hcs):
        xo, pc = B.hc_pre(x, part, hc, nrm.weight, norm_eps=1e-5)
        o = (xo @ W.T) * 0.7
        x, part = B.hc_expand(o, x, pc, hcs[i + 1][0].fn if i + 1 < nbr else None)
    mx.eval(ref, x)
    assert cos(x.astype(mx.float32), ref.astype(mx.float32)) >= 0.99999


# ---------------------------------------------------------------------------------------------------- quantized linear (as stored)
def _pack(fmt, n, k, seed):
    FP = km("foreign_pack")
    r = np.random.default_rng(seed)
    if fmt == "q8_0":
        return FP.Pack("q8_0", n, k, r.integers(0, 256, (n, k), dtype=np.uint8), r.uniform(0.001, 0.01, (n, k // 32)).astype(np.float16))
    if fmt == "q4_k":
        nsb = k // 256
        meta = r.integers(0, 2 ** 32, (n, nsb * 4), dtype=np.uint32)
        d = np.stack([r.uniform(0.001, 0.01, (n, nsb)), r.uniform(0.001, 0.01, (n, nsb))], -1).astype(np.float16)
        meta[:, 3::4] = d.view(np.uint32).reshape(n, nsb)
        return FP.Pack("q4_k", n, k, r.integers(0, 256, (n, k // 2), dtype=np.uint8), meta)
    if fmt == "nvfp4":
        return FP.Pack("nvfp4", n, k, r.integers(0, 256, (n, k // 2), dtype=np.uint8), r.integers(0x28, 0x40, (n, k // 16), dtype=np.uint8).view("<u2").reshape(n, k // 32), 1.7)
    raise ValueError(fmt)


@pytest.mark.parametrize("fmt", ["q8_0", "q4_k", "nvfp4"])
@pytest.mark.parametrize("rows", [1, 4])
def test_linear_stored_formats(fmt, rows):
    """GGUF formats as stored (Q8_0 / Q4_K / NVFP4) through foreign_linear.make_linear vs the numpy dequantizer (foreign_pack.dequant) + fp32 matmul."""
    FL, FP = km("foreign_linear"), km("foreign_pack")
    n, k = 256, 1024
    pk = _pack(fmt, n, k, 3)
    lin = FL.make_linear(pk)
    x = rnd((rows, k), 1.0)
    got = B.linear(x, weight=lin)
    W = pack_ref.dequant(pk).astype(np.float32)
    ref = np.array(x.astype(mx.float32)) @ W.T
    mx.eval(got)
    assert got.shape == (rows, n) and cos(got.astype(mx.float32), ref) >= 0.99999


@pytest.mark.parametrize("K", [2, 4])
@pytest.mark.parametrize("cb", ["mul1", "mcg"])
def test_linear_trellis(K, cb):
    """Trellis (EXL3 / QTIP style) linear: Mul1Gemv vs the numpy reference (reconstruct + gemv, fp64)."""
    KN, R = km("kernels"), km("ref_numpy")
    t, su, sv = R.random_linear(256, 256, K, seed=K)
    x = np.random.default_rng(2).standard_normal((2, 256)).astype(np.float32)
    lin = KN.Mul1Gemv(t, su, sv, rows=2, cb=cb)
    got = B.linear(mx.array(x), weight=lin)
    mx.eval(got)
    assert cos(got, R.gemv(x, t, su, sv, cb=cb)) >= 0.99999


@pytest.mark.parametrize("bits,rows", [(4, 1), (4, 6), (8, 3)])
def test_linear_affine(bits, rows):
    """MLX affine quantization (group 64): q4mma (<= 8 rows, fp16) / mx.quantized_matmul vs dequantize + matmul."""
    n, k = 256, 512
    W = rnd((n, k), 0.1, mx.float16)
    w, sc, bi = mx.quantize(W, group_size=64, bits=bits)
    x = rnd((rows, k))
    got = B.linear(x, weight={"fmt": "affine4" if bits == 4 else "affine8", "w": w, "scales": sc, "biases": bi, "group_size": 64})
    ref = x.astype(mx.float32) @ mx.dequantize(w, sc, bi, group_size=64, bits=bits).astype(mx.float32).T
    mx.eval(got, ref)
    assert cos(got.astype(mx.float32), ref) >= 0.99999


# ---------------------------------------------------------------------------------------------------- MoE experts with packed trellis weights
def _stack(kin, nout, ks, cb, seed):
    M = km("moe")
    r = np.random.default_rng(seed)
    kt, nt = kin // 16, nout // 16
    words, off, parts = [], [0], []
    for K in ks:
        tr = r.integers(-32768, 32768, (kt, nt, 16 * K), dtype=np.int16)
        suh = (r.choice([-1.0, 1.0], kin) * r.uniform(0.5, 1.5, kin)).astype(np.float16)
        svh = (r.choice([-1.0, 1.0], nout) * r.uniform(0.5, 1.5, nout)).astype(np.float16)
        parts.append((suh, svh))
        w = np.ascontiguousarray(tr).view("<u4").reshape(-1)
        words.append(w); off.append(off[-1] + len(w))
    return M.Stack(mx.array(np.concatenate(words)), mx.array(np.array(off, "<u4")), mx.array(np.array(ks, "u1")),
                   mx.array(np.stack([p[0] for p in parts])), mx.array(np.stack([p[1] for p in parts])), kt, nt, cb)


@pytest.mark.parametrize("cb", ["mul1", "mcg"])
@pytest.mark.parametrize("rows,wpre", [(1, False), (3, True)])
def test_moe_experts_packed(cb, rows, wpre):
    """Fused gather MoE over packed ragged trellis stacks (E=12, top-6) vs the per-expert MoeUnfused reference path."""
    M = km("moe")
    from tests.mlx.moe_ref import MoeUnfused
    E, TOPK = 12, 6
    ks = [2, 3, 3, 2, 2, 3, 2, 2, 3, 2, 3, 3]
    g, u, d = _stack(256, 384, ks, cb, 1), _stack(256, 384, ks, cb, 2), _stack(384, 256, ks, cb, 3)
    r = np.random.default_rng(5)
    ids = mx.array(np.stack([r.choice(E, TOPK, replace=False) for _ in range(rows)]).astype(np.int32))
    w = r.uniform(0.1, 1.0, (rows, TOPK)).astype(np.float32)
    wts = mx.array((w / w.sum(-1, keepdims=True) * 1.5).astype(np.float32))
    x = mx.array((r.standard_normal((rows, 256)) * 2).astype(np.float16))
    got = B.moe_experts(x, ids, wts, act="swiglu", n_expert=E, down=M.MoeGather(g, u, d, TOPK, wpre=wpre))
    ref = MoeUnfused(g, u, d, TOPK, wpre=wpre)(x, ids, wts)
    mx.eval(got, ref)
    assert got.shape == ref.shape and cos(got.astype(mx.float32), ref.astype(mx.float32)) >= 0.99999


# ---------------------------------------------------------------------------------------------------- KV cache classes
def test_kv_cache_tq_ring_and_sink():
    c = B.kv_cache("tq", kbits=6, vbits=6, sink=4, window=16, margin=4)
    k = rnd((1, 2, 40, 128)); v = rnd((1, 2, 40, 128))
    for a in range(0, 40, 10):
        c.update_and_fetch(k[:, :, a:a + 10], v[:, :, a:a + 10])
    mx.eval(c.rk, c.sk)
    rot = km("tq").TQKVCache().rot(k).astype(mx.float32)          # the overlay (sink + ring) keeps the ROTATED rows in the model dtype, the pool the fp32 rotation quantized
    mx.eval(rot)
    assert c.offset == 40 and c.rk.shape[2] == 20 and c.sk.shape[2] == 4
    assert cos(c.rk.astype(mx.float32), rot[:, :, -20:]) >= 0.99999 and cos(c.sk.astype(mx.float32), rot[:, :, :4]) >= 0.99999


def test_kv_cache_slot_ring():
    iv = km("ink2_kv")
    s = B.kv_cache("slot", nkv=2, hd=128, glob=False, window=64)
    assert s.rows == iv.ring_rows(64) and s.n == 0
    R, N = s.rows, s.rows + 37
    got = np.array(iv.ring_kpos(N, R))
    ref = np.array([j + R * ((N - 1 - j) // R) for j in range(R)], np.float32)
    assert np.array_equal(got, ref)
    g = B.kv_cache("slot", nkv=2, hd=128, glob=True, window=0)
    g.ensure(100, mx.float16)
    assert g.k.shape[0] >= 100 and g.k.shape[1:] == (2, 128)


# ---------------------------------------------------------------------------------------------------- RoPE variants
def test_rope_tables_plain_matches_mx_fast_rope():
    d, n = 64, 50
    c, s = B.rope_tables("plain", length=n, rope_dim=d, theta=10000.0)
    x = rnd((1, 1, n, d), 1.0, mx.float32)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y = mx.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).reshape(1, 1, n, d)       # interleaved rotation, row i at position i
    rows = mx.concatenate([mx.fast.rope(x[:, :, i:i + 1], d, traditional=True, base=10000.0, scale=1.0, offset=i) for i in range(n)], axis=2)
    mx.eval(y, rows)
    assert cos(y, rows) >= 0.99999


def test_rope_tables_yarn_is_the_dsa_table():
    """DS4.1 YaRN cos / sin table: the block and the DSA layers read the same one."""
    from kyojin_core.backends import mlx_mla_dsa as M
    yarn = (16.0, 32.0, 1.0, 4096)
    rc, rs = M._DSA.index_cos_sin(300, 64, 160000.0, yarn)
    c, s = B.rope_tables("yarn", length=300, rope_dim=64, theta=160000.0, yarn=yarn)
    mx.eval(c, s, rc, rs)
    assert c.shape == (300, 32) and np.array_equal(np.array(c), np.array(rc)) and np.array_equal(np.array(s), np.array(rs))
    assert abs(float(c[0, 0]) - 1.0) < 1e-6 and abs(float(s[0, 0])) < 1e-6


@pytest.mark.parametrize("cb,K,G,S", [("mul1", 3, 4, 1), ("mcg", 2, 4, 3)])
def test_linear_grouped_wo_a(cb, K, G, S):
    """DS4.1 grouped wo_a (G slices, one weight per group, 3 launches) vs per-group numpy reference gemv."""
    GG, R = km("grouped"), km("ref_numpy")
    kin, nout = 512, 256
    parts = [R.random_linear(kin, nout, K, seed=10 + g) for g in range(G)]
    tr = mx.array(np.stack([p[0] for p in parts])); suh = mx.array(np.stack([p[1] for p in parts])); svh = mx.array(np.stack([p[2] for p in parts]))
    lin = GG.GroupedGemv(tr, suh, svh, cb)
    x = np.random.default_rng(4).standard_normal((1, G, S, kin)).astype(np.float16)
    got = B.linear_grouped(mx.array(x), weight=lin)
    mx.eval(got)
    assert got.shape == (1, G, S, nout)
    ref = np.stack([R.gemv(x[0, g].astype(np.float32), *parts[g], cb=cb) for g in range(G)])[None]
    assert cos(got.astype(mx.float32), ref) >= 0.99999


@pytest.mark.parametrize("T,S,NH,NKV,window", [(8, 8, 4, 2, 0), (1, 40, 4, 1, 0), (6, 40, 4, 2, 16)])
def test_attn_sdpa(T, S, NH, NKV, window):
    """Dense GQA (causal, optional sliding window) vs an fp32 softmax reference."""
    D = 64
    q = rnd((1, NH, T, D)); k = rnd((1, NKV, S, D)); v = rnd((1, NKV, S, D))
    got = B.attn_sdpa(q, k, v, scale=D ** -0.5, window=window)
    rep = NH // NKV
    kk, vv = mx.repeat(k.astype(mx.float32), rep, 1), mx.repeat(v.astype(mx.float32), rep, 1)
    sc = (q.astype(mx.float32) @ kk.transpose(0, 1, 3, 2)) * D ** -0.5
    qi, kj = mx.arange(S - T, S)[:, None], mx.arange(S)[None]
    ok = kj <= qi
    if window:
        ok = ok & (kj > qi - window)
    ref = mx.softmax(mx.where(ok, sc, -mx.inf), -1) @ vv
    mx.eval(got, ref)
    assert cos(got.astype(mx.float32), ref) >= 0.99999
