"""kda decode rows (T <= 8) through the fused kernel (flag kda_dec_fused, default on; V1's G10b kda_decode_fused.kda_decode) == the op-by-op graph: random GLM-5.3
head geometry (dk = dv = 128, conv 4, ranks 128) at a small width, fp16 stream on the GPU, a 5-token call, 3 single tokens and a 4-token call carried
through the state (conv window + S). Both 16-bit paths are checked against the fp32 sequential reference (CPU) on the same inputs; the fused one must not
be worse than the stock fp16 graph by more than its extra fp16 roundings, and its states must match."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import fired as FD  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

H, HEADS, DK, K = 256, 2, 128, 4
P = HEADS * DK
CALLS = (5, 1, 1, 1, 4)
PARAMS = dict(heads=HEADS, dk=DK, dv=DK, conv_k=K, eps=1e-5, lower_bound=-5.0)


def _weights(seed=0):
    r = np.random.default_rng(seed)
    g = lambda *s, sc=1.0: (r.standard_normal(s) * sc).astype(np.float32)                  # noqa: E731
    w = dict(qkv=g(3 * P, H, sc=H ** -0.5), conv=g(3 * P, 1, K, sc=0.5), f_a=g(DK, H, sc=H ** -0.5), b=g(HEADS, H, sc=H ** -0.5), g_a=g(DK, H, sc=H ** -0.5),
             f_b=g(P, DK, sc=DK ** -0.5), g_b=g(P, DK, sc=DK ** -0.5), A_log=g(HEADS, sc=0.5), dt_bias=g(P, sc=0.5), o_norm=1 + g(DK, sc=0.1), o=g(H, P, sc=P ** -0.5))
    return w, g(sum(CALLS), H)


def _run(w, x, dtype, device):
    be = MLXBackend()
    with mx.stream(device):
        k = {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else dtype) for n, v in w.items()}
        xs = mx.array(x).astype(dtype)
        st, out, t = {}, [], 0
        for n in CALLS:
            out.append(be.kda(xs[t:t + n], state=st, **k, **PARAMS)); t += n
        y = mx.concatenate(out, 0).astype(mx.float32)
        mx.eval(y, st["hist"], st["S"])
    return np.array(y), np.array(st["hist"].astype(mx.float32)), np.array(st["S"])


def _fires():
    return FD.STATS.get("kda_dec_fused.fire", 0)


@pytest.mark.parametrize("seed", [0, 1])
def test_kda_decode_rows_take_the_fused_kernel_and_match_the_graph(monkeypatch, seed):
    w, x = _weights(seed)
    y32, h32, s32 = _run(w, x, mx.float32, mx.cpu)                                         # fp32 sequential reference
    n0 = _fires()
    with monkeypatch.context() as m:                                                       # no row count fits the fused kernel: the op-by-op graph (reference)
        m.setattr("kyojin_core.backends.mlx_kda.DEC_FUSED_MAX_TOKENS", 0)
        m.setattr("kyojin_core.backends.mlx_kda.DEC_FUSED_MAX", 0)
        ys, hs, ss = _run(w, x, mx.float16, mx.gpu)
    assert _fires() == n0, "the op-by-op graph never fires the fused kernel"
    yf, hf, sf = _run(w, x, mx.float16, mx.gpu)
    assert _fires() == n0 + len(CALLS), "every decode call (T <= 8) takes the fused kernel by default"
    top = np.abs(y32).max()
    assert top > 1e-2 and np.isfinite(yf).all()
    err_f, err_s = np.abs(yf - y32).max(), np.abs(ys - y32).max()
    assert err_f <= max(2.0 * err_s, 4e-3 * top), (err_f, err_s, top)
    np.testing.assert_array_equal(hf, hs)                                                   # the conv window: raw qkv rows, exact in both
    np.testing.assert_allclose(sf, s32, atol=3e-3 * np.abs(s32).max())


def _calls(w, x, sizes, dtype=mx.float16):
    be = MLXBackend()
    with mx.stream(mx.gpu):
        k = {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else dtype) for n, v in w.items()}
        xs = mx.array(x).astype(dtype)
        st, out, t = {}, [], 0
        for n in sizes:
            out.append(be.kda(xs[t:t + n], state=st, **k, **PARAMS)); t += n
        y = mx.concatenate(out, 0).astype(mx.float32)
        mx.eval(y, st["hist"], st["S"])
    return np.array(y), np.array(st["hist"].astype(mx.float32)), np.array(st["S"])


def _core_inputs(w, x, dt=mx.float16):
    be = MLXBackend()
    k = {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else dt) for n, v in w.items()}
    xs = mx.array(x).astype(dt)
    raw = be._linear(xs, k["qkv"])
    fbg = mx.concatenate([be._linear(xs, k["f_a"]).astype(dt), be._linear(xs, k["b"]).astype(dt), be._linear(xs, k["g_a"]).astype(dt)], -1)
    kw = dict(dk=DK, eps=PARAMS["eps"], lower_bound=PARAMS["lower_bound"], heads=HEADS, dt=dt, conv=k["conv"], f_b=k["f_b"], g_b=k["g_b"],
              A_log=k["A_log"], dt_bias=k["dt_bias"], o_norm=k["o_norm"])
    r = np.random.default_rng(7)
    hist = mx.array(r.standard_normal((3, 3 * P)).astype(np.float16).astype(np.float32))
    S = mx.array((r.standard_normal((1, HEADS, DK, DK)) * 0.1).astype(np.float32))
    return raw.reshape(1, len(x), -1), fbg.reshape(1, len(x), -1), hist, S, kw


@pytest.mark.parametrize("T", [9, 12, 16])
def test_verify_rows_past_8_chain_fused_launches_exactly(T):
    """T in (8, 16]: KdaDecode.rows (consecutive <= 8-row launches chained through the conv window and S) == the same rows as separate kernel calls
    of 8 then T - 8 rows from the carried state (bitwise: the recurrence is row-sequential, the carried states round-trip exactly)"""
    from kyojin_core.backends import mlx_kda as MK
    w, _ = _weights(3)
    x = np.random.default_rng(T).standard_normal((T, H)).astype(np.float32)
    with mx.stream(mx.gpu):
        raw, fbg, hist, S, kw = _core_inputs(w, x)
        y, cs, st = MK.KdaDecode(None, (), **kw).rows((raw[0], fbg[0]), hist, S, None)
        y1, c1, s1 = MK._kda_dec_core(raw[:, :8], fbg[:, :8], hist, S, **kw)
        y2, c2, s2 = MK._kda_dec_core(raw[:, 8:], fbg[:, 8:], c1[0].astype(mx.float32), s1, **kw)
        mx.eval(y, cs, st, y1, y2, c2, s2)
    np.testing.assert_array_equal(np.array(y.astype(mx.float32)), np.array(mx.concatenate([y1, y2], 1)[0].astype(mx.float32)))
    np.testing.assert_array_equal(np.array(cs), np.array(c2[0].astype(mx.float32)))
    np.testing.assert_array_equal(np.array(st), np.array(s2))


@pytest.mark.parametrize("T", [12, 16])
def test_wide_verify_call_is_fused_and_matches_fp32(monkeypatch, T):
    """a T-row kda call (8 < T <= 16) takes the fused path by default and stays within the fused 16-bit error of the fp32 sequential reference"""
    w, _ = _weights(6)
    x = np.random.default_rng(T).standard_normal((T + 1, H)).astype(np.float32)
    n0 = _fires()
    yf, hf, sf = _calls(w, x, (1, T))
    assert _fires() == n0 + 2
    be = MLXBackend()
    with mx.stream(mx.cpu):
        k = {n: mx.array(v) for n, v in w.items()}
        st, out = {}, []
        xs = mx.array(x)
        out = [be.kda(xs[:1], state=st, **k, **PARAMS), be.kda(xs[1:], state=st, **k, **PARAMS)]
        y32 = np.array(mx.concatenate(out, 0)); s32 = np.array(st["S"])
    top = np.abs(y32).max()
    assert np.abs(yf - y32).max() <= 6e-3 * top, (np.abs(yf - y32).max(), top)
    np.testing.assert_allclose(sf, s32, atol=3e-3 * np.abs(s32).max())


def test_fused_max_caps_the_wide_call(monkeypatch):
    w, _ = _weights(4)
    x = np.random.default_rng(0).standard_normal((17, H)).astype(np.float32)
    n0 = _fires()
    _calls(w, x, (17,))
    assert _fires() == n0, "past MK.DEC_FUSED_MAX (16 rows): the stock path"


def test_rewind_past_8_kept_rows():
    """the verify rewind (spec/kda_rec) of a 14-row fused call keeping 11 rows == an 11-row call from the same state"""
    w, _ = _weights(5)
    x = np.random.default_rng(1).standard_normal((15, H)).astype(np.float32)
    be = MLXBackend()
    with mx.stream(mx.gpu):
        k = {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else mx.float16) for n, v in w.items()}
        xs = mx.array(x).astype(mx.float16)
        st = {}
        be.kda(xs[:1], state=st, **k, **PARAMS)
        before = {"hist": st["hist"], "S": st["S"]}
        be._rec_cap = []
        be.kda(xs[1:], state=st, **k, **PARAMS)
        (_, fn, arrays), = be._rec_cap
        be._rec_cap = None
        assert arrays[0].shape[0] == 14
        got = fn(arrays, 11, before)
        st2 = {"hist": before["hist"], "S": before["S"]}
        be.kda(xs[1:12], state=st2, **k, **PARAMS)
        mx.eval(got["hist"], got["S"], st2["hist"], st2["S"])
    np.testing.assert_array_equal(np.array(got["hist"]), np.array(st2["hist"]))
    np.testing.assert_array_equal(np.array(got["S"]), np.array(st2["S"]))


Q8_ROLES = ("f_a", "b", "g_a", "f_b", "g_b")


def _q8(wf):
    """q8_0 of a float [n, k] -> (Pack, the exact stored values as float32)"""
    from kyojin_core.ext.mlx import foreign_pack as FP
    n, k = wf.shape
    blk = wf.reshape(n, k // 32, 32)
    d = (np.abs(blk).max(-1) / 127).astype(np.float16)
    q = np.clip(np.rint(blk / np.maximum(d.astype(np.float32), 1e-12)[..., None]), -127, 127).astype(np.int8)
    return FP.Pack("q8_0", n, k, q.reshape(n, k).view(np.uint8), d), (q.astype(np.float32) * d.astype(np.float32)[..., None]).reshape(n, k)


def _run_q8(w, x, device=mx.gpu):
    from kyojin_core.ext.mlx import foreign_linear as FL
    be = MLXBackend()
    with mx.stream(device):
        k = {}
        for n, v in w.items():
            if n in Q8_ROLES:
                k[n] = FL.make_linear(_q8(v)[0], out_dtype=mx.float16)
            else:
                k[n] = mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else mx.float16)
        xs = mx.array(x).astype(mx.float16)
        st, out, t = {}, [], 0
        for n in CALLS:
            out.append(be.kda(xs[t:t + n], state=st, **k, **PARAMS)); t += n
        y = mx.concatenate(out, 0).astype(mx.float32)
        mx.eval(y, st["hist"], st["S"])
    return np.array(y), np.array(st["hist"].astype(mx.float32)), np.array(st["S"])


@pytest.mark.parametrize("seed", [0, 1])
def test_q8_0_small_projections_take_the_fused_kernel(monkeypatch, seed):
    """stored q8_0 f_a / b / g_a / f_b / g_b (GGUF packs): decode rows take the fused kernel (f_b / g_b read as stored, exact weights) and match the
    op-by-op graph on the same stored weights as closely as the dense case does (both against the fp32 reference on the dequantized weights)"""
    w, x = _weights(seed)
    wd = dict(w, **{n: _q8(w[n])[1] for n in Q8_ROLES})
    y32, h32, s32 = _run(wd, x, mx.float32, mx.cpu)
    n0 = _fires()
    with monkeypatch.context() as m:                                                       # no row count fits the fused kernel: the op-by-op graph (reference)
        m.setattr("kyojin_core.backends.mlx_kda.DEC_FUSED_MAX_TOKENS", 0)
        m.setattr("kyojin_core.backends.mlx_kda.DEC_FUSED_MAX", 0)
        ys, hs, ss = _run_q8(w, x)
    assert _fires() == n0
    yf, hf, sf = _run_q8(w, x)
    assert _fires() == n0 + len(CALLS), "q8_0 small projections no longer keep the op-by-op graph"
    top = np.abs(y32).max()
    assert top > 1e-2 and np.isfinite(yf).all()
    err_f, err_s = np.abs(yf - y32).max(), np.abs(ys - y32).max()
    assert err_f <= max(2.0 * err_s, 4e-3 * top), (err_f, err_s, top)
    np.testing.assert_array_equal(hf, hs)
    np.testing.assert_allclose(sf, s32, atol=3e-3 * np.abs(s32).max())


def test_q8_0_kernel_reads_the_stored_values_exactly():
    """the q8_0 kernel variant == the dense variant fed the exact dequantized f_b / g_b (both fp32 products of the same values; same sums)"""
    from kyojin_core.ext.mlx import foreign_linear as FL, kda_decode_fused as GS
    w, x = _weights(3)
    T = 3
    r = np.random.default_rng(7)
    with mx.stream(mx.gpu):
        raw = mx.array(r.standard_normal((1, T, 3 * P)).astype(np.float32)).astype(mx.float16)
        fbg = mx.array(r.standard_normal((1, T, 2 * DK + HEADS)).astype(np.float32)).astype(mx.float16)
        conv = mx.array(w["conv"]).astype(mx.float16).reshape(-1, 4, 1)
        hist = mx.zeros((1, 3, 3 * P), mx.float16)
        S = mx.array(r.standard_normal((1, HEADS, DK, DK)).astype(np.float32) * 0.1)
        al, dtb, on = (mx.array(w[n].reshape(-1)) for n in ("A_log", "dt_bias", "o_norm"))
        consts = mx.array([1e-6 / DK, 1e-5, -5.0], dtype=mx.float32)
        qp = {n: _q8(w[n]) for n in ("f_b", "g_b")}
        devs = {n: FL.make_linear(qp[n][0], out_dtype=mx.float16).dev for n in qp}
        parts = {n: (devs[n].qs, devs[n].meta, devs[n].gs) for n in qp}
        # dense reference of the same values: fp16 holds them only when code * scale is exact in fp16, so compare in a float32-weight build of the kernel
        y8 = GS.kda_decode(raw, fbg, conv, hist, S, al, dtb, on, parts["f_b"], parts["g_b"], consts, heads=HEADS, out_dtype=mx.float16)
        yd = GS.kda_decode(raw, fbg, conv, hist, S, al, dtb, on, *(mx.array(qp[n][1]).astype(mx.float16) for n in ("f_b", "g_b")), consts,
                           heads=HEADS, out_dtype=mx.float16)
        mx.eval(y8, yd)
    exact = all(np.array_equal(qp[n][1], qp[n][1].astype(np.float16).astype(np.float32)) for n in qp)
    for a, b in zip(y8, yd):
        a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=2e-3 * max(1.0, np.abs(b).max()))
