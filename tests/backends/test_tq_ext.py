# SPDX-License-Identifier: MIT
"""Native TurboQuant decode / verify kernels (ext/csrc/kv/tq_attn.cu, CUDA and HIP): write vs the torch encoder, attention vs the torch reference
(tq_torch.attn_fallback) and, with the rel-bias + sink logit, vs a dense softmax; K and V of different code widths; captured replay at a device length."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.kv import tq_format as F  # noqa: E402
from kyojin_core.kv import tq_static as TQ  # noqa: E402
from kyojin_core.kv import tq_torch as TT  # noqa: E402

from kyojin_core.backends.torch_kv import tq_attn as TK  # noqa: E402
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or TK.ext() is None, reason="needs a GPU and the native ext with tq_attn")
DEV = torch.device("cuda")


def _store(L, hk, D, bits, sink, window, seed=0, vbits=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    st = {}
    TQ.alloc(st, L + 64, hk, D, (bits, vbits or bits, sink, window), DEV)
    k = torch.randn(L, hk * D, generator=g).to(DEV)
    v = torch.randn(L, hk * D, generator=g).to(DEV)
    TQ._write(st, *TQ._rot(k, v, hk, D, TT.rot_matrix(D, DEV)), 0)
    st["n"] = L
    return st


def _pools(st):
    return (st["tq_kw"], st["tq_ks"]), (st["tq_vw"], st["tq_vs"]), (st["tq_sk"], st["tq_sv"])


def _check(o, ref, tc=False):
    """tc: the pool pass ran on tensor cores (fp16 q, probabilities and products, fp32 accumulation): twice the max-abs bound, same cosine"""
    o, ref = o.float(), ref.float()
    rel = ((o - ref).abs().max() / ref.abs().max()).item()
    cos = torch.nn.functional.cosine_similarity(o.reshape(-1, o.shape[-1]), ref.reshape(-1, ref.shape[-1]), dim=-1).min().item()
    assert rel <= F.TOL_ATTN_REL * (2 if tc else 1) and cos >= F.TOL_ATTN_COS, (rel, cos)


def _tc(D, hq, hk, T, bits, sink, window):
    return TK._qdec_cfg(D, hq, hk, T, bits, bits, D ** -0.5, sink, window) is not None


@pytest.mark.parametrize("D,hq,hk", [(256, 24, 4), (256, 16, 2), (128, 24, 8), (64, 8, 2)])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("L,window", [(37, 256), (2000, 256), (2000, 0), (9000, 256)])
def test_attn_vs_reference(D, hq, hk, bits, T, L, window):
    if window == 0 and T > 1:
        pytest.skip("window 0: decode rows only")
    st = _store(L, hk, D, bits, 4, window, seed=L + T)
    kp, vp, sk = _pools(st)
    q = torch.randn(1, hq, T, D, device=DEV, dtype=torch.float16)
    lens = torch.tensor([L], dtype=torch.int32, device=DEV)
    ring = (st["tq_rk"], st["tq_rv"]) if window else None
    kw = dict(scale=D ** -0.5, window=window, sink_n=4, kbits=bits, vbits=bits)
    o = TK.attend(q, kp, vp, sk, ring, lens, **kw)
    ref = TT.attn_fallback(q, kp, vp, sk, TQ._ring_linear(st, L), length=L, **kw)
    _check(o, ref, _tc(D, hq, hk, T, bits, 4, window))


mixed = pytest.mark.skipif(torch.cuda.is_available() and not TK.widths_ok(128, 6, 4), reason="ext built before the mixed code widths")


@mixed
@pytest.mark.parametrize("kb,vb", [(6, 4), (4, 6), (5, 4), (6, 5), (2, 3), (3, 6), (4, 2)])
@pytest.mark.parametrize("D,hq,hk,T", [(128, 24, 8, 1), (128, 20, 4, 3), (256, 24, 4, 1), (64, 8, 2, 8)])
def test_attn_mixed_widths_vs_reference(kb, vb, D, hq, hk, T):
    """row blocks rounded up to a power of two: the padding rows write nothing"""
    L = 3000
    st = _store(L, hk, D, kb, 4, 256, seed=kb * vb, vbits=vb)
    q = torch.randn(1, hq, T, D, device=DEV, dtype=torch.float16)
    kw = dict(scale=D ** -0.5, window=256, sink_n=4, kbits=kb, vbits=vb)
    o = TK.attend(q, *_pools(st), (st["tq_rk"], st["tq_rv"]), torch.tensor([L], dtype=torch.int32, device=DEV), **kw)
    ref = TT.attn_fallback(q, *_pools(st), TQ._ring_linear(st, L), length=L, **kw)
    _check(o, ref, TK._qdec_cfg(D, hq, hk, T, kb, vb, D ** -0.5, 4, 256) is not None)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("T", [1, 4])
def test_attn_bias_sink_vs_dense(T, bits):
    """near keys (closer than ext) get the table, the sink logit is one more softmax term of value zero"""
    D, hq, hk, ext, L, W = 128, 24, 8, 128, 3000, 256
    st = _store(L, hk, D, bits, 4, W, seed=7)
    kp, vp, sk = _pools(st)
    q = torch.randn(1, hq, T, D, device=DEV, dtype=torch.float16)
    tab, snk = torch.randn(T, hq, ext, device=DEV), torch.randn(T, hq, device=DEV)
    o = TK.attend(q, kp, vp, sk, (st["tq_rk"], st["tq_rv"]), torch.tensor([L], dtype=torch.int32, device=DEV),
                  scale=D ** -0.5, window=W, sink_n=4, kbits=bits, vbits=bits, bias=(tab, snk, ext))
    R, j = TT.rot_matrix(D, DEV), torch.arange(L, device=DEV)
    pool = [TT.tq_read(w[0, :, :L], s[0, :, :L], bits=bits, dim=D).float() for w, s in (kp, vp)]
    ref = torch.zeros(1, hq, T, D, device=DEV)
    for t in range(T):
        p = L - T + t
        fp = TQ._past(st, L, "k"), TQ._past(st, L, "v")                        # sink and the last W rows at fp16
        ring = [torch.stack([st["tq_r" + c][0, :, a % st["tq_rk"].shape[2]] for a in range(L - W - T, L)], 1).float() for c in "kv"]
        K, V = (x.clone() for x in pool)
        for x, f, r in zip((K, V), fp, ring):
            x[:, :4] = f[:, :4].float()
            x[:, p - W + 1:] = r[:, p - W + 1 - (L - W - T):]
        s = (q[0, :, t].float() @ R.T * D ** -0.5)[:, None] @ K.repeat_interleave(hq // hk, 0).transpose(1, 2)      # [hq, 1, L]
        s, d = s[:, 0], p - j
        near = (d >= 0) & (d < ext)
        s[:, near] += tab[t][:, d[near]]
        s[:, j > p] = float("-inf")
        a = torch.softmax(torch.cat([s, snk[t][:, None]], 1), 1)[:, :L]
        ref[0, :, t] = (a[:, None] @ V.repeat_interleave(hq // hk, 0))[:, 0] @ R
    _check(o, ref, _tc(D, hq, hk, T, bits, 4, W))


@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_write_vs_torch(D, bits):
    hk, T, L = 4, 8, 600
    st = _store(L, hk, D, bits, 4, 256)
    ref = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    g = torch.Generator(device="cpu").manual_seed(D + bits)
    k = torch.randn(T, hk * D, generator=g).to(DEV)
    v = torch.randn(T, hk * D, generator=g).to(DEV)
    p = torch.tensor([1, 2, 300, 301, 302, 303, 500, 599], device=DEV)
    TK.write(st, k, v, p, hk, D)
    TQ._write_dev(ref, *TQ._rot(k, v, hk, D, TT.rot_matrix(D, DEV)), p)
    for c in ("k", "v"):
        a = TT.unpack_codes(st[f"tq_{c}w"][0][:, p], bits, D)
        b = TT.unpack_codes(ref[f"tq_{c}w"][0][:, p], bits, D)
        bad = (a != b).float().mean().item()
        assert bad <= 2e-3, bad                           # a code differs only where y / |y| is within an fp32 ulp of a midpoint (FWHT vs GEMM order)
        assert (a - b).abs().max().item() <= 1            # ... and then by one level
        # the vector scale is |y| / |codewords|: one flipped code moves it, and with it every decoded value of that vector (so codes are compared, not values)
        torch.testing.assert_close(st[f"tq_{c}s"][0][:, p].float(), ref[f"tq_{c}s"][0][:, p].float(), atol=0, rtol=1e-2)
        torch.testing.assert_close(st[f"tq_s{c}"][:, :, :4].float(), ref[f"tq_s{c}"][:, :, :4].float(), atol=2e-3, rtol=2e-3)   # row 4 = junk row
        torch.testing.assert_close(st[f"tq_r{c}"].float(), ref[f"tq_r{c}"].float(), atol=2e-3, rtol=2e-3)


def test_captured_replay_tracks_device_length():
    D, hq, hk, L = 256, 24, 4, 5000
    st = _store(L + 40, hk, D, 4, 4, 256)
    kp, vp, sk = _pools(st)
    q = torch.randn(1, hq, 1, D, device=DEV, dtype=torch.float16)
    lens = torch.tensor([L], dtype=torch.int32, device=DEV)
    ring = (st["tq_rk"], st["tq_rv"])
    kw = dict(scale=D ** -0.5, window=256, sink_n=4, kbits=4, vbits=4)
    out = torch.empty(1, hq, 1, D, device=DEV, dtype=torch.float16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        TK.attend(q, kp, vp, sk, ring, lens, out=out, **kw)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        TK.attend(q, kp, vp, sk, ring, lens, out=out, **kw)
    for n in (L, L + 17, L + 40):
        lens.fill_(n)
        g.replay()
        torch.cuda.synchronize()
        _check(out, TT.attn_fallback(q, kp, vp, sk, TQ._ring_linear(st, n), length=n, **kw), _tc(D, hq, hk, 1, 4, 4, 256))


@pytest.mark.parametrize("D,hq,hk", [(256, 24, 4), (128, 24, 8), (256, 16, 2)])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("T", [1, 2, 8])
def test_tensor_core_pool_vs_cuda_core_pool(D, hq, hk, bits, T, monkeypatch):
    """the qdec.cu (TQHM) pool pass and the tq_attn.cu pool pass give the same attention"""
    if TK._qdec_cfg(D, hq, hk, T, bits, bits, D ** -0.5, 4, 256) is None:
        pytest.skip("no tensor-core pool pass for this shape / platform")
    L = 7000
    st = _store(L, hk, D, bits, 4, 256, seed=T + bits)
    kp, vp, sk = _pools(st)
    q = torch.randn(1, hq, T, D, device=DEV, dtype=torch.float16)
    lens = torch.tensor([L], dtype=torch.int32, device=DEV)
    kw = dict(scale=D ** -0.5, window=256, sink_n=4, kbits=bits, vbits=bits)
    o = TK.attend(q, kp, vp, sk, (st["tq_rk"], st["tq_rv"]), lens, **kw)
    monkeypatch.setattr(TK, "_qdec_kernel", lambda cfg: None)
    ref = TK.attend(q, kp, vp, sk, (st["tq_rk"], st["tq_rv"]), lens, **kw)
    _check(o, ref, True)


@pytest.mark.parametrize("sink,window,T", [(4, 64, 1), (4, 64, 5), (0, 64, 1), (4, 0, 1)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_growing_cache_fused_vs_scored(monkeypatch, sink, window, T, dtype):
    """the shared growing cache (engine/tq_cache.TQPool) through the device kernels == its score path, sink / ring present or not"""
    D, c = 128, TT.TQKVCache(6, 6, sink, window)
    for n in (300, 7, T):
        c.update_and_fetch(*(torch.randn(1, 4, n, D, device=DEV, dtype=dtype) for _ in range(2)))
    q, ran, real = torch.randn(1, 8, T, D, device=DEV, dtype=dtype), [], TK.attend
    monkeypatch.setattr(TK, "attend", lambda *a, **k: ran.append(1) or real(*a, **k))
    _check(c.attend(q, D ** -0.5), c.scored(q, D ** -0.5), _tc(D, 8, 4, T, 6, sink, window))
    assert ran
