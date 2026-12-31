"""portable_glue.try_portable_engram_epilogue (one core for cuda / hip / Metal): the fused tail of the hashed n-gram engram block (rms gates + value mix in one launch) equals the torch
composite of torch_ref.engram (same maths, same dtypes; fp32 reassociation only), at the real Hy4 shapes (hc 4, D 3072) and through
TorchRef.engram itself (fused path vs the composite on the same inputs)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
from kyojin_core.backends import torch_ref as TR  # noqa: E402

EPS = 1.1920929e-07
pg = pytest.importorskip("kyojin_core.ext.portable_glue")


class _ET:
    """the fused epilogue as the engram block calls it (None = not covered)"""
    @staticmethod
    def engram_epilogue(x, kp, kv_b, gate, hc_scale, pre_gamma, valid, eps):
        out = pg.try_portable_engram_epilogue(x, kp, kv_b, gate, hc_scale, pre_gamma, valid, eps, x.dtype != torch.float32)
        if out is None:
            pytest.skip("kyojin_ext without portable_engram_epilogue")
        return out

    @staticmethod
    def engram_epilogue_ok(*args):
        return pg.try_portable_engram_epilogue(*args, EPS, False) is not None


def composite(x, kp, kv_b, gate, hc_scale, pre_gamma, valid_t, eps=EPS):
    """the torch_ref.engram lines after the kv projection, verbatim"""
    T, hc, D = x.shape
    kvv = kp.reshape(T, hc + 1, D) + kv_b
    key, value = kvv[:, :hc], kvv[:, hc]
    dot = (TR._BM.rms_norm(TR._O, x, None, eps, cast_f32=True) * TR._BM.rms_norm(TR._O, key, None, eps, cast_f32=True) * gate).sum(-1) / D ** 0.5
    mag = dot.abs().clamp_min(1e-6).sqrt()
    g = torch.sigmoid(mag * (1.0 - 2.0 * (-dot > 0).float()))
    delta = (TR._BM.rms_norm(TR._O, value, None, eps, cast_f32=True) * pre_gamma)[:, None, :] * (g[:, :, None] + hc_scale)
    return (x + delta * valid_t[:, :, None]).to(x.dtype)


def _inputs(T, hc, D, dtype, seed, kp_dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    x = (r(T, hc, D) * 2.0).to(dtype)
    kp = (r(T, (hc + 1) * D) * 0.7).to(kp_dtype)
    valid = (torch.rand(T, 1, device="cuda", generator=g) > 0.2).float()
    return x, kp, r(hc + 1, D) * 0.1, r(hc, D), r(hc, D) * 0.5, r(D), valid


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("T", [1, 4, 37, 4096])
def test_hy4_shapes_match_the_composite(dtype, T):
    ET = _ET
    args = _inputs(T, 4, 3072, dtype, T)
    assert ET.engram_epilogue_ok(*args)
    out = ET.engram_epilogue(*args, EPS)
    ref = composite(*args)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    d = (out.float() - ref.float()).abs()
    tol = 2e-3 if dtype == torch.float16 else 2e-5
    assert float(d.max()) <= tol * max(1.0, float(ref.float().abs().max())), float(d.max())
    inval = args[-1].reshape(-1) == 0                                   # rows without a valid n-gram keep x exactly
    assert torch.equal(out[inval], args[0][inval])


def test_odd_width_and_streams():
    ET = _ET
    args = _inputs(9, 3, 1000, torch.float32, 7)
    out = ET.engram_epilogue(*args, EPS)
    assert float((out - composite(*args)).abs().max()) <= 2e-5 * float(composite(*args).abs().max())


def test_cpu_is_not_covered():
    ET = _ET
    args = _inputs(4, 4, 256, torch.float32, 3)
    assert not ET.engram_epilogue_ok(*(a.cpu() for a in args))
    assert not ET.engram_epilogue_ok(args[0][:, :2], *args[1:])          # stream count does not match kv_b


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_captured_step_equals_the_eager_step(dtype):
    """under stream capture the decode step takes the fused tail too: the replayed graph is bitwise the eager call (hy4 decode shape T 1)"""
    ET = _ET
    args = _inputs(1, 4, 3072, dtype, 11, kp_dtype=torch.float16)
    eager = ET.engram_epilogue(*args, EPS)                              # also the warm-up (compile) before the capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        assert ET.engram_epilogue_ok(*args)
        out = ET.engram_epilogue(*args, EPS)
    torch.cuda.current_stream().wait_stream(s)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


class _Table:
    """row table stand-in: deterministic rows of the hashed ids"""
    def __init__(self, n_rows, width):
        self.w = torch.randn(n_rows, width, generator=torch.Generator().manual_seed(1))

    def rows(self, ids):
        return self.w[torch.as_tensor(np.asarray(ids) % self.w.shape[0]).long()]


def test_through_the_engram_block(monkeypatch):
    """TorchRef.engram on a prefill chunk: fused tail vs the composite (engram_epilogue_ok forced False), same tokens and weights"""
    ng, heads, hd, hc, D, T = 3, 2, 32, 4, 256, 64
    nr = (ng - 1) * heads
    g = torch.Generator().manual_seed(0)
    w = dict(kv=torch.randn((hc + 1) * D, nr * hd, generator=g) * 0.05, kv_b=torch.randn(hc + 1, D, generator=g) * 0.1,
             lookup_norm=torch.rand(nr, hd, generator=g) + 0.5, gate=torch.randn(hc, D, generator=g), hc_scale=torch.randn(hc, D, generator=g) * 0.5,
             pre_gamma=torch.randn(D, generator=g))
    kw = dict(ngram=ng, heads=heads, hc=hc, head_dim=hd, mult=[3, 5, 7], primes=[101, 103, 107, 109], offs=[0, 101, 204, 311], token_map=list(range(64)),
              pad_id=0, table=_Table(420, hd), **{k: v.cuda() for k, v in w.items()})
    be = TR.TorchRef("cuda")
    x = torch.randn(T, hc, D, device="cuda")
    toks = torch.randint(1, 64, (T,), device="cuda", generator=torch.Generator(device="cuda").manual_seed(2))
    st = lambda: {"toks": np.empty(0, dtype=np.int64), "_tm_np": None, "_dev_w": None}
    fused = be.engram(x, toks, state=st(), **kw)
    monkeypatch.setattr(pg, "try_portable_engram_epilogue", lambda *a, **k: None)
    ref = be.engram(x, toks, state=st(), **kw)
    assert float((fused - ref).abs().max()) <= 2e-5 * float(ref.abs().max())


@pytest.mark.parametrize("xdt", [torch.float16, torch.float32])
def test_captured_engram_decode_step_equals_eager(xdt):
    """TorchRef.engram on a staged T = 1 decode row (the graph decode path): the replayed capture is bitwise the eager call. Before the
    fused tail covered capture, the captured step ran the composite tail (1 ulp off the eager fused tail): graph decode drifted from eager."""
    ng, heads, hd, hc, D = 3, 2, 32, 4, 3072
    nr = (ng - 1) * heads
    g = torch.Generator().manual_seed(5)
    w = dict(kv=torch.randn((hc + 1) * D, nr * hd, generator=g) * 0.05, kv_b=torch.randn(hc + 1, D, generator=g) * 0.1,
             lookup_norm=torch.rand(nr, hd, generator=g) + 0.5, gate=torch.randn(hc, D, generator=g), hc_scale=torch.randn(hc, D, generator=g) * 0.5,
             pre_gamma=torch.randn(D, generator=g))
    table = _Table(420, hd)
    kw = dict(ngram=ng, heads=heads, hc=hc, head_dim=hd, mult=[3, 5, 7], primes=[101, 103, 107, 109], offs=[0, 101, 204, 311], token_map=list(range(64)),
              pad_id=0, table=table, **{k: v.cuda() for k, v in w.items()})
    from kyojin_core.graph.engram_block import prepare_rows
    from kyojin_core.graph.ops import get_ops
    be = TR.TorchRef("cuda")
    st = {"toks": np.empty(0, dtype=np.int64), "_tm_np": None, "_dev_w": None}
    ids = np.array([[5, 120, 230, 330]], dtype=np.int64)
    valid = np.ones((1, 1), dtype=np.float32)
    x = (torch.randn(1, hc, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9)) * 2.0).to(xdt)
    tok = torch.tensor([7], device="cuda")
    prepare_rows(get_ops("torch"), ids, valid, st, table=table, head_dim=hd, dev=torch.device("cuda"))
    eager = be.engram(x, tok, state=st, **kw).clone()                  # warm-up too (before the capture)
    prepare_rows(get_ops("torch"), ids, valid, st, table=table, head_dim=hd, dev=torch.device("cuda"))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(gr, stream=s):
        out = be.engram(x, tok, state=st, **kw)
    torch.cuda.current_stream().wait_stream(s)
    out.zero_()
    gr.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager), float((out.float() - eager.float()).abs().max())
