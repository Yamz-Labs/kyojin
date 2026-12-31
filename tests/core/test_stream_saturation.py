# SPDX-License-Identifier: MIT
"""The 16-bit residual stream saturates at +-65504 wherever it is stored: an inf in the stream is NaN after the next RMSNorm and the reply has no
finite logit left."""
import numpy as np
import pytest

from kyojin_core.graph import block_math as BM, stream_ops as SO
from kyojin_core.graph.engram_block import qk_apply_gate
from kyojin_core.graph.ops import get_ops

BIG = 6.0e4                                                            # representable in fp16; a sum of two is not


def _finite_and_saturated(a):
    a = np.asarray(a, dtype=np.float32)
    assert np.isfinite(a).all() and a.max() == 65504.0


def _array_forms(o, x, post, pre, gate, value):
    """x [1, 2, 4] stream, every residual-stream store of the array forms"""
    _finite_and_saturated(o.to_numpy(BM.hc_post(o, x, post, x[:, 0, :])))
    _finite_and_saturated(o.to_numpy(SO.collapse(o, x, pre)))
    _finite_and_saturated(o.to_numpy(qk_apply_gate(o, x[None], value, gate)))


def test_array_forms_torch():
    torch = pytest.importorskip("torch")
    o = get_ops("torch")
    x = torch.full((1, 2, 4), BIG, dtype=torch.float16)
    _array_forms(o, x, torch.ones(1, 2), torch.ones(1, 2), torch.ones(1, 1, 1), torch.full((1, 1, 2, 4), BIG, dtype=torch.float16))


def test_mlx_stream_sites():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal GPU")
    from kyojin_core.backends import mlx_mhc_fused as F
    from kyojin_core.backends.mlx_hyper_conn import HyperConnBlocks
    from kyojin_core.ext.mlx import hc_fuse_pf as PF

    hc, H = 4, 256
    x = mx.full((1, hc, H), BIG, dtype=mx.float16)
    out = mx.full((1, H), BIG, dtype=mx.float16)
    post, comb = mx.ones((1, hc)), mx.broadcast_to(mx.eye(hc), (1, hc, hc))
    pre = mx.ones((1, hc))
    y = HyperConnBlocks._stream_sum_norm(x, pre, 1e-6, mx.ones((H,), dtype=mx.float16))
    assert np.isfinite(np.array(y.astype(mx.float32))).all()

    M = (2 + hc) * hc
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, eps_mode="outside_sqrt")
    gates = (mx.zeros((M, hc * H)), mx.zeros((M,)), mx.ones((3,)))
    nw = mx.ones((H,), dtype=mx.float16)
    for norm_w in (None, nw):                                          # collapse only / collapse + norm
        r = F.hc_residual_pre(x, post, out, comb, *gates, norm_w=norm_w, norm_eps=1e-6, pre_in=pre, **kw)
        for a in r:
            assert np.isfinite(np.array(a.astype(mx.float32))).all()
        _finite_and_saturated(np.array(r[0].astype(mx.float32)))
    ho = PF.expand(out[None], x[None], post[None])
    _finite_and_saturated(np.array(ho.astype(mx.float32)))


def test_mlx_prompt_gates_of_a_wide_fp32_stream():
    """the tensor-unit prompt path reads an fp16 copy of an fp32 stream: the copy saturates (it was inf -> NaN gates)"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal GPU")
    from kyojin_core.backends import mlx_mhc_fused as F

    hc, H, T = 4, 256, 64                                               # T >= NAX_ROWS
    x = mx.full((T, hc, H), 2.0e5, dtype=mx.float32)
    M = (2 + hc) * hc
    fn = mx.full((M, hc * H), 1.0 / (hc * H))
    out = F.hc_gates(x, fn, mx.zeros((M,)), mx.ones((3,)), hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, eps_mode="outside_sqrt")
    for a in out:
        assert np.isfinite(np.array(a)).all()


# ------------------------------------------------------------------ the Triton stream kernels: their bodies run on the CPU over a `tl` made of torch
class _Ptr:
    """a kernel argument: a flat view of a tensor + an offset (int or int tensor)"""

    def __init__(self, t, off=0):
        import torch
        self.flat, self.off = t.reshape(-1), off
        self.dtype = type("_D", (), {"element_ty": t.dtype})

    def __add__(self, off):
        return _Ptr(self.flat, self.off + off)


def _fake_tl(pid):
    import torch

    class TL:
        float16, bfloat16, float32, int64 = torch.float16, torch.bfloat16, torch.float32, torch.int64
        constexpr, static_range = int, staticmethod(range)
        exp, sqrt = staticmethod(torch.exp), staticmethod(torch.sqrt)
        where = staticmethod(torch.where)
        program_id = staticmethod(lambda axis: torch.tensor(pid[axis]))
        arange = staticmethod(lambda a, b: torch.arange(a, b))
        zeros = staticmethod(lambda shape, dtype: torch.zeros(tuple(shape), dtype=dtype))
        rsqrt = staticmethod(lambda x: 1.0 / torch.sqrt(x))
        sum = staticmethod(lambda x, axis: x.sum(axis))
        math = type("_Math", (), {"rsqrt": staticmethod(torch.rsqrt)})

        @staticmethod
        def load(p, mask=None, other=0.0):
            off = torch.as_tensor(p.off)
            if mask is None:
                return p.flat[off]
            m = torch.broadcast_to(mask, off.shape)
            return torch.where(m, p.flat[torch.where(m, off, 0)], torch.tensor(other, dtype=p.flat.dtype))

        @staticmethod
        def store(p, v, mask=None):
            off = torch.as_tensor(p.off)
            m = torch.ones(off.shape, dtype=torch.bool) if mask is None else torch.broadcast_to(mask, off.shape)
            p.flat[off[m]] = torch.broadcast_to(torch.as_tensor(v), off.shape)[m].to(p.flat.dtype)

    return TL


def _kernels():
    """the stream kernels of backends/fastops_triton.py, compiled from its source (Triton does not run without a GPU) -> ({name: body}, the program id)"""
    import ast
    import pathlib

    import kyojin_core

    names = {"_stream_to", "_hc_resid_part_k", "_stream_read_k", "_stream_write_read_k", "_hc_collapse_k", "_hc_mhc_fin_norm_k", "_norm_out"}
    tree = ast.parse((pathlib.Path(kyojin_core.__file__).parent / "backends" / "fastops_triton.py").read_text())
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in defs} == names
    for n in defs:
        n.decorator_list = []
    pid = [0, 0]
    ns = {"tl": _fake_tl(pid)}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "fastops_triton", "exec"), ns)
    return ns, pid


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_triton_stream_write_read_saturates_fp16_only(dtype):
    """sum of the two inputs, retained stream, written stream and the reads of it: finite in fp16; bf16 / fp32 keep the values past 65504"""
    torch = pytest.importorskip("torch")
    ns, pid = _kernels()
    dt, T, S, D, eps = getattr(torch, dtype), 2, 4, 8, 1e-6
    o = get_ops("torch")
    x = torch.full((T, S, D), BIG, dtype=dt)
    x[1] = 3.0                                                          # an in-range row beside the large one
    u1, u2 = torch.full((T, D), BIG, dtype=dt), torch.full((T, D), BIG, dtype=dt)
    u1[1], u2[1] = 1.0, 2.0
    up, keep, logit, norm = torch.ones(S), torch.ones(S), torch.full((S,), 4.0), torch.ones(D)
    out, y0, y1 = torch.empty_like(x), torch.empty((T, D), dtype=dt), torch.empty((T, D), dtype=dt)
    for pid[0] in range(T):
        ns["_stream_write_read_k"](*(_Ptr(a) for a in (x, u1, u2, up, keep, logit, norm, logit, norm, out, y0, y1)), D, eps, S=S, BD=D, HAS2=True, READS=2)
    assert torch.equal(out, SO.stream_write_mix(o, x, u1 + u2 if dtype != "float16" else (u1.float() + u2.float()).clamp(-65504, 65504).to(dt),
                                                up[None, :, None], keep[None, :, None]))
    assert all(torch.isfinite(a.float()).all() for a in (out, y0, y1))
    assert float(out[0].float().max()) == 65504.0 if dtype == "float16" else float(out[0].float().min()) > 1.7e5
    torch.testing.assert_close(y0.float(), torch.ones(T, D), rtol=1e-2, atol=0)        # equal columns: each normalizes to 1 (an inf read gave NaN)
    assert torch.equal(y0, y1)

    alone = torch.empty((T, D), dtype=dt)
    for pid[0] in range(T):
        ns["_stream_read_k"](*(_Ptr(a) for a in (out, logit, norm, alone)), D, eps, S=S, BD=D)
    assert torch.equal(alone, y0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_triton_hc_resid_part_saturates_fp16_only(dtype):
    torch = pytest.importorskip("torch")
    ns, pid = _kernels()
    dt, HC, D, M, MP = getattr(torch, dtype), 4, 8, 3, 16
    xp = torch.full((1, HC, D), BIG, dtype=dt)
    post, comb, out = torch.ones(1, HC), torch.eye(HC)[None], torch.full((1, D), BIG, dtype=dt)
    fn = torch.full((M, HC * D), 1.0 / (HC * D))
    s, part = torch.empty_like(xp), torch.empty((1, MP + 1))
    ns["_hc_resid_part_k"](*(_Ptr(a) for a in (xp, post, out, comb, fn, s, part)), D, HC * D, M=M, MP=MP, HC=HC, BD=D, NCH=1)
    assert torch.equal(s, BM.hc_post(get_ops("torch"), xp, post, out, comb=comb))
    if dtype == "float16":
        _finite_and_saturated(s.numpy())
    else:
        assert float(s.float().min()) > 1.1e5                           # past the fp16 range and kept
    seen = s.float().reshape(HC * D)                                    # the gate partials read the stored values
    assert torch.isfinite(part).all()
    torch.testing.assert_close(part[0, :M], fn @ seen)
    torch.testing.assert_close(part[0, MP], (seen * seen).sum())


def _four_large_streams(torch, dt):
    """x [1, 4, 8] + weights 0.6: the columns of +-65504 collapse to +-157210, past the fp16 range; the others stay inside it"""
    x = torch.full((1, 4, 8), 100.0, dtype=dt)
    x[:, :, 0], x[:, :, 1] = 65504.0, -65504.0
    return x, torch.full((1, 4), 0.6)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_triton_hc_collapse_saturates_fp16_only(dtype):
    torch = pytest.importorskip("torch")
    ns, pid = _kernels()
    dt = getattr(torch, dtype)
    x, pre = _four_large_streams(torch, dt)
    x[0, 2, 2] = float("nan")
    out = torch.empty((1, 8), dtype=dt)
    ns["_hc_collapse_k"](*(_Ptr(a) for a in (x, pre, out)), 8, HC=4, BD=8)
    torch.testing.assert_close(out, SO.collapse(get_ops("torch"), x, pre), rtol=0, atol=0, equal_nan=True)        # as the array form
    assert torch.isnan(out[0, 2])
    if dtype == "float16":
        assert out[0, :2].tolist() == [65504.0, -65504.0]
    else:
        assert float(out[0, 0]) > 1.5e5 and float(out[0, 1]) < -1.5e5   # past the fp16 range and kept


@pytest.mark.parametrize("onepass", [True, False])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_triton_hc_finalize_collapse_saturates_fp16_only(dtype, onepass):
    """the collapse inside the fused gates + collapse + norm kernel, in one read of the row and in column chunks"""
    torch = pytest.importorskip("torch")
    ns, pid = _kernels()
    ns["_mhc_gates"] = lambda *a, **k: None                             # the stream weights come from pre_in
    dt, D, eps = getattr(torch, dtype), 8, 1e-6
    x, pre = _four_large_streams(torch, dt)

    def run():
        out, part, none = torch.empty((1, D), dtype=dt), torch.zeros((1, 2)), torch.zeros(1)
        ns["_hc_mhc_fin_norm_k"](*(_Ptr(a) for a in (part, x, none, none, torch.ones(D), pre, none, none, none, out)), 4 * D, D, eps, eps, 2.0, eps,
                                 NCH=1, NCHP=1, HC=4, MP=1, ITERS=0, OUTSIDE=True, HAS_NORM=True, EXT=True, WRITE_PRE=False,
                                 BD=D if onepass else D // 2, ONEPASS=onepass)
        return out.float()

    col = SO.collapse(get_ops("torch"), x, pre).float()                 # the array form: saturated in fp16 only
    torch.testing.assert_close(run(), col * torch.rsqrt((col * col).mean() + eps), rtol=1e-2, atol=0)
    x[0, 2, 2] = float("nan")
    assert torch.isnan(run()).all()                                     # a NaN stays one (the norm spreads it over the row)
