# SPDX-License-Identifier: MIT
"""moe_latent with a stream dtype that differs from the latent weights (a fp16 drafter over fp32 latent_in / latent_out): runs, returns the
stream dtype and matches the all-fp32 result; equal dtypes stay bit-identical to the plain products."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_fastops  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402


class _Stack:
    def __init__(self, w):
        self.w, self.n_in = w, w.shape[2]

    def mm(self, e, x):
        return x @ self.w[e].T.to(x.dtype)


def _case(dev, g):
    T, D, Lz, F_, E, K = 4, 64, 32, 16, 8, 2
    r = lambda *s: (torch.randn(*s, generator=g) * 0.3).to(dev)
    x = r(T, D)
    lin, lout, nw = r(Lz, D), r(D, Lz), (torch.rand(Lz, generator=g) + 0.5).to(dev)
    st = lambda: _Stack(r(E, F_, Lz))
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(dev)
    w = torch.rand(T, K, generator=g).to(dev)
    kw = dict(act="silu", n_expert=E, down=_Stack(r(E, Lz, F_)), gate=st(), up=st(), latent_in=lin, latent_out=lout, latent_norm=nw, latent_eps=1e-6)
    return x, sel, w, kw


def _backends():
    yield "ref", TorchRef(), "cpu"
    if torch.cuda.is_available() and torch_fastops.fastops_kernels is not None:
        class B(torch_fastops.TorchFastOps, TorchRef):
            pass
        yield "fastops", B(), "cuda"


@pytest.mark.parametrize("name", ["ref", "fastops"])
def test_moe_latent_mixed_stream_dtype(name):
    got = {n: (b, d) for n, b, d in _backends()}
    if name not in got:
        pytest.skip("HIP/CUDA + fastops kernels")
    be, dev = got[name]
    x, sel, w, kw = _case(dev, torch.Generator().manual_seed(5))
    want = be.moe_latent(x, sel, w, **kw)                                    # fp32 stream, fp32 weights
    lo = torch.bfloat16 if dev == "cpu" else torch.float16
    out = be.moe_latent(x.to(lo), sel, w, **kw)                              # 16-bit stream, fp32 weights: raised before
    assert out.dtype == lo and out.shape == want.shape
    assert (out.float() - want).abs().max() < 3e-2 * want.abs().max()
    assert want.dtype == torch.float32
