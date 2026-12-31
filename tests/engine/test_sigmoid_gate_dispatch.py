"""sigmoid_gate: one math body (graph/block_math), one dispatcher; every backend honours round_sigmoid with the Backend signature."""
import importlib
import inspect

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backend import Backend
from kyojin_core.graph import block_math as BM
from kyojin_core.graph.ops import get_ops


def _ref(x, g, round_sigmoid):             # the old graph_backend / TorchRef bodies, copied
    if round_sigmoid:
        return x * torch.sigmoid(g.float()).to(g.dtype)
    return (x.float() * torch.sigmoid(g.float())).to(x.dtype)


def _inputs():
    t = torch.Generator().manual_seed(3)
    x = torch.randn(5, 64, generator=t).to(torch.float16)
    g = torch.randn(5, 64, generator=t).to(torch.bfloat16)
    return x, g


@pytest.mark.parametrize("rs", [False, True])
def test_block_math_matches_old_bodies(rs):
    x, g = _inputs()
    torch.testing.assert_close(BM.sigmoid_gate(get_ops("torch"), x, g, rs), _ref(x, g, rs), rtol=0, atol=0)


@pytest.mark.parametrize("rs", [False, True])
def test_dispatcher_fast_only_when_not_rounded(rs):
    x, g = _inputs()
    fast = lambda a, b: a * 0
    fb = lambda a, b, r: ("fb", r)
    out = BM.dispatch_sigmoid_gate(x, g, rs, fast=fast, ok=lambda a, b: True, fallback=fb)
    assert (out == ("fb", True)) if rs else torch.is_tensor(out)
    assert BM.dispatch_sigmoid_gate(x, g, rs, fast=fast, ok=lambda a, b: False, fallback=fb) == ("fb", rs)
    assert BM.dispatch_sigmoid_gate(x, g, rs, fallback=fb) == ("fb", rs)


@pytest.mark.parametrize("rs", [False, True])
def test_make_sigmoid_gate_fast_and_fallback(rs):
    x, g = _inputs()
    sg = BM.make_sigmoid_gate("torch", fast=lambda a, b: a + 1, ok=lambda a, b: a.shape == b.shape)
    if rs:
        torch.testing.assert_close(sg(x, g, rs), _ref(x, g, True), rtol=0, atol=0)
    else:
        torch.testing.assert_close(sg(x, g), x + 1, rtol=0, atol=0)


@pytest.mark.parametrize("mod,cls", [
    ("kyojin_core.backends.cuda.backend", "CudaBackend"),
    ("kyojin_core.backends.torch_fuse", "TorchFuse"),
    ("kyojin_core.backends.torch_ref", "TorchRef"),
    ("kyojin_core.graph.shared_blocks", "SharedBlocks"),
])
def test_signature_and_round_sigmoid_honoured(mod, cls):
    try:
        c = getattr(importlib.import_module(mod), cls)
    except Exception as e:                  # no triton / cuda stack on this box
        pytest.skip(f"{mod}: {e}")
    p = inspect.signature(c.sigmoid_gate).parameters
    want = inspect.signature(Backend.sigmoid_gate).parameters
    assert list(p) == list(want) and p["round_sigmoid"].kind is inspect.Parameter.KEYWORD_ONLY and p["round_sigmoid"].default is False
    if cls == "TorchFuse":
        x, g = _inputs()

        class _H(c, importlib.import_module("kyojin_core.backends.torch_ref").TorchRef):                         # mixin: next class in the MRO is the reference
            pass
        self = object.__new__(_H)
        for rs in (False, True):
            torch.testing.assert_close(c.sigmoid_gate(self, x, g, round_sigmoid=rs), _ref(x, g, rs), rtol=0, atol=0)
        assert not torch.equal(c.sigmoid_gate(self, x, g, round_sigmoid=False), c.sigmoid_gate(self, x, g, round_sigmoid=True))


@pytest.mark.parametrize("rs", [False, True])
def test_dispatcher_fast_rounded_kernel(rs):
    x, g = _inputs()
    out = BM.dispatch_sigmoid_gate(x, g, rs, fast=lambda a, b: "fast", fast_rounded=True, fallback=lambda a, b, r: ("fb", r))
    assert out == ("fast" if rs else ("fb", False))


def test_cuda_blocks_rmsnorm_fallback_is_block_math():
    try:
        from kyojin_core.backends.torch_kernels import CUDA as B
    except Exception as e:
        pytest.skip(str(e))
    x, w = torch.randn(11, 96), torch.randn(96)
    old = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w          # the former inline body
    torch.testing.assert_close(B.rmsnorm(x, w, 1e-6), old, rtol=0, atol=0)


def test_mlx_rms_adapters_share_one_body():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_hc_qsa_ple as Q
    x = mx.random.normal((7, 64))
    old = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    assert float(mx.max(mx.abs(Q._OPS.rms(x, 1e-6) - old))) == 0.0
