"""Decode-glue fusions (backends/glue_triton.py) against the unfused torch paths. The REAL Triton kernel source runs on CPU through the numpy shim (tests/tq/triton_shim.py)."""
import importlib

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.moe_block import MoeCall
from tests.tq import triton_shim

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def glue():
    m = triton_shim.load_module("glue_triton")
    m.FORCE = True
    yield m
    import kyojin_core.backends as pkg
    if hasattr(pkg, "glue_triton"):
        delattr(pkg, "glue_triton")


class Stack:
    """expert stack stub: .mm(e, x) = x @ W_e.T, .n_in"""
    def __init__(self, W):
        self.W, self.n_in = W, W.shape[-1]

    def mm(self, e, x):
        return x @ self.W[e].to(x.dtype).T


def _setup(glue, monkeypatch):
    from kyojin_core.backends import torch_ref
    monkeypatch.setattr(torch_ref, "_glue", glue)
    return torch_ref.TorchRef()


def _case(T, K, E, D, F, dtype, seed, dup=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g).to(dtype)
    if dup:
        sel = torch.randint(0, 3, (T, K), generator=g)             # repeated experts across rows and inside a row
    else:
        sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    return x, sel, w, torch.randn(E, F, D, generator=g) * 0.3, torch.randn(E, F, D, generator=g) * 0.3, torch.randn(E, D, F, generator=g) * 0.3


@pytest.mark.parametrize("T,K,dup", [(1, 6, False), (3, 5, False), (4, 4, True), (1, 4, True)])
@pytest.mark.parametrize("lb", [0.0, 2.5])
def test_moe_experts_fused_fp32(glue, monkeypatch, T, K, dup, lb):
    from kyojin_core.backends import torch_ref
    be = _setup(glue, monkeypatch)
    x, sel, w, W1, W3, W2 = _case(T, K, 12, 16, 24, torch.float32, T * 10 + K, dup)
    kw = dict(act="situ", n_expert=12, gate=Stack(W1), up=Stack(W3), down=Stack(W2), beta=1.7, linear_beta=lb)
    ref = torch_ref._ref_loop(MoeCall(be, x, sel, w, **kw))
    out = be.moe_experts(x, sel, w, **kw)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=2e-5)


def test_moe_experts_fused_gate_up_scales(glue, monkeypatch):
    from kyojin_core.backends import torch_ref
    be = _setup(glue, monkeypatch)
    x, sel, w, W1, W3, W2 = _case(2, 4, 8, 16, 24, torch.float32, 7)
    gu = Stack(torch.cat([W1, W3], 1))
    gs, ds = torch.rand(8) + 0.5, torch.rand(8) + 0.5
    kw = dict(act="situ", n_expert=8, gate_up=gu, down=Stack(W2), gate_up_scale=gs, down_scale=ds, beta=1.0, linear_beta=3.0)
    torch.testing.assert_close(be.moe_experts(x, sel, w, **kw), torch_ref._ref_loop(MoeCall(be, x, sel, w, **kw)), rtol=2e-5, atol=2e-5)


def test_moe_experts_fused_is_used(glue, monkeypatch):
    be = _setup(glue, monkeypatch)
    x, sel, w, W1, W3, W2 = _case(1, 3, 6, 8, 8, torch.float32, 3)
    kw = dict(act="situ", n_expert=6, gate=Stack(W1), up=Stack(W3), down=Stack(W2), beta=1.0, linear_beta=0.0)
    calls = []
    monkeypatch.setattr(glue, "moe_combine", (lambda f: lambda *a, **k: (calls.append(1), f(*a, **k))[1])(glue.moe_combine))
    be.moe_experts(x, sel, w, **kw)
    assert calls == [1]


@pytest.mark.parametrize("dtype,wdt", [(torch.float16, torch.float32), (torch.float16, torch.float16), (torch.float32, torch.float16)])
def test_combine_matches_index_add_bitwise(glue, dtype, wdt):
    """the combine kernel reproduces `out.index_add_(0, tok, (y * w).to(out.dtype))` in the expert-sorted order, rounding included"""
    g = torch.Generator().manual_seed(5)
    T, K, D = 3, 5, 40
    sel = torch.stack([torch.randperm(9, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g).to(wdt)
    flat = sel.reshape(-1).tolist()
    order = sorted(range(T * K), key=lambda i: (flat[i], i))
    ys = torch.randn(T * K, D, generator=g).to(dtype)
    pos = {i: r for r, i in enumerate(order)}
    per = [sorted(range(t * K, (t + 1) * K), key=lambda i: (flat[i], i)) for t in range(T)]
    tab = torch.tensor([[[pos[i] for i in r] for r in per], [list(r) for r in per]], dtype=torch.int32)
    ref = torch.zeros(T, D, dtype=dtype)
    for r, i in enumerate(order):
        ref.index_add_(0, torch.tensor([i // K]), (ys[r:r + 1] * w.reshape(-1)[i]).to(dtype))
    out = glue.moe_combine(ys, w, tab, T, K, dtype)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("T,n,kbase,W,ratio,npool", [(1, 700, 572, 128, 128, 5), (1, 5, 0, 128, 0, 0), (3, 130, 3, 128, 4, 33), (2, 0, 0, 16, 8, 0)])
def test_seg_bounds(glue, T, n, kbase, W, ratio, npool):
    p = n + torch.arange(T, dtype=torch.int64)
    hi = (p - kbase + 1).to(torch.int32)
    lo = (p - W + 1 - kbase).clamp_(min=0).to(torch.int32)
    flo, fhi, phi, plo = glue.seg_bounds(T, n, kbase, W, ratio, npool, "cpu")
    assert torch.equal(flo, lo) and torch.equal(fhi, hi)
    if ratio and npool:
        assert torch.equal(phi, ((p + 1) // ratio).clamp_(max=npool).to(torch.int32)) and not plo.any()
    else:
        assert phi is None
    assert flo.is_contiguous() and fhi.is_contiguous()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("T,R,P", [(1, 40, 16), (3, 128, 8)])
def test_mla_kv_prep(glue, dtype, T, R, P):
    be = importlib.import_module("kyojin_core.backends.torch_ref").TorchRef()
    g = torch.Generator().manual_seed(R)
    kva = torch.randn(T, R + P, generator=g).to(dtype)
    pos = torch.tensor([1000 + 7 * i for i in range(T)])
    ref = torch.cat([kva[:, :R], be.rope_heads(kva[:, R:], pos, dims=P, base=10000.0, mode="norm")], -1)
    buf = torch.zeros(T + 4, R + P, dtype=dtype)
    glue.mla_kv_prep(kva, pos, buf[2:2 + T], R, P, 10000.0)
    assert torch.equal(buf[2:2 + T, :R], ref[:, :R])
    torch.testing.assert_close(buf[2:2 + T].float(), ref.float(), rtol=1e-3 if dtype == torch.float16 else 1e-5, atol=2e-3 if dtype == torch.float16 else 1e-5)
    assert not buf[:2].any() and not buf[2 + T:].any()
