"""Dense [E, N, K] expert stacks on the GPU: the indexed-GEMV MoE path (no per-expert loop, no host sync) matches the per-expert loop."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

import kyojin_core.backends.torch_ref as tr
from kyojin_core.graph.moe_block import MoeCall

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (triton)")


def _stacks(E, H, FF, fused, dev, g):
    mk = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16).to(dev)
    down = tr._DenseStack(mk(E, H, FF))
    if fused:
        return dict(down=down, gate_up=tr._DenseStack(mk(E, 2 * FF, H)), gate=None, up=None)
    return dict(down=down, gate_up=None, gate=tr._DenseStack(mk(E, FF, H)), up=tr._DenseStack(mk(E, FF, H)))


@cuda
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("T", [1, 2, 4])
@pytest.mark.parametrize("act", ["swiglu_clamp@7.0", "silu"])
def test_indexed_matches_loop(fused, T, act):
    g = torch.Generator().manual_seed(T + 10 * fused)
    E, H, FF, K = 16, 256, 192, 4
    st = _stacks(E, H, FF, fused, "cuda", g)
    x = torch.randn(T, H, generator=g).cuda()
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).cuda()
    w = torch.softmax(torch.randn(T, K, generator=g), -1).cuda()
    be = tr.TorchRef("cuda")
    c = MoeCall(be, x, sel, w, act=act, n_expert=E, **st)
    ref, got = tr._ref_loop(c), tr._ref_dense_idx(c)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.allclose(got, ref, rtol=3e-2, atol=3e-3), (got - ref).abs().max()


@cuda
def test_dispatch_takes_indexed_path(monkeypatch):
    g = torch.Generator().manual_seed(1)
    st = _stacks(8, 128, 64, False, "cuda", g)
    x = torch.randn(2, 128, generator=g).cuda()
    sel = torch.tensor([[0, 3], [3, 5]]).cuda()
    w = torch.full((2, 2), 0.5).cuda()
    hit = []
    from kyojin_core.backends import fastops_triton as ft
    real = ft.dense_gemv_indexed
    monkeypatch.setattr(ft, "dense_gemv_indexed", lambda *a, **k: hit.append(1) or real(*a, **k))
    be = tr.TorchRef("cuda")
    dn, gt, up = st["down"], st["gate"], st["up"]
    assert dn is not None and gt is not None and up is not None
    be.moe_experts(x, sel, w, act="silu", n_expert=8, down=dn.t, gate=gt.t, up=up.t)
    assert hit
