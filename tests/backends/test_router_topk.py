# SPDX-License-Identifier: MIT
"""The fused decode router (ext/csrc/router_topk.cu, hipcc and nvcc) at any [E, D], top-k and score, against an fp64 reference: picks, order, weights, the
expert plan, ties, the integer / float twins; the device router takes it whatever the shape."""
import os
from pathlib import Path

import numpy as np
import pytest

from tests.backends.moe_plan_read import read_plan

torch = pytest.importorskip("torch")
SRC = Path(__file__).resolve().parents[2] / "kyojin_core" / "ext" / "csrc" / "router_topk.cu"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU")
SHAPES = [(128, 2304, 8), (64, 2048, 6), (60, 1028, 4), (256, 4096, 16), (512, 1536, 1)]          # E, D, top-k: E and D off the powers of two too


def reference(x, R, bias, k, score, norm, scale):
    lg = x.double() @ R.double().T
    s = {"softmax": lambda: torch.softmax(lg, -1), "sigmoid": lambda: torch.sigmoid(lg), "sqrtsoftplus": lambda: torch.nn.functional.softplus(lg).sqrt()}[score]()
    sel = (s if bias is None else s + bias.double()).sort(dim=-1, descending=True, stable=True).indices[:, :k]
    w = s.gather(1, sel)
    return sel, (w / w.sum(-1, keepdim=True) if norm else w) * scale


def case(E, D, T, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    r = lambda *n: torch.randn(*n, generator=g, device="cuda")                       # noqa: E731
    return r(T, D), r(E, D) / D ** 0.5, r(E) * 0.1


def make(E, D, k):
    from kyojin_core.backends.rocm.kernels.router_topk import RouterTopk
    return RouterTopk(dict(D=D, E=E, K=k))


def test_one_source_for_both_compilers():
    from kyojin_core.ext import build as eb
    for lib, vendor in (("librouter_topk.so", "rocm"), ("librouter_topk_cuda.so", "cuda")):
        src, inc, deps = eb.resolve_src(eb.LIB_TARGETS[lib][1], vendor)
        assert os.path.samefile(src, SRC) and any(p.endswith("port.cuh") for p in deps) and ("-DUSE_ROCM" in inc) == (vendor == "rocm")


@gpu
@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("E,D,k", SHAPES)
def test_picks_weights_and_plan(E, D, k, score):
    r = make(E, D, k)
    for T in (1, 3, 8):
        x, R, bias = case(E, D, T, T)
        for b, norm, plan in ((bias, True, True), (None, False, False)):
            sel, wt, p = r.route(x, R, b, score, norm, 2.5, plan=plan)
            rs, rw = reference(x, R, b, k, score, norm, 2.5)
            assert torch.equal(sel, rs), (T, norm)
            assert torch.allclose(wt.double(), rw, rtol=2e-5, atol=1e-9), (T, norm)
            assert torch.equal(sel._i32[0].long(), sel) and torch.equal(wt._f16[0], wt.half())
            if plan:
                nu, eid, mask, w = read_plan(p, 8 * k)
                want = sorted(set(sel.reshape(-1).tolist()))
                assert nu == len(want) and eid[:nu].tolist() == want
                for u, e in enumerate(want):
                    for t in range(T):
                        hit = (sel[t] == e).nonzero()
                        assert bool(mask[u] >> t & 1) == bool(len(hit)) and w[u, t] == (float(wt[t, hit[0, 0]]) if len(hit) else 0.0)


@gpu
@pytest.mark.parametrize("E,D,k", SHAPES[:4])
def test_ties_take_the_lowest_expert_first(E, D, k):
    x, R, _ = case(E, D, 2)
    R[E // 2:] = R[:E // 2]                                             # every key twice: experts i and i + E / 2
    sel, wt, _ = make(E, D, k).route(x, R, None, "sigmoid", True, 1.0)
    a, b = sel[:, 0::2].cpu().numpy(), sel[:, 1::2].cpu().numpy()
    np.testing.assert_array_equal(b, a + E // 2)
    assert torch.equal(wt[:, 0::2], wt[:, 1::2])


@gpu
@pytest.mark.parametrize("E,D,k", SHAPES)
def test_the_device_router_takes_every_shape(E, D, k, monkeypatch):
    from kyojin_core.backends.registry import REGISTRY
    import importlib
    e = REGISTRY["rocm" if torch.version.hip else "cuda"]
    be = getattr(importlib.import_module(e.module), e.cls)("cuda")
    x, R, bias = case(E, D, 2)
    seen = []
    orig = type(be.K).moe_route
    read = []
    monkeypatch.setattr(type(be.K), "moe_route", lambda s, x, R, *a, **kw: read.append(R.dtype) or seen.append(orig(s, x, R, *a, **kw)) or seen[-1])
    for score, dt in (("softmax", torch.float32), ("sigmoid", torch.float32), ("softmax", torch.float16), ("sigmoid", torch.bfloat16)):
        R = R.to(dt)
        sel, wt = be.moe_route(x, top_k=k, score=score, norm=True, scale=1.0, router=R, bias=bias)
        rs, rw = reference(x, R, bias, k, score, True, 1.0)
        assert seen.pop() is not None and torch.equal(sel.long(), rs) and torch.allclose(wt.double(), rw, rtol=2e-5)
        assert read.pop() == dt                                         # 16-bit weights reach the launch as stored


@gpu
def test_the_twins_of_an_older_launch_are_gone():
    r = make(128, 2304, 8)
    (x, R, b), (y, _, _) = case(128, 2304, 2), case(128, 2304, 2, 9)
    sel, wt, _ = r.route(x, R, b)
    keep = sel.clone(), wt.clone()
    s2, w2, _ = r.route(y, R, b)
    assert sel._i32 is None and wt._f16 is None and torch.equal(sel, keep[0]) and torch.equal(wt, keep[1])
    assert torch.equal(s2._i32[0].long(), s2) and torch.equal(w2._f16[0], w2.half())


@gpu
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("E,D,k", SHAPES)
def test_16_bit_weights_read_as_stored(E, D, k, dt):
    """the bits of the widened fp32 copy, rows in fp32 or fp16"""
    r = make(E, D, k)
    for T in (1, 5, 8):
        x, R, bias = case(E, D, T, T)
        R = R.to(dt)
        for rows in (x, x.half()):
            a, b = (r.launch(rows, *r.weights(q, bias), "softmax", True, 2.5, 1e-20, False)[:2] for q in (R, R.float()))
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), T
