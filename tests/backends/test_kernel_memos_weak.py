# SPDX-License-Identifier: MIT
"""What the shared kernel table keeps between two calls must not hold a pass's outputs: in a captured step they would stay in the shared graph pool (no device)"""
import gc
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_kernels import DeviceKernels  # noqa: E402


def _routed():
    k, router = DeviceKernels("rocm", hip=True, route_plan=True), torch.zeros(4, 8)
    plan = torch.zeros(4, dtype=torch.uint8)
    lib = types.SimpleNamespace(launch=lambda x, *a: (torch.zeros(len(x), 2, dtype=torch.int64), torch.ones(len(x), 2), plan))
    k._routers[id(router), id(None), 2, "softmax"] = (router, None, router._version, lib, router, None)
    return k, plan, k.moe_route(torch.zeros(1, 8), router, None, top_k=2, score="softmax", norm=True, scale=1.0, eps=0.0)


def test_the_route_plan_goes_to_the_experts_once_and_only_for_untouched_outputs():
    k, plan, (sel, wt) = _routed()
    assert k._taken_plan(sel, wt) is plan and k._taken_plan(sel, wt) is None
    k, plan, (sel, wt) = _routed()
    assert k._taken_plan(sel.clone(), wt) is None
    k, plan, (sel, wt) = _routed()
    wt += 1
    assert k._taken_plan(sel, wt) is None


def test_a_plan_nobody_takes_does_not_hold_the_router_outputs():
    k, _, (sel, wt) = _routed()
    held = weakref.ref(sel), weakref.ref(wt)
    del sel, wt
    gc.collect()
    assert k._route is not None and held[0]() is None and held[1]() is None


@pytest.mark.parametrize("rows", [4, 16])
def test_cached_projection_segments_hold_no_output(monkeypatch, rows):
    from kyojin_core.backends.rocm.kernels import fused_proj as ap

    def run(segs, xs, t, round_to=None):
        for s in segs:
            s.out.copy_(xs[s.xi].float() @ s.w.float().t())
    k = DeviceKernels("rocm", hip=True)
    monkeypatch.setattr(k, "_kern", lambda mod: ap)
    monkeypatch.setattr(k, "segmented", lambda K, T=1: types.SimpleNamespace(run=run))
    cache, x, ws = {}, torch.randn(rows, 8), [torch.randn(n, 8).to(torch.bfloat16) for n in (3, 5)]
    for _ in range(2):                                            # made, then taken from the cache
        ys = k.linear_bf16_multi(x, ws, cache)
        assert all(torch.equal(y, torch.cat([p @ w.float().t() for p in x.split(8)])) for y, w in zip(ys, ws))
        assert cache and all(s.out is None for s in cache.values())


def _cuda():
    from kyojin_core.backends.cuda.backend import CudaBackend
    be = CudaBackend("cpu")
    return [be, be.fast]


def _rocm():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    return [TorchRocmBackend("cpu")]


def _kernel_rows():
    import importlib

    from kyojin_core.backend import get_backend
    from kyojin_core.backends.torch_serve import KERNEL_ROWS
    out = []
    for _, name, _, module in KERNEL_ROWS:
        importlib.import_module(module).register()
        be = get_backend(name)
        out.append(be("cpu") if isinstance(be, type) else be)
    return out


@pytest.mark.parametrize("made", [_cuda, _rocm, _kernel_rows])
def test_every_torch_backend_lets_its_memos_go(made):
    from kyojin_core.backends.torch_graph_decode_ops import TorchDecodeOps
    bes = made()
    for be in bes:
        be._hm = be._anm = (None, 0, torch.ones(1))
    TorchDecodeOps.drop_memos()
    assert bes and all(be._hm is None and be._anm is None for be in bes)
