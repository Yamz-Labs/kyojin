"""moe_route score dispatch, one rule for every backend (backends/route_score.py): softmax / sigmoid / sigmoid_stable / sqrtsoftplus map explicitly,
anything else raises naming the score (formerly: a silent softmax fallback in 5 places). DS4.1 sqrtsoftplus golden vs the numpy reference
(tests/backends/ds41_ref.py, shared with the MLX test) and vs V1 exllamav3/dsv41/ops.py route when KYOJIN_V1_TREE is set.
The CUDA / ROCm sites are reached on CPU through a stand-in `self` (their GPU-only guards are bypassed, the scoring code is the one that runs)."""
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ds41_ref as R  # noqa: E402
from kyojin_core.backends.route_score import SCORES, score_fn, scores  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


def torch_scores(x, name):
    return scores(get_ops("torch"), x, name)

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.backends.cuda import backend as cuda_be, blocks_exl3_gdn_kda as cgq  # noqa: E402
from kyojin_core.backends import torch_rocm  # noqa: E402

KNOWN = ("softmax", "sigmoid", "sigmoid_stable", "sigmoid_logit", "sqrtsoftplus")
V1 = os.environ.get("KYOJIN_V1_TREE", "")


def _inputs(seed=0):
    x, w, b = R.inputs_route(seed)
    return torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b)


# ---------------------------------------------------------------- every site, through its own entry point
def _ref(x, w, b, score, top_k=6, norm=True, scale=2.5):
    return TorchRef().moe_route(x, top_k=top_k, score=score, norm=norm, scale=scale, router=w, bias=b)


def _cuda_ref(x, w, b, score, top_k=6, norm=True, scale=2.5):          # CudaBackend: fast path guarded (sigmoid, top_k 8, cuda) -> self.ref
    me = cuda_be.CudaBackend("cpu")
    return cuda_be.CudaBackend.moe_route(me, x, top_k=top_k, score=score, norm=norm, scale=scale, router=w, bias=b)


def _cuda_glm(x, w, b, score, top_k=6, norm=True, scale=2.5):
    me = SimpleNamespace(xp=torch, linear=lambda x, weight: x.float() @ weight.float().T, T=lambda t: t)
    return cgq.Backend.moe_route(me, x, top_k=top_k, score=score, norm=norm, scale=scale, router=w, bias=b)


class _CudaLike:
    """x stand-in that passes the ROCm dense-gemv guard on CPU (is_cuda, rows 1..8); the fake gemv returns the real fp32 logits."""
    def __init__(self, t):
        self.t, self.shape, self.is_cuda, self.dtype, self.device = t, t.shape, True, t.dtype, t.device


def _rocm_dense(x, w, b, score, top_k=6, norm=True, scale=2.5, monkeypatch=None):
    w = torch.nn.functional.pad(w, (0, 256 - w.shape[1]))                  # guard: router.shape[1] >= 256 (zero columns: same logits)
    x = torch.nn.functional.pad(x, (0, 256 - x.shape[1]))
    ft = types.ModuleType("kyojin_core.backends.fastops_triton")
    ft.dense_gemv = lambda xx, r, out_dtype: xx.t.float() @ r.float().T
    ft.dense_gemv_ok = lambda T, N, K: 1 <= T <= 8 or (8 < T <= 16 and N * K <= 1 << 21)
    from kyojin_core.graph.moe_block import route
    ft.route_topk = lambda lg, top_k, score, norm, scale, bias=None, eps=1e-20: route(get_ops("torch"), lg, top_k=top_k, score=score, norm=norm, scale=scale, bias=bias, eps=eps)
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.fastops_triton", ft)
    import kyojin_core.backends as kb
    monkeypatch.setattr(kb, "fastops_triton", ft, raising=False)
    me = object.__new__(torch_rocm.TorchRocmBackend)                      # no device: only the class (super() / shared dispatch)
    me.xp = torch
    me.K = SimpleNamespace(available=lambda: False)                      # the fused launch needs a real tensor: this site is the gemv path
    return torch_rocm.TorchRocmBackend.moe_route(me, _CudaLike(x), top_k=top_k, score=score, norm=norm, scale=scale, router=w, bias=b)


SITES = {"torch_ref": _ref, "cuda": _cuda_ref, "cuda_glm_qwen": _cuda_glm, "rocm_dense": _rocm_dense}


def _call(site, *a, monkeypatch, **k):
    if site == "rocm_dense":
        return SITES[site](*a, monkeypatch=monkeypatch, **k)
    return SITES[site](*a, **k)


def test_rule_maps_known_names_and_raises_on_the_rest():
    assert set(SCORES) == set(KNOWN)
    assert [score_fn(s) for s in KNOWN] == ["softmax", "sigmoid", "sigmoid", "sigmoid", "sqrtsoftplus"]
    for bad in ("bogus", "Softmax", "", None, "sigmoid "):
        with pytest.raises(ValueError, match="unknown score"):
            score_fn(bad)


@pytest.mark.parametrize("site", list(SITES))
def test_unknown_score_raises_on_every_site(site, monkeypatch):
    x, w, b = _inputs()
    with pytest.raises(ValueError, match="'gelu_router'"):
        _call(site, x, w, b, "gelu_router", monkeypatch=monkeypatch)


@pytest.mark.parametrize("site", list(SITES))
@pytest.mark.parametrize("score", KNOWN)
def test_every_site_matches_the_reference(site, score, monkeypatch):
    """sqrtsoftplus is the DS4.1 fix; softmax / sigmoid pin that the known names did not move."""
    x, w, b = _inputs(1)
    sel, wt = _call(site, x, w, b, score, monkeypatch=monkeypatch)
    rs, rw = R.route(x.numpy(), w.numpy(), b.numpy(), 6, score, True, 2.5)
    gs, gw = R.canon(sel.numpy(), wt.float().numpy())
    np.testing.assert_array_equal(gs, rs)
    np.testing.assert_allclose(gw, rw, rtol=1e-5, atol=1e-6)


def test_sqrtsoftplus_is_not_softmax_or_sigmoid():
    """the mutant this fixes: sqrtsoftplus routed as softmax (old TorchRef) -> other weights (and here other experts)."""
    x, w, b = _inputs(2)
    _, good = R.route(x.numpy(), w.numpy(), b.numpy(), 6, "sqrtsoftplus", True, 2.5)
    for wrong in ("softmax", "sigmoid"):
        _, bad = R.route(x.numpy(), w.numpy(), b.numpy(), 6, wrong, True, 2.5)
        assert np.abs(good - bad).max() > 1e-2


def test_torch_scores_sqrtsoftplus_large_logits():
    """softplus threshold (x > 20 returns x): sqrt(x) within fp32 of the exact log1p(exp(x))."""
    lg = torch.tensor([[-30.0, -1.0, 0.0, 1.0, 19.0, 21.0, 60.0]])
    exact = np.sqrt(np.logaddexp(lg.double().numpy(), 0.0))
    np.testing.assert_allclose(torch_scores(lg, "sqrtsoftplus").numpy(), exact, rtol=1e-6, atol=1e-12)


def _v1_ops():
    p = os.path.join(V1, "exllamav3", "dsv41", "ops.py")
    sp = importlib.util.spec_from_file_location("v1_dsv41_ops", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


@pytest.mark.skipif(not V1, reason="KYOJIN_V1_TREE not set (V1 checkout)")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sqrtsoftplus_equals_v1_route(seed):
    """V2 TorchRef == V1 ops.route (CPU, fp32, random weights); top_k 6 (V1 normalises only when top_k > 1)."""
    ops = _v1_ops()
    x, w, b = _inputs(seed)
    vw, vi = ops.route(x, w, b, 6, "sqrtsoftplus", True, 2.5)
    sel, wt = _ref(x, w, b, "sqrtsoftplus")
    gs, gw = R.canon(sel.numpy(), wt.numpy())
    vs, vw = R.canon(vi.numpy(), vw.numpy())
    np.testing.assert_array_equal(gs, vs)
    np.testing.assert_allclose(gw, vw, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("rows", [9, 10, 16])
def test_rocm_batched_decode_rows_take_the_dense_gemv(rows, monkeypatch):
    """9..16 rows (a batched decode step of up to 16 sessions) on a small router route through the dense GEMV like 1..8 rows, not the prefill GEMM"""
    _, w, b = _inputs(0)
    x = torch.cat([_inputs(s)[0] for s in range(rows)])[:rows]
    assert x.shape[0] == rows
    sel, wt = _rocm_dense(x, w, b, "sigmoid", monkeypatch=monkeypatch)
    rs, rw = R.route(x.numpy(), w.numpy(), b.numpy(), 6, "sigmoid", True, 2.5)
    gs, gw = R.canon(sel.numpy(), wt.float().numpy())
    np.testing.assert_array_equal(gs, rs)
    np.testing.assert_allclose(gw, rw, rtol=1e-5, atol=1e-6)


def test_route_post_selection_is_canonical_order_and_lowest_id_ties():
    """R15c: route picks the k experts by a stable descending sort of the selection score (ties -> lowest id), so the pair
    ORDER is a function of the row alone. torch.topk(sorted=False) returned the same k experts in a different order from one call
    to the next on ROCm (Nano prefill router: same set, 2045/2048 rows permuted -> fp32 combine order -> run-to-run logits)."""
    from kyojin_core.graph.moe_block import route
    lg = torch.tensor([[2.0, 2.0, 1.0, 3.0, 3.0, 3.0, 0.0, -1.0]])
    sel, _ = route(get_ops("torch"), lg, top_k=4, score="sigmoid", norm=True, scale=1.0, bias=None)
    assert sel[0].tolist() == [3, 4, 5, 0]                      # 3.0 ties by lowest id, then 2.0 ties by lowest id
    x, w, b = _inputs(4)
    score = x @ w.t()
    for sc_name in KNOWN:
        sc = (score.float() if sc_name == "sigmoid_logit" else torch_scores(score.float(), sc_name)) + b
        s, _ = route(get_ops("torch"), score, top_k=6, score=sc_name, norm=True, scale=2.5, bias=b)
        assert torch.equal(s, torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :6]), sc_name
