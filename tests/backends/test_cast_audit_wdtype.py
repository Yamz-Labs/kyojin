"""Per-token weight cast audit: x @ w.T on the stored bf16 weight (3-piece bf16 split of x, fp32 accumulate) vs the old fp32-widened path. CPU; the GPU mm(out_dtype=) is emulated
by the mathematically identical fp32 product of the same bf16 operands."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from kyojin_core.backends import wdtype_mm as M

EMU = lambda a, b: a.float() @ b.float()          # bf16 x bf16 products are exact in fp32: same value as mm(out_dtype=float32)


def _kl(a, b):
    pa, pb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    return (pa.exp() * (pa - pb)).sum(-1).max().item()



_ENABLED = M.enabled                                                   # the caps-based default, before the fixture forces it on


@pytest.fixture(autouse=True)
def _flag_on(monkeypatch):
    monkeypatch.setattr(M, "enabled", lambda: True)                    # these tests exercise the enabled path (CPU builds default to off)


def test_default_is_on_for_cuda_builds_off_for_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _ENABLED() is True
    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    assert _ENABLED() is False

def test_three_bf16_pieces_exact():
    x = torch.randn(64, 257) * 7
    a, b, c = M.bf16_pieces(M.get_ops("torch"), x, 3)
    err = ((a.float() + b.float() + c.float()) - x).abs() / x.abs().clamp_min(1e-30)
    assert err.max() < 2 ** -26


@pytest.mark.parametrize("T", [1, 3, 17])
def test_matches_old_path_random(T):
    g = torch.Generator().manual_seed(T)
    w = (torch.randn(1000, 192, generator=g) * 0.07).to(torch.bfloat16)
    x = torch.randn(T, 192, generator=g)
    old = x @ w.float().T
    new = M.mm_wdtype(x, w, mm=EMU)
    assert new.dtype == torch.float32 and new.shape == old.shape
    assert (new - old).abs().max() <= 1e-5 * old.abs().max()
    assert torch.equal(new.argmax(-1), old.argmax(-1)) and _kl(old, new) <= 1e-4


def test_cpu_has_no_native_path_returns_none():
    M._BAD.clear()
    w = torch.randn(8, 16).to(torch.bfloat16)
    assert M.mm_wdtype(torch.randn(2, 16), w) is None          # CPU build: aten::mm.dtype missing -> caller keeps the old path
    assert "cpu" in M._BAD
    M._BAD.clear()


def test_dtype_guards():
    w = torch.randn(8, 16).to(torch.bfloat16)
    assert M.mm_wdtype(torch.randn(2, 16), w.float(), mm=EMU) is None       # only bf16 weights
    assert M.mm_wdtype(torch.randn(2, 15), w, mm=EMU) is None


def _head_case(vocab=40000, hidden=64):
    hk = pytest.importorskip("tools.head_kl_gate")
    t, w = hk.make_head(vocab, hidden, "bf16")
    return hk, t, w


@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_cuda_graph_head_no_fp32_shadow_and_same_logits(monkeypatch, softcap):
    hk, t, w = _head_case()
    h = hk.make_hidden(w, 16, 2, 8)
    monkeypatch.setattr(M, "_native_mm", EMU)
    monkeypatch.setattr(M, "enabled", lambda: False)                   # the old (widening) path: what builds without mm(out_dtype=) run
    be_old = hk._backend("cpu")
    old = be_old.lm_head(h, vocab=40000, softcap=softcap, weight=t)
    assert hk._cached(be_old) == 40000 * 64 * 4                 # the old path: resident fp32 copy
    monkeypatch.setattr(M, "enabled", lambda: True)
    be = hk._backend("cpu")
    new = be.lm_head(h, vocab=40000, softcap=softcap, weight=t)
    assert hk._cached(be) == 40000 * 64 * 2                     # stored bf16 only
    assert torch.equal(new.argmax(-1), old.argmax(-1)) and _kl(old, new) <= 1e-4
    assert (new - old).abs().max() <= 1e-4 * max(1.0, old.abs().max().item())


def test_torch_ernie_router_fallback_unchanged_on_cpu():
    from kyojin_core.backends.torch_ref import TorchRef
    M._BAD.clear()
    E, R, H = 16, 2, 32
    r = (torch.randn(R * E, H) * 0.1).to(torch.bfloat16)
    x = torch.randn(4, H)
    sel, w = TorchRef.moe_route(None, x, top_k=4, score="sigmoid", norm=True, scale=1.0, router=r, bias=None, n_routers=R)
    lg = x @ r.float().T
    sc = torch.sigmoid(lg[:, :E]) + torch.sigmoid(lg[:, E:])
    assert torch.equal(sel, torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :4])
