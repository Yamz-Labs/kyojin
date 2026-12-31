"""CPU-safe checks of the GLM / Qwen CUDA blocks (kyojin_core/backends/cuda/blocks_exl3_gdn_kda.py): plain-tensor paths on the CPU, registration. The GPU parity on real
EXL3 weights is tools/models_cuda/*_job.py (RTX runner), results in W4_models_cuda.md."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as G  # noqa: E402
from kyojin_core.graph.gdn_serve import joint_ba  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


class FakeT:
    def __init__(self, name, a, fmt):
        self.name, self.fmt, self.shape, self._a, self.meta, self.parts = name, fmt, tuple(a.shape), a, {}, {}

    def view(self):
        return self._a.numpy().view(np.uint8).reshape(*self.shape[:-1], -1)


def f16(name, x):
    return FakeT(name, x.to(torch.float16), "f16")


def test_dense_mlp_limit_matches_formula():
    g = torch.Generator().manual_seed(0)
    be = G.Backend("cpu")
    D, F = 16, 24
    wg, wu, wd = (torch.randn(F, D, generator=g), torch.randn(F, D, generator=g) * 9, torch.randn(D, F, generator=g))
    x = torch.randn(1, 3, D, generator=g).half().float()
    got = be.dense_mlp(x.half(), act="silu", gate=f16("g", wg), up=f16("u", wu), down=f16("d", wd), limit=2.0)
    gg, uu = (x @ wg.half().float().T).clamp(max=2.0), (x @ wu.half().float().T).clamp(-2.0, 2.0)
    ref = (torch.nn.functional.silu(gg) * uu).half().float() @ wd.half().float().T
    assert torch.nn.functional.cosine_similarity(got.float().flatten(), ref.flatten(), dim=0) > 0.999


def test_moe_route_noaux_tc():
    g = torch.Generator().manual_seed(1)
    be = G.Backend("cpu")
    E, D = 12, 8
    r, b = torch.randn(E, D, generator=g), torch.randn(E, generator=g)
    bias = FakeT("b", b, "f32")
    x = torch.randn(4, D, generator=g).half()
    sel, w = be.moe_route(x, top_k=3, score="sigmoid", norm=True, scale=2.5, router=f16("r", r), bias=bias)
    sc = torch.sigmoid(x.float() @ r.half().float().T)
    ref = torch.topk(sc + b.unsqueeze(0), 3, -1).indices
    assert torch.equal(sel.sort(-1).values, ref.sort(-1).values)
    assert torch.allclose(w.sum(-1), torch.full((4,), 2.5), atol=1e-4)


@pytest.mark.parametrize("exl3", [False, True])
def test_dense_router_takes_the_fused_launch(monkeypatch, exl3):
    """decode rows of a dense router go to the one-launch router of every backend, in fp32 once; a quantized router keeps the backend's own linear"""
    calls, r, x = [], torch.randn(12, 8).half(), torch.randn(4, 8).half()
    kern = SimpleNamespace(available=lambda: True, moe_route=lambda x, w, b, **k: calls.append((w, b, k["top_k"], k["score"])) or ("sel", "wt"))
    monkeypatch.setattr(G._DD.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(G, "is_exl3", lambda w: exl3)
    monkeypatch.setattr(G.StoredRouter, "kernels", kern)
    be = G.Backend("cpu")
    monkeypatch.setattr(be, "linear", lambda x, weight: x.float() @ r.float().T, raising=False)
    outs = [be.moe_route(x, top_k=3, score="sigmoid", norm=True, scale=1.0, router=router) for router in [f16("r", r)] * 2]
    if exl3:
        assert not calls and outs[0][0].shape == (4, 3)
        return
    assert outs == [("sel", "wt")] * 2 and [c[1:] for c in calls] == [(None, 3, "sigmoid")] * 2
    assert calls[0][0] is calls[1][0] and torch.equal(calls[0][0], r.float())


def test_moe_experts_groups_rows():
    g = torch.Generator().manual_seed(2)
    be = G.Backend("cpu")
    D, F, E = 8, 6, 4
    P = {e: tuple(f16(f"{n}{e}", torch.randn(*s, generator=g)) for n, s in (("g", (F, D)), ("u", (F, D)), ("d", (D, F)))) for e in range(E)}
    x = torch.randn(1, 5, D, generator=g).half()
    sel = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    w = torch.rand(5, 2, generator=g)
    out = be.moe_experts(x, sel, w, act="silu", n_expert=E, expert=lambda e: P[e])
    ref = torch.zeros(5, D)
    for t in range(5):
        for s in range(2):
            gt, ut, dt = P[int(sel[t, s])]
            y = be.dense_mlp(x[:, t:t + 1], act="silu", gate=gt, up=ut, down=dt)[0, 0].float()
            ref[t] += y * w[t, s]
    assert torch.allclose(out[0], ref, atol=1e-3, rtol=1e-3)


def test_block_names():
    names = {"linear", "dense_mlp", "moe_route", "moe_experts", "linear_attn_gdn", "linear_attn_kda", "attn_gqa_gated", "attn_mla_nope"}
    assert all(callable(getattr(G.Backend, n)) for n in names)


def ba_of(be, b, a):
    return joint_ba(get_ops("torch"), be, b, a)


def test_gdn_ba_halves_are_views_of_the_joint_weight():
    """[Wb; Wa] is the only copy: T(b) / T(a) are row views of it (same values and dtype as their own copies); a half cached before is kept
    (never replaced) and the joint weight is then a separate copy, as before; non-f16 halves keep their own copies"""
    g = torch.Generator().manual_seed(0)
    wb, wa = torch.randn(4, 16, generator=g), torch.randn(4, 16, generator=g)
    b, a = f16("l.gdn.b.weight", wb), f16("l.gdn.a.weight", wa)
    be = G.Backend("cpu")
    ba = ba_of(be, b, a)
    tb, ta = be.T(b), be.T(a)
    assert torch.equal(tb, wb.half()) and torch.equal(ta, wa.half()) and tb.dtype == ta.dtype == torch.float16
    assert tb.untyped_storage().data_ptr() == ta.untyped_storage().data_ptr() == ba.untyped_storage().data_ptr()
    assert tb.is_contiguous() and ta.is_contiguous() and ba_of(be, b, a) is ba
    assert sum(t.untyped_storage().nbytes() for t in {id(t.untyped_storage()): t for t in be._t.values()}.values()) == ba.numel() * 2
    be2 = G.Backend("cpu")
    tb2 = be2.T(b)                                                    # a half cached first: kept, the joint weight is its own copy
    ba2 = ba_of(be2, b, a)
    assert be2.T(b) is tb2 and ba2.untyped_storage().data_ptr() != tb2.untyped_storage().data_ptr() and torch.equal(ba2, ba)
    be3 = G.Backend("cpu")
    b32, a32 = FakeT("l.b", wb, "f32"), FakeT("l.a", wa, "f32")
    ba_of(be3, b32, a32)
    assert be3.T(b32).dtype == torch.float32 and be3.T(b32).untyped_storage().data_ptr() != ba_of(be3, b32, a32).untyped_storage().data_ptr()
