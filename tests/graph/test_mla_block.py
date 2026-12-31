"""graph/mla_block.mla_attend: one body over the OpTable; torch table, mlx table and TorchRef.attn_mla agree with a float64 numpy reference (CPU)."""
import math
import numpy as np
import pytest

from kyojin_core.graph.mla_block import mla_attend
from kyojin_core.graph.ops import get_ops

H, T, S, R, P, NOPE = 3, 5, 9, 8, 4, 6


def _case(sinks):
    g = np.random.default_rng(3)
    qa, qpe = g.normal(size=(H, T, R)), g.normal(size=(H, T, P))
    lat, kpe = g.normal(size=(S, R)), g.normal(size=(S, P))
    vis = np.arange(S)[None, :] <= (np.arange(T)[:, None] + S - T)
    vis &= g.random((T, S)) > 0.2
    vis[:, 0] = True
    return qa, qpe, lat, kpe, vis, (g.normal(size=H) if sinks else None)


def _ref(qa, qpe, lat, kpe, vis, sk, scale):
    sc = (qa @ lat.T + qpe @ kpe.T) * scale
    sc = np.where(vis, sc, -np.inf)
    if sk is not None:
        sc = np.concatenate([sc, np.broadcast_to(sk[:, None, None], (H, T, 1))], -1)
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p[..., :S] @ lat


@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("kind", ["torch", "mlx"])
def test_mla_attend_matches_reference(kind, sinks):
    c = _case(sinks)
    scale = (NOPE + P) ** -0.5
    want = _ref(*c, scale)
    if kind == "mlx":
        mx = pytest.importorskip("mlx.core")
    if kind == "torch":
        pytest.importorskip("torch")
    o = get_ops(kind)
    if kind == "mlx":
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
    a = [None if x is None else o.asarray(x, None if x.dtype == bool else "float32") for x in c]
    got = o.to_numpy(mla_attend(o, a[0], a[1], a[2], a[3], a[4], a[5], scale))
    if kind == "mlx":
        mx.set_default_device(prev)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("sinks", [False, True])
def test_torch_ref_attn_mla_matches_reference(sinks):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    g = np.random.default_rng(5)
    kb, vb = g.normal(size=(H, R, NOPE)) * .3, g.normal(size=(H, 7, R)) * .3
    q, kva = g.normal(size=(T, H * (NOPE + P))), g.normal(size=(T, R + P))
    sk = g.normal(size=H) if sinks else None
    f = lambda x: None if x is None else torch.tensor(x, dtype=torch.float32)  # noqa: E731
    be = TorchRef.__new__(TorchRef)
    pos = torch.arange(T)
    got = be.attn_mla(f(q), f(kva), pos, n_head=H, kv_lora=R, rope_dim=P, window=0, rope_base=1e4, k_b=f(kb), v_b=f(vb), sinks=f(sk), state={}).double().numpy()
    kc = np.concatenate([kva[:, :R], be.rope_heads(f(kva[:, R:]), pos, dims=P, base=1e4, mode="norm").double().numpy()], -1)
    qh = q.reshape(T, H, -1)
    qa = np.einsum("hrk,thk->htr", kb, qh[..., :NOPE])
    vis = np.arange(T)[None, :] <= np.arange(T)[:, None]
    sc = (qa @ kc[:, :R].T + np.einsum("thp,np->htn", qh[..., NOPE:], kc[:, R:])) / math.sqrt(NOPE + P)
    sc = np.where(vis[None], sc, -np.inf)
    if sk is not None:
        sc = np.concatenate([sc, np.broadcast_to(sk[:, None, None], (H, T, 1))], -1)
    p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    want = np.einsum("hdr,thr->thd", vb, np.einsum("htn,nr->thr", p[..., :T], kc[:, :R])).reshape(T, -1)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("rope", [P, 0])
def test_attn_kernels_dense_allow_matches_reference(sinks, rope, monkeypatch):
    """AttnKernels.attn_mla masked dense path (row-chunked, routed through mla_attend) == float64 reference, CPU."""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    H, R = 16, 128
    monkeypatch.setattr("kyojin_core.backends.attn_kernels.select", lambda *a, **k: "triton")
    g = np.random.default_rng(7)
    kb, vb = g.normal(size=(H, R, NOPE)) * .3, g.normal(size=(H, 7, R)) * .3
    q, kva = g.normal(size=(T, H * (NOPE + rope))), g.normal(size=(T, R + rope))
    am = g.random((T, T)) > 0.3
    sk = g.normal(size=H) if sinks else None
    f = lambda x: None if x is None else torch.tensor(x, dtype=torch.float32)  # noqa: E731
    be = type("B", (AttnKernels, TorchRef), {})()
    be._mla_absorb_f16 = False
    pos = torch.arange(T)
    got = be.attn_mla(f(q), f(kva), pos, torch.tensor(am), n_head=H, kv_lora=R, rope_dim=rope, window=0, rope_base=1e4, k_b=f(kb), v_b=f(vb), sinks=f(sk),
                      state={"k": torch.zeros(0, R + rope), "n": 0, "max_ctx": None}).double().numpy()
    kc = kva if not rope else np.concatenate([kva[:, :R], be.rope_heads(f(kva[:, R:]), pos, dims=rope, base=1e4, mode="norm").double().numpy()], -1)
    qh = q.reshape(T, H, -1)
    qa = np.einsum("hrk,thk->htr", kb, qh[..., :NOPE])
    vis = (np.arange(T)[None, :] <= np.arange(T)[:, None]) & am
    sc = (qa @ kc[:, :R].T + (np.einsum("thp,np->htn", qh[..., NOPE:], kc[:, R:]) if rope else 0)) / math.sqrt(NOPE + rope)
    sc = np.where(vis[None], sc, -np.inf)
    if sk is not None:
        sc = np.concatenate([sc, np.broadcast_to(sk[:, None, None], (H, T, 1))], -1)
    p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    want = np.einsum("hdr,thr->thd", vb, np.einsum("htn,nr->thr", p[..., :T], kc[:, :R])).reshape(T, -1)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("window", [0, 5])
def test_torch_ref_attn_mla_growing_state_matches_one_call_and_keeps_snapshots(window):
    """TorchRef runs graph/mla_forward.mla_graph over CatKV: rows fed in pieces equal one call, and a shallow snapshot of the state stays valid"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g) * .3  # noqa: E731
    kb, vb, q, kva = r(H, R, NOPE), r(H, 7, R), r(12, H * (NOPE + P)), r(12, R + P)
    be = TorchRef.__new__(TorchRef)
    run = lambda st, a, b: be.attn_mla(q[a:b], kva[a:b], torch.arange(a, b), n_head=H, kv_lora=R, rope_dim=P, window=window, k_b=kb, v_b=vb, state=st)  # noqa: E731
    want = run({}, 0, 12)
    st = {}
    got = [run(st, 0, 7)]
    snap, held = dict(st), st["k"].clone()
    got += [run(st, 7, 8), run(st, 8, 12)]
    torch.testing.assert_close(torch.cat(got), want)
    assert torch.equal(snap["k"], held) and snap["pos"].tolist() == list(range(7))
    torch.testing.assert_close(run(snap, 7, 12), want[7:])
