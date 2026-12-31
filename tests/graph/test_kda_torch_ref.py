import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends.torch_ref import TorchRef

H, D, CK, DM, LB = 3, 8, 4, 16, -5.0


def _w(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32) * 0.3
    return dict(qkv=r(3 * H * D, DM), f_a=r(6, DM), f_b=r(H * D, 6), g_a=r(6, DM), g_b=r(H * D, 6), b=r(H, DM), conv=r(3 * H * D, CK),
                A_log=r(H) - 1.0, dt_bias=r(H * D), o_norm=torch.rand(D, generator=g) + 0.5, o=r(DM, H * D))


def _numpy_reference(x, w):
    """float64, written from the definition (per channel gate, sequential delta rule), independent of the torch loop"""
    x = x.double().numpy()
    W = {k: v.double().numpy() for k, v in w.items()}
    sig = lambda a: 1 / (1 + np.exp(-a))
    T = x.shape[0]
    mixed = x @ W["qkv"].T
    ext = np.concatenate([np.zeros((CK - 1, mixed.shape[1])), mixed])
    conv = sum(ext[j:j + T] * W["conv"][:, j] for j in range(CK))
    conv = conv * sig(conv)
    q, k, v = (conv[:, i * H * D:(i + 1) * H * D].reshape(T, H, D) for i in range(3))
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) * D ** -0.5
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    beta = sig(x @ W["b"].T)
    f = (x @ W["f_a"].T) @ W["f_b"].T + W["dt_bias"]
    lg = LB * sig(np.exp(W["A_log"])[None, :, None] * f.reshape(T, H, D))
    z = ((x @ W["g_a"].T) @ W["g_b"].T).reshape(T, H, D)
    out = np.zeros((T, H, D))
    for h in range(H):
        S = np.zeros((D, D))                                   # [Dv, Dk]
        for t in range(T):
            S = S * np.exp(lg[t, h])[None, :]
            S = S + np.outer(beta[t, h] * (v[t, h] - S @ k[t, h]), k[t, h])
            out[t, h] = S @ q[t, h]
    out = out / np.sqrt((out * out).mean(-1, keepdims=True) + 1e-5) * W["o_norm"] * sig(z)
    return out.reshape(T, H * D) @ W["o"].T


def _be():
    be = TorchRef.__new__(TorchRef)
    be.dev = torch.device("cpu")
    return be


def _run(x, w, state):
    return TorchRef.kda(_be(), x, heads=H, dk=D, dv=D, conv_k=CK, eps=1e-5, state=state, lower_bound=LB, **w)


def test_kda_matches_the_float64_definition():
    w = _w(0)
    x = torch.randn(11, DM, generator=torch.Generator().manual_seed(1))
    got = _run(x, w, {}).double().numpy()
    assert np.allclose(got, _numpy_reference(x, w), rtol=2e-4, atol=2e-5)


def test_kda_chunked_prefill_and_decode_equal_one_pass():
    w = _w(2)
    x = torch.randn(10, DM, generator=torch.Generator().manual_seed(3))
    whole = _run(x, w, {})
    st = {}
    parts = [_run(x[:6], w, st), _run(x[6:9], w, st), _run(x[9:], w, st)]
    assert torch.allclose(torch.cat(parts), whole, atol=1e-5)


def test_dense_mlp_swiglu_limit_clamps_gate_and_up():
    be = _be()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(3, 6, generator=g) * 4
    gate, up, down = (torch.randn(5, 6, generator=g), torch.randn(5, 6, generator=g), torch.randn(6, 5, generator=g))
    got = TorchRef.dense_mlp(be, x, act="swiglu", gate=gate, up=up, down=down, limit=1.5)
    gg, uu = x @ gate.T, x @ up.T
    want = (torch.nn.functional.silu(gg.clamp(max=1.5)) * uu.clamp(-1.5, 1.5)) @ down.T
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, TorchRef.dense_mlp(be, x, act="swiglu", gate=gate, up=up, down=down), atol=1e-3)


def test_glm_kpool_indexer_matches_definition():
    """GLM k-pool indexer: pooled key = sum_p softmax(x@gate^T + ape)_p * LN(x@wk^T)_p; selection must equal a direct recompute, chunked prefill == whole."""
    torch.manual_seed(3)
    T, D, d, H, k = 11, 8, 6, 2, 4
    x, qa = torch.randn(T, D), torch.randn(T, 5)
    wk, gate, qb, proj = torch.randn(d, D), torch.randn(d, D), torch.randn(H * d, 5), torch.randn(H, D)
    ln_w, ln_b, ape = torch.rand(d) + .5, torch.randn(d) * .1, torch.randn(k, d)
    kw = dict(n_head=H, head_dim=d, top_k=8, kpool=k, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-5, attn_k=wk, attn_q_b=qb, k_norm=ln_w, k_norm_bias=ln_b, proj=proj, ape=ape, gate=gate)
    be = _be()
    whole = TorchRef.kpool_indexer(be, x, qa, state={}, **kw)
    st, parts = {}, []
    for a, b in ((0, 3), (3, 4), (4, 11)):
        parts.append(TorchRef.kpool_indexer(be, x[a:b], qa[a:b], state=st, **kw))
    for t in range(T):                                                       # chunked rows == whole rows (on the keys seen at that time)
        chunk = [p for p, (a, b) in zip(parts, ((0, 3), (3, 4), (4, 11))) if a <= t < b][0]
        n = int(chunk.shape[1]); assert (chunk[t - [a for a, b in ((0, 3), (3, 4), (4, 11)) if a <= t < b][0]] == whole[t, :n]).all()
    ik = torch.nn.functional.layer_norm(x @ wk.T, (d,), ln_w, ln_b, 1e-6)
    P = T // k; pk = (torch.softmax((x @ gate.T)[:P * k].reshape(P, k, d) + ape[None], 1) * ik[:P * k].reshape(P, k, d)).sum(1)
    sc = (torch.relu(torch.einsum("shd,pd->shp", (qa @ qb.T).reshape(T, H, d), pk) * d ** -0.5) * ((x @ proj.T) * H ** -0.5)[:, :, None]).sum(1)
    t = T - 1; vis = (torch.arange(P) * k + k - 1) < t
    want = torch.zeros(T, dtype=torch.bool)
    for g in sc[t].masked_fill(~vis, -1e30).topk(min(8 // k, P)).indices.tolist():
        if vis[g]: want[g * k:(g + 1) * k] = True
    want[t - t % k:t + 1] = True
    assert (whole[t] == want).all()


def test_attn_mla_combined_kv_b_equals_split():
    torch.manual_seed(5)
    T, H, R, nope, vd = 4, 2, 6, 5, 3
    q, kva, pos = torch.randn(T, H * nope), torch.randn(T, R), torch.arange(T)
    kvb = torch.randn(H * (nope + vd), R)
    w = kvb.reshape(H, nope + vd, R)
    a = TorchRef.attn_mla(_be(), q, kva, pos, n_head=H, kv_lora=R, rope_dim=0, window=0, kv_b=kvb, state={})
    b = TorchRef.attn_mla(_be(), q, kva, pos, n_head=H, kv_lora=R, rope_dim=0, window=0, k_b=w[:, :nope].transpose(1, 2), v_b=w[:, nope:], state={})
    assert torch.allclose(a, b, atol=1e-6) and a.shape == (T, H * vd)


def test_rocm_linear_falls_back_when_the_served_kernel_is_missing(monkeypatch):
    from kyojin_core.backends import torch_rocm as R
    from kyojin_core.graph import device_dense as DD
    be = R.TorchRocmBackend.__new__(R.TorchRocmBackend)
    be._lin = {}
    monkeypatch.setattr("kyojin_core.backends.rocm.kernels.fused_proj.FusedProj", lambda *a: (_ for _ in ()).throw(OSError("no compiler")))
    monkeypatch.setattr(R.K, "_made", {})
    monkeypatch.setattr(DD, "gemv_rows", lambda *a: False)           # hermetic: CPU tensors posing as is_cuda must not reach the Triton GEMV
    x, w = torch.randn(2, 3072), torch.randn(5, 3072, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda s: True))
    monkeypatch.setattr(TorchRef, "linear", lambda self, x, weight, bias=None: x @ weight.to(x.dtype).T)
    y = be.linear(x, weight=w)
    assert torch.allclose(y, x @ w.float().T) and set(R.K._made.values()) == {None}


def _batch(x, w, states, rows):
    return TorchRef.kda_batch(_be(), x, states=states, rows=rows, heads=H, dk=D, dv=D, conv_k=CK, eps=1e-5, lower_bound=LB, **w)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only"))])
@pytest.mark.parametrize("rows", [1, 3])
def test_kda_batch_equals_one_kda_per_session(monkeypatch, rows, dev):
    """kda_batch (projections once over N * rows rows, conv + delta rule per session): every session's output rows AND its state (conv history,
    S) equal a kda() call per session, over a prefill then two batched steps (cuda: the Triton conv / recurrence / gated-norm kernels)"""
    w, g, N = {k: v.to(dev) for k, v in _w(4).items()}, torch.Generator().manual_seed(5), 3
    pre = [torch.randn(4 + i, DM, generator=g).to(dev) for i in range(N)]          # sessions at different positions
    ref_st, bat_st = [{} for _ in range(N)], [{} for _ in range(N)]
    for i in range(N):
        _run(pre[i], w, ref_st[i])
        _run(pre[i], w, bat_st[i])
    for _ in range(2):
        x = torch.randn(N * rows, DM, generator=g).to(dev)
        got = _batch(x, w, bat_st, rows)
        want = torch.cat([_run(x[i * rows:(i + 1) * rows], w, ref_st[i]) for i in range(N)])
        assert got is not None and got.shape == want.shape
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)
        for a, b in zip(bat_st, ref_st):
            assert torch.allclose(a["S"], b["S"], atol=1e-6) and torch.allclose(a["hist"], b["hist"], atol=1e-6)   # GEMM row count: last-bit


def test_kda_batch_declines(monkeypatch):
    """None (= the per-session loop) for one session, or when the rows do not split into N x rows"""
    w, x = _w(6), torch.randn(4, DM)
    assert _batch(x[:2], w, [{}], 2) is None
    assert _batch(x, w, [{}, {}], 3) is None
    st = [{}, {}]
    assert _batch(x, w, st, 2) is not None and all("S" in s for s in st)
