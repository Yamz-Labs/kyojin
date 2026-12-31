"""ERNIE-5.5 ops: torch_ref and MLX blocks vs SGLang's own CPU code (sglang_oracle.py, verbatim) where it exists, else vs a float64 numpy
TRANSCRIPTION of the kernel docstring / body (test names ending _TRANSCRIBED). A negative control in each op shows the test is sensitive to the
attribute it covers (flip the attr -> the value changes)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import sglang_oracle as O  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

B = TorchRef()
g = torch.Generator().manual_seed(7)
mx = None


def rnd(*s, scale=1.0, dtype=torch.float32):
    return (torch.randn(*s, generator=g) * scale).to(dtype)


def mlx():
    global mx
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    return MLXBackend()


@pytest.fixture(params=["cpu", "gpu"])
def dev(request):
    """MLX stream: cpu = exact fp32 (checks the logic tightly); gpu = the served device, whose fp32 matmul is NOT fp32-exact on this machine (rel ~1e-3, see PHASE1)"""
    m = pytest.importorskip("mlx.core")                                      # torch-only venvs: these MLX tests skip, they do not error
    m.set_default_device(m.cpu if request.param == "cpu" else m.gpu)
    yield request.param
    m.set_default_device(m.gpu)


def close(ref, got, dev, cpu_tol=2e-5, gpu_tol=6e-3):
    """max abs diff relative to max |ref|"""
    ref, got = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    err = np.abs(ref - got).max() / max(np.abs(ref).max(), 1e-12)
    assert err < (cpu_tol if dev == "cpu" else gpu_tol), f"[{dev}] rel max diff {err}"


def A(t):                                      # torch -> mlx
    import mlx.core as m
    if t.dtype == torch.bfloat16:
        return m.array(t.float().numpy()).astype(m.bfloat16)
    return m.array(t.numpy())


def N(a):                                      # mlx -> numpy float32
    import mlx.core as m
    return np.array(a.astype(m.float32))


# ------------------------------------------------------------------ SituAndMul
def test_situ_dense_mlp_equals_sglang_SituAndMul_forward_native():
    x, gw, uw, dw = rnd(5, 64, scale=3), rnd(96, 64, scale=2), rnd(96, 64, scale=2), rnd(64, 96)
    gate, up = x @ gw.T, x @ uw.T
    ref = O.SituAndMul(beta=4.0, linear_beta=25.0).forward_native(torch.cat([gate, up], -1)) @ dw.T
    got = B.dense_mlp(x, act="situ", gate=gw, up=uw, down=dw, beta=4.0, linear_beta=25.0)
    assert torch.equal(ref, got), (ref - got).abs().max()
    assert float(gate.abs().max()) > 25 or float(up.abs().max()) > 12      # the tanh clips are active
    bad = B.dense_mlp(x, act="situ", gate=gw, up=uw, down=dw, beta=4.0, linear_beta=0.0)         # negative control: no linear clip
    assert not torch.equal(ref, bad)


def test_situ_mlx_dense_mlp_vs_sglang(dev):
    b = mlx()
    x, gw, uw, dw = rnd(5, 64, scale=3), rnd(96, 64, scale=2), rnd(96, 64, scale=2), rnd(64, 96)
    ref = (O.SituAndMul(beta=4.0, linear_beta=25.0).forward_native(torch.cat([x @ gw.T, x @ uw.T], -1)) @ dw.T).numpy()
    got = N(b.dense_mlp(A(x), act="situ", gate=A(gw), up=A(uw), down=A(dw), beta=4.0, linear_beta=25.0))
    close(ref, got, dev)


class Stack:
    """expert stack with the torch_ref `.mm(e, x)` / `.n_in` contract"""
    def __init__(self, w):
        self.w, self.n_in = w, w.shape[2]

    def mm(self, e, x):
        return x @ self.w[e].T


def test_situ_moe_experts_equals_sglang_per_expert():
    T, D, F_, E, K = 6, 32, 24, 8, 3
    x = rnd(T, D, scale=2)
    gate, up, down = Stack(rnd(E, F_, D)), Stack(rnd(E, F_, D)), Stack(rnd(E, D, F_))
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    got = B.moe_experts(x, sel, w, act="situ", n_expert=E, down=down, gate=gate, up=up, beta=4.0, linear_beta=25.0)
    op = O.SituAndMul(4.0, 25.0)
    ref = torch.zeros_like(x)
    for t in range(T):
        for k in range(K):
            e = int(sel[t, k])
            a = op.forward_native(torch.cat([x[t] @ gate.w[e].T, x[t] @ up.w[e].T], -1))
            ref[t] += w[t, k] * (a @ down.w[e].T)
    tol = 1e-5 * max(1.0, float(ref.abs().max()))                             # fp32 sums of values ~1e2: an absolute 1e-5 is below their ulp
    assert torch.allclose(ref, got, rtol=1e-5, atol=tol), ((ref - got).abs().max(), tol)


# ------------------------------------------------------------------ multimax
RANGES, TS = torch.tensor([-2.0, 2.5, -4.0, 5.0]), torch.tensor([0.3, -0.2, 0.05, 0.1])


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_multimax_torch_ref_equals_sglang_multimax_torch(dt):
    x = rnd(7, 129, scale=4, dtype=dt)
    r, t = RANGES.to(dt), TS.to(dt)
    ref = O.multimax_torch(x, r, t)
    assert torch.equal(ref, B.logit_multimax(x, ranges=r, ts=t))
    assert not torch.equal(ref, x)                                                  # all four ramps are exercised
    assert not torch.equal(ref, O.multimax_torch(x, r, t.flip(0)))                  # negative control


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_multimax_mlx_equals_sglang_multimax_torch(dt, dev):
    b = mlx()
    x = rnd(7, 129, scale=4, dtype=dt)
    r, t = RANGES.to(dt), TS.to(dt)
    ref = O.multimax_torch(x, r, t).float().numpy()
    got = N(b.logit_multimax(A(x), ranges=A(r), ts=A(t)))
    if dt == torch.bfloat16:
        assert np.array_equal(ref, got), np.abs(ref - got).max()      # bf16: every primitive rounds identically
    else:
        close(ref, got, dev, 1e-6, 1e-6)                              # fp32: FMA contraction may differ by 1 ulp


# ------------------------------------------------------------------ mHC gates / eps mode / post mult
def _mk_hc(T=5, hc=4, D=64, scale_x=1.0):
    x = rnd(T, hc, D, scale=scale_x)
    fn = rnd((2 + hc) * hc, hc * D, scale=0.05)
    return x, fn, torch.tensor([0.7, 0.9, 0.5]), rnd((2 + hc) * hc, scale=0.3)


def _hc_np_outside(x, fn, scale, base, hc, eps, mult, iters):
    """TRANSCRIBED from mhc.py mhc_pre_big_fuse_tilelang (eps_outside_sqrt branch) + hc_split_sinkhorn_kernel, float64"""
    x, fn, scale, base = [a.double().numpy() for a in (x, fn, scale, base)]
    T = x.shape[0]
    xf = x.reshape(T, -1)
    rms = 1.0 / (np.sqrt((xf ** 2).mean(-1, keepdims=True)) + eps)
    m = (xf @ fn.T) * rms
    sig = lambda v: 1 / (1 + np.exp(-v))
    pre = sig(m[:, :hc] * scale[0] + base[:hc]) + eps
    post = mult * sig(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = m[:, 2 * hc:].reshape(T, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + eps
    c = c / (c.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdims=True) + eps)
        c = c / (c.sum(-2, keepdims=True) + eps)
    return pre, post, c


def test_hc_gates_inside_equals_sglang_mhc_pre_torch():
    x, fn, sc, base = _mk_hc()
    post_o, comb_o, li_o = O._mhc_pre_torch(x, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20)
    pre, post, comb = B.hc_gates(x, hc=4, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=fn, base=base, scale=sc)
    assert torch.equal(post_o[..., 0], post) and torch.equal(comb_o, comb)
    li = (pre[:, :, None] * x).sum(1)
    assert torch.equal(li_o, li), (li_o - li).abs().max()


def test_hc_gates_outside_sqrt_TRANSCRIBED():
    x, fn, sc, base = _mk_hc(scale_x=1e-3)                  # tiny activations: the two epsilon placements differ by ~30 %
    pre, post, comb = B.hc_gates(x, hc=4, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=fn, base=base, scale=sc, eps_mode="outside_sqrt")
    rp, rq, rc = _hc_np_outside(x, fn, sc, base, 4, 1e-6, 2.0, 20)
    for a, b_ in ((pre, rp), (post, rq), (comb, rc)):
        assert np.abs(a.double().numpy() - b_).max() < 2e-6
    ins = B.hc_gates(x, hc=4, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=fn, base=base, scale=sc)
    assert np.abs(ins[0].numpy() - pre.numpy()).max() > 1e-4          # negative control: the modes are distinguishable at this scale
    # SGLang's own CPU fallback ignores eps_outside_sqrt (mhc.py _mhc_pre_torch has no such argument): it equals the INSIDE mode
    _, _, li_o = O._mhc_pre_torch(x, fn, sc, base, 1e-6, 1e-6, 1e-6, 2.0, 20)
    assert torch.equal(li_o, (ins[0][:, :, None] * x).sum(1))


def test_hc_gates_post_mult_is_the_magnitude_attr():
    x, fn, sc, base = _mk_hc()
    p2 = B.hc_gates(x, hc=4, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=3, fn=fn, base=base, scale=sc)[1]
    p1 = B.hc_gates(x, hc=4, eps=1e-6, hc_eps=1e-6, magnitude=1.0, iters=3, fn=fn, base=base, scale=sc)[1]
    assert torch.allclose(p2, 2 * p1) and float(p2.max()) <= 2.0


def test_hc_gates_mlx_outside_sqrt_vs_transcription(dev):
    b = mlx()
    x, fn, sc, base = _mk_hc(scale_x=1e-3)
    pre, post, comb = (N(a) for a in b.hc_gates(A(x), hc=4, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=A(fn), base=A(base), scale=A(sc), eps_mode="outside_sqrt"))
    rp, rq, rc = _hc_np_outside(x, fn, sc, base, 4, 1e-6, 2.0, 20)
    for a, b_ in ((pre, rp), (post, rq), (comb, rc)):
        close(b_, a, dev, 3e-5, 2e-3)


def _head_np(x, fn, scale, base, eps, hc_eps, outside, norm):
    """TRANSCRIBED from mhc_head.py _hc_head_kernel (+ final rmsnorm of the collapsed stream)"""
    x = x.double().numpy(); T = x.shape[0]; xf = x.reshape(T, -1)
    ms = (xf ** 2).mean(-1, keepdims=True)
    r = 1.0 / (np.sqrt(ms) + eps) if outside else 1 / np.sqrt(ms + eps)
    pre = 1 / (1 + np.exp(-((xf @ fn.double().numpy().T) * r * float(scale[0]) + base.double().numpy()))) + hc_eps
    cur = (pre[:, :, None] * x).sum(1)
    return cur / np.sqrt((cur ** 2).mean(-1, keepdims=True) + eps) * norm.double().numpy()


@pytest.mark.parametrize("mode", ["inside", "outside_sqrt"])
def test_hyper_head_eps_mode_TRANSCRIBED(mode, dev):
    x = rnd(5, 4, 64, scale=1e-3); fn = rnd(4, 256, scale=0.05); base = rnd(4, scale=0.3); sc = torch.tensor([0.8]); nw = rnd(64) + 1
    ref = _head_np(x, fn, sc, base, 1e-6, 1e-6, mode == "outside_sqrt", nw)
    got = B.hyper_head(x, hc=4, eps=1e-6, hc_eps=1e-6, fn=fn, base=base, scale=sc, norm=nw, eps_mode=mode).double().numpy()
    assert np.abs(got - ref).max() < 2e-5
    b = mlx()
    gm = N(b.hyper_head(A(x), hc=4, eps=1e-6, hc_eps=1e-6, fn=A(fn), base=A(base), scale=A(sc), norm=A(nw), eps_mode=mode)) if mode != "inside" else None
    if gm is not None:
        close(ref, gm, dev, 5e-5, 6e-3)


# ------------------------------------------------------------------ VHA post-mix
def _vha_oracle(U, V, o, dt):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dt)                    # SGLang builds the module under the model default dtype (assumption, see PHASE1 open questions)
    try:
        m = O.VhaPostMix(U.shape[0], U.shape[0])
    finally:
        torch.set_default_dtype(old)
    m.vha_postmix_U.data.copy_(U); m.vha_postmix_V.data.copy_(V)
    m.fold()
    return m(o)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_vha_postmix_equals_sglang_VhaPostMix(dt):
    U, V, o = rnd(64, 16, scale=0.3, dtype=dt), rnd(64, 16, scale=0.3, dtype=dt), rnd(5, 64 * 12, dtype=dt)
    ref = _vha_oracle(U, V, o, dt)
    got = B.vha_postmix(o, n_head=64, U=U, V=V)
    assert torch.equal(ref, got), (ref.float() - got.float()).abs().max()
    assert not torch.equal(got, o)
    assert not torch.equal(got, B.vha_postmix(o, n_head=64, U=V, V=U))        # negative control: U / V swapped


def test_vha_postmix_real_layer0_weights_equal_sglang():
    from test_formats import real
    ua, ui = real("model.layers.0.self_attn.vha_postmix_U")
    va, vi = real("model.layers.0.self_attn.vha_postmix_V")
    U = torch.from_numpy(ua.copy()).view(torch.bfloat16).reshape(ui.shape)
    V = torch.from_numpy(va.copy()).view(torch.bfloat16).reshape(vi.shape)
    o = rnd(3, 64 * 512, dtype=torch.bfloat16)
    assert torch.equal(_vha_oracle(U, V, o, torch.bfloat16), B.vha_postmix(o, n_head=64, U=U, V=V))


def test_vha_postmix_mlx_vs_sglang(dev):
    b = mlx()
    U, V, o = rnd(64, 16, scale=0.3), rnd(64, 16, scale=0.3), rnd(5, 64 * 12)
    ref = _vha_oracle(U, V, o, torch.float32).numpy()
    got = N(b.vha_postmix(A(o), n_head=64, U=A(U), V=A(V)))
    close(ref, got, dev)


# ------------------------------------------------------------------ output gate (round_sigmoid)
def test_sigmoid_gate_round_sigmoid_torch_and_mlx(dev):
    x, gt = rnd(9, 256, scale=3, dtype=torch.bfloat16), rnd(9, 256, scale=3, dtype=torch.bfloat16)
    two_op = x * torch.sigmoid(gt)                                                  # fused_sigmoid_mul(round_sigmoid=True) docstring: "the two-op torch spelling bit for bit"
    assert torch.equal(two_op, B.sigmoid_gate(x, gt, round_sigmoid=True))
    one = B.sigmoid_gate(x, gt, round_sigmoid=False)
    assert not torch.equal(one, two_op)                                             # the attr changes bf16 results (negative control)
    b = mlx()
    assert np.array_equal(two_op.float().numpy(), N(b.sigmoid_gate(A(x), A(gt), round_sigmoid=True)))
    assert np.abs(one.float().numpy() - N(b.sigmoid_gate(A(x), A(gt), round_sigmoid=False))).max() == 0


# ------------------------------------------------------------------ two-router top-k, per-expert scale
def _route_np(x, W, bias, scale, k, R, norm):
    """TRANSCRIBED from kernels/ops/moe/multi_router.py (_multi_router_topk_kernel), float64; argmax ties -> lowest index"""
    E = W.shape[0] // R
    lg = x.double().numpy() @ W.double().numpy().T
    sg = lambda v: 1 / (1 + np.exp(-v))
    scores = sum(sg(lg[:, r * E:(r + 1) * E]) for r in range(R))
    biased = scores + bias.double().numpy()
    ids = np.zeros((x.shape[0], k), np.int64); ws = np.zeros((x.shape[0], k))
    for t in range(x.shape[0]):
        b_ = biased[t].copy()
        for j in range(k):
            i = int(np.argmax(b_)); ids[t, j] = i; ws[t, j] = scores[t, i]; b_[i] = -np.inf
    if norm:
        den = ws.sum(-1, keepdims=True); ws = ws / np.where(den != 0, den, 1.0)
    return ids, ws * scale.double().numpy()[ids]


@pytest.mark.parametrize("norm", [True, False])
def test_two_router_topk_per_expert_scale_TRANSCRIBED(norm, dev):
    T, H, E, K = 8, 48, 64, 10
    x, W, bias, scale = rnd(T, H), rnd(2 * E, H, scale=0.4), rnd(E, scale=0.2), rnd(E, scale=0.5).abs() + 1.0
    ri, rw = _route_np(x, W, bias, scale, K, 2, norm)
    sel, w = B.moe_route(x, top_k=K, score="sigmoid", norm=norm, scale=scale, router=W, bias=bias, n_routers=2)
    assert np.array_equal(sel.numpy(), ri)
    assert np.abs(w.double().numpy() - rw).max() < 1e-5
    s1, w1 = B.moe_route(x, top_k=K, score="sigmoid", norm=norm, scale=scale, router=W[:E], bias=bias, n_routers=1)       # negative control: one router
    assert not np.array_equal(s1.numpy(), ri) or np.abs(w1.double().numpy() - rw).max() > 1e-3
    b = mlx()
    ms, mw = b.moe_route(A(x), top_k=K, score="sigmoid", norm=norm, scale=A(scale), router=A(W), bias=A(bias), n_routers=2)
    assert np.array_equal(np.array(ms), ri)
    close(rw, N(mw), dev, 1e-5, 6e-3)


def test_two_router_ties_pick_lowest_expert_id():
    T, H, E, K = 2, 8, 16, 4
    x = torch.zeros(T, H)                                      # all logits 0: every score equal, bias breaks nothing
    W, bias = rnd(2 * E, H), torch.zeros(E)
    sel, w = B.moe_route(x, top_k=K, score="sigmoid", norm=True, scale=torch.ones(E), router=W, bias=bias, n_routers=2)
    assert sel.tolist() == [[0, 1, 2, 3]] * 2
    assert np.allclose(w.numpy(), 0.25)


def test_real_layer1_router_weights_two_router_TRANSCRIBED():
    from test_formats import real
    def bf(n):
        a, i = real(n); return torch.from_numpy(a.copy()).view(torch.bfloat16).reshape(i.shape).float()
    def f32(n):
        a, i = real(n); return torch.from_numpy(a.copy()).view(torch.float32).reshape(i.shape)
    P = "model.layers.1.block_sparse_moe."
    W = torch.cat([bf(P + "gate.weight"), bf(P + "gate.weight_1")])
    bias, scale = f32(P + "e_score_correction_bias"), f32(P + "gate.routed_scaling_factor_param")
    x = rnd(16, 4096, scale=1.0)
    ri, rw = _route_np(x, W, bias, scale, 10, 2, True)
    sel, w = B.moe_route(x, top_k=10, score="sigmoid", norm=True, scale=scale, router=W, bias=bias, n_routers=2)
    assert np.array_equal(sel.numpy(), ri) and np.abs(w.double().numpy() - rw).max() < 1e-4
    assert scale.shape == (512,) and float(scale.min()) > 0           # per-expert learnable scale is a real, positive tensor


# ------------------------------------------------------------------ latent MoE with latent_norm
def test_moe_latent_norm_TRANSCRIBED():
    T, D, Lz, F_, E, K = 4, 40, 16, 12, 8, 2
    x = rnd(T, D)
    lin, lout, nw = rnd(Lz, D, scale=0.3), rnd(D, Lz, scale=0.3), rnd(Lz) + 1
    gate, up, down = Stack(rnd(E, F_, Lz)), Stack(rnd(E, F_, Lz)), Stack(rnd(E, Lz, F_))
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]); w = torch.rand(T, K, generator=g)
    kw = dict(act="situ", n_expert=E, down=down, gate=gate, up=up, beta=4.0, linear_beta=25.0)
    got = B.moe_latent(x, sel, w, latent_in=lin, latent_out=lout, latent_norm=nw, latent_eps=1e-6, **kw)
    lat = (x @ lin.T).double().numpy()
    op = O.SituAndMul(4.0, 25.0)
    routed = np.zeros((T, Lz))
    for t in range(T):
        for k in range(K):
            e = int(sel[t, k])
            lt = torch.from_numpy(lat[t]).float()
            a = op.forward_native(torch.cat([lt @ gate.w[e].T, lt @ up.w[e].T], -1))
            routed[t] += float(w[t, k]) * (a @ down.w[e].T).double().numpy()
    routed = routed / np.sqrt((routed ** 2).mean(-1, keepdims=True) + 1e-6) * nw.double().numpy()
    ref = routed @ lout.double().numpy().T
    assert np.abs(got.double().numpy() - ref).max() < 1e-4
    nonorm = B.moe_latent(x, sel, w, latent_in=lin, latent_out=lout, **kw)
    assert np.abs(nonorm.double().numpy() - ref).max() > 1e-2          # negative control: latent_norm matters


def test_moe_latent_mlx_composes_norm(dev):
    b0 = mlx()
    import mlx.core as m
    T, D, Lz = 3, 24, 8
    x, lin, lout, nw = rnd(T, D), rnd(Lz, D), rnd(D, Lz), rnd(Lz) + 1
    routed = rnd(T, Lz)

    class Fake(type(b0)):
        def moe_experts(self, x_, sel, w, **k):
            return A(routed)
    got = N(Fake().moe_latent(A(x), None, None, act="situ", n_expert=1, latent_in=A(lin), latent_out=A(lout), down=None, latent_norm=A(nw)))
    r = routed.double().numpy()
    ref = (r / np.sqrt((r ** 2).mean(-1, keepdims=True) + 1e-6) * nw.double().numpy()) @ lout.double().numpy().T
    close(ref, got, dev, 2e-5, 6e-3)


# ------------------------------------------------------------------ DSA attention sink (existing attn_mla with an allow mask + sinks)
def test_dsa_sink_attn_mla_TRANSCRIBED():
    T, H, R, P, nope, vd = 6, 4, 16, 8, 12, 10
    q = rnd(T, H * (nope + P)); kva = rnd(T, R + P); pos = torch.arange(T)
    k_b, v_b = rnd(H, R, nope, scale=0.4), rnd(H, vd, R, scale=0.4)
    allow = torch.rand(T, T, generator=g) < 0.6
    allow |= torch.eye(T, dtype=torch.bool)
    sinks = rnd(H, scale=2)
    kw = dict(n_head=H, kv_lora=R, rope_dim=P, window=0, k_b=k_b, v_b=v_b)
    got = B.attn_mla(q, kva, pos, allow, sinks=sinks, state={}, **kw)
    # transcription: softmax over [allowed scaled logits, sink] per head, the sink column carries a zero value
    kc = torch.cat([kva[:, :R], B.rope_heads(kva[:, R:], pos, dims=P, base=1e4, mode="norm")], -1).double().numpy()
    qq = q.reshape(T, H, -1).double().numpy(); kb, vb = k_b.double().numpy(), v_b.double().numpy()
    out = np.zeros((T, H, vd))
    for t in range(T):
        for h in range(H):
            ql = kb[h] @ qq[t, h, :nope]
            sc = (kc[:, :R] @ ql + kc[:, R:] @ qq[t, h, nope:]) / math.sqrt(nope + P)
            ok = allow[t].numpy() & (np.arange(T) <= t)
            lg = np.concatenate([sc[ok], [float(sinks[h])]])
            p = np.exp(lg - lg.max()); p = p / p.sum()
            out[t, h] = vb[h] @ (p[:-1] @ kc[ok, :R])
    assert np.abs(got.double().numpy() - out.reshape(T, -1)).max() < 1e-5
    nos = B.attn_mla(q, kva, pos, allow, sinks=None, state={}, **kw)
    assert np.abs(nos.double().numpy() - out.reshape(T, -1)).max() > 1e-3          # negative control: the sink changes the output
