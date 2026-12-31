"""torch_mixers + torch_static_store + the tap / kda parts of graph/gdn_serve: CPU parity of the compositions extracted from the CUDA block."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import gdn_serve as GB
from kyojin_core.backends import torch_mixers as MC
from kyojin_core.graph.capture_plan import plan_flags


class W:
    def __init__(self, t):
        self.t, self.name, self.fmt = t, str(id(t)), "f16"


class FakeBe(MC.HalfMlp):
    """the two primitives of a backend: linear (x @ W.T) and T (the torch tensor of a weight)"""
    def linear(self, x, *, weight, bias=None):
        return x.float() @ self.T(weight).float().T

    def T(self, w, dtype=None):
        return w.t

    def _half(self, x):
        return x.to(torch.float16)


def _w(*shape, seed=0):
    return W(torch.randn(*shape, generator=torch.Generator().manual_seed(seed)))


@pytest.mark.parametrize("fused", [False, True])
def test_wide_glu_keeps_the_limit_of_the_act_string(fused):
    """`swiglu_clamp@L` is clamped on every route: the one-launch kernel takes the limit, the op chain clips"""
    from kyojin_core.backends.head_ops import wide_glu
    g, u = torch.tensor([[5.0, -1.0]]), torch.tensor([[-9.0, 0.5]])
    want = torch.nn.functional.silu(g.clamp(max=2.0)) * u.clamp(-2.0, 2.0)
    assert torch.equal(wide_glu(g, u, "swiglu_clamp@2.0", torch.float32, lambda _: fused), want)


def test_wide_glu_keeps_the_limit_of_geglu():
    """a limit holds for every gated act: glu_act read it for swiglu alone, so a dense MLP with geglu and a limit ran unlimited"""
    from kyojin_core.backends.head_ops import gated_hidden, wide_glu
    g, u = torch.tensor([[5.0, -1.0]]), torch.tensor([[-9.0, 0.5]])
    want = torch.nn.functional.gelu(g.clamp(max=2.0), approximate="tanh") * u.clamp(-2.0, 2.0)
    assert torch.allclose(wide_glu(g, u, "geglu", torch.float32, lambda _: True, limit=2.0), want)
    assert torch.allclose(gated_hidden("geglu", g, u, limit=2.0), want.half())


@pytest.mark.parametrize("limit", [0.0, 2.0])
def test_dense_mlp_matches_reference(limit):
    be, x = FakeBe(), torch.randn(3, 8)
    g, u, d = _w(16, 8, seed=1), _w(16, 8, seed=2), _w(8, 16, seed=3)
    y = be.dense_mlp(x, act="silu", gate=g, up=u, down=d, limit=limit)
    xh = x.half().float()
    gg, uu = xh @ g.t.T, xh @ u.t.T
    if limit:
        gg, uu = gg.clamp(max=limit), uu.clamp(-limit, limit)
    ref = (torch.nn.functional.silu(gg) * uu).half().float() @ d.t.T
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)
    with pytest.raises(NotImplementedError):
        be.dense_mlp(x, act="relu", gate=g, up=u, down=d)


def test_experts_loop_matches_dense_per_token():
    be, T, E, K = FakeBe(), 5, 3, 2
    rng = torch.Generator().manual_seed(0)                                # fixed rows: the fp16 hidden of 1 row and of n rows can round one step apart
    x = torch.randn(T, 8, generator=rng)
    gs, us, ds = [_w(16, 8, seed=10 + e) for e in range(E)], [_w(16, 8, seed=20 + e) for e in range(E)], [_w(8, 16, seed=30 + e) for e in range(E)]
    sel = torch.stack([torch.randperm(E, generator=rng)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=rng)
    out = be.experts_loop(x, sel, w, act="silu", n_expert=E, gate=gs, up=us, down=ds)
    ref = torch.zeros(T, 8)
    for t in range(T):
        for k in range(K):
            e = int(sel[t, k])
            ref[t] += be.dense_mlp(x[t:t + 1][None], act="silu", gate=gs[e], up=us[e], down=ds[e])[0, 0].float() * w[t, k]
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_gated_short_conv_state_carry_equals_one_pass():
    be, D, T, k = FakeBe(), 4, 6, 3
    x = torch.randn(T, D)
    ip, op, cv = _w(3 * D, D, seed=1), _w(D, D, seed=2), _w(D, k, seed=3)
    full = MC.gated_short_conv(be, x, k=k, in_proj=ip, conv=cv, out_proj=op)
    st = {}
    a = MC.gated_short_conv(be, x[:4], k=k, in_proj=ip, conv=cv, out_proj=op, state=st)
    b = MC.gated_short_conv(be, x[4:], k=k, in_proj=ip, conv=cv, out_proj=op, state=st)
    torch.testing.assert_close(torch.cat([a, b]), full, atol=2e-2, rtol=2e-2)


def test_static_store_alloc_and_grow_keeps_rows():
    from kyojin_core.kv.qc_static import ensure_store
    q, st = torch.zeros(1, 4), {}
    ensure_store(st, q, 0, 3, 2, 1, 4)
    assert st["kk"].shape[0] == 1 and st["kk"].shape[1] >= 3 and st["kk"].dtype == torch.half and st["vv"].shape == st["kk"].shape
    st["kk"][:, :3] = 1.0
    cap = st["kk"].shape[1]
    ensure_store(st, q, 3, cap + 5, 2, 1, 4)
    assert st["kk"].shape[1] >= cap + 5 and torch.equal(st["kk"][:, :3], torch.ones(1, 3, 4, dtype=torch.half))


def test_tap_windows_conv_state_after_row():
    C, K, T = 3, 4, 7
    mixed, cs = torch.randn(1, C, T), torch.randn(1, C, K)
    wins = GB.tap_windows(mixed, cs, [("m", 2), ("n", 6)], K)
    full = torch.cat([cs, mixed], -1)                                  # history ++ rows: the window after row r = full[r : r + K]
    for (_, r, w), want in zip(wins, (full[..., 2:2 + K], full[..., 6:6 + K])):
        torch.testing.assert_close(w, want)


def test_rule_with_taps_split_equals_one_pass():
    """the delta rule cut at the tap rows == one pass; every tap's state is the running state after its row (cumulative-sum stand-in for the rule)"""
    T, hv, kd, vd = 8, 1, 2, 2
    rstate = torch.zeros(1, 1, hv, kd, vd)
    mixed, beta, g = torch.randn(1, T, 3), torch.randn(1, T, hv), torch.randn(1, T, hv)

    def rule(mx, bt, gg, prm):
        rstate[0, 0] += mx.sum()                                       # state carries across pieces like the served kernel's save_state
        return mx * 2
    wins = [("a", 3, None), ("b", 6, None)]
    core, cks = GB.rule_with_taps(rule, mixed, beta, g, {}, wins, rstate, T, split=True, hv=hv, kd=kd, vd=vd, dev="cpu")
    torch.testing.assert_close(core, mixed * 2)
    assert all(c["ok"] for c in cks)
    torch.testing.assert_close(cks[0]["s"], torch.full((1, hv, kd, vd), float(mixed[:, :3].sum())))
    torch.testing.assert_close(cks[1]["s"], torch.full((1, hv, kd, vd), float(mixed[:, :6].sum())))


def test_rule_with_taps_side_write_passes_ckpt_list():
    seen = {}

    def rule(mx, bt, gg, prm):
        seen.update(prm)
        return mx
    core, cks = GB.rule_with_taps(rule, torch.zeros(1, 130, 1), None, None, {"x": 1}, [("m", 64, None)], None, 130, split=False, hv=1, kd=2, vd=2, dev="cpu")
    assert seen["kda_ckpt"] is cks and cks[0]["chunk"] == 1 and seen["x"] == 1


def test_kda_mixer_short_rows_torch_gate():
    class Be(FakeBe):
        def kernels(self):
            return S

        def _gated_norm(self, w, eps, sigmoid):
            class N:
                def forward(s, core, p, gate=None):
                    return core.float() * gate.float()
            return N()

        def _kda_gate(self, *a):
            raise AssertionError("T < heads takes the torch gate")

    class S:
        @staticmethod
        def conv(mixed_qkv, **kw):
            return mixed_qkv
        @staticmethod
        def rule(mixed_qkv, beta, g, **kw):
            kw_ok = kw["channelwise_g"] and not kw["g_cumsum"]
            assert kw_ok and g.shape == (1, 1, 2, 4)
            return torch.ones(1, 1, 2, 4)
    H, hd, D = 2, 4, 6
    ws = {n: _w(*sh, seed=i) for i, (n, sh) in enumerate(dict(qkv=(3 * H * hd, D), b=(H, D), f_a=(4, D), f_b=(H * hd, 4), g_a=(4, D), g_b=(H * hd, 4), o=(D, H * hd)).items())}
    out = GB.kda_mixer(Be(), torch.randn(1, 1, D).half(), conv=_w(3 * H * hd, 1, 4), a_log=_w(H), dt_bias=_w(H * hd), norm=_w(hd), heads=H, hd=hd, eps=1e-6,
                       lower_bound=-5.0, **ws)
    assert out.shape == (1, 1, D)


def test_half_memo_reuses_cast_until_written():
    be, x = FakeBe(), torch.randn(3, 4)
    y = MC.half_memo(be, x)
    assert MC.half_memo(be, x) is y and MC.half_memo(be, x[:]) is y             # same tensor / a view of the same elements
    x.add_(1.0)
    assert MC.half_memo(be, x) is not y
    h = x.half()
    assert MC.half_memo(be, h).dtype == torch.float16


def test_plan_flags_pairs_add_with_following_norm():
    from types import SimpleNamespace as NS
    n = lambda id, block, ins=(), outs=(), weights=None, params=None: NS(id=id, block=block, ins=list(ins), outs=list(outs), weights=weights or {}, params=params or {})
    g = NS(nodes=[n(1, "add", outs=["r"]), n(2, "rmsnorm", ins=["r"], weights={"weight": "w"}), n(3, "add", outs=["s"], weights={"scale": 1}),
                  n(4, "attn_gqa", params={"window": 8}), n(5, "moe_experts")])
    assert plan_flags(g) == (True, False, True, {1: "w"})


def test_route_pick_softmax_renorm_scale():
    from kyojin_core.graph.moe_block import route_pick
    from kyojin_core.graph.ops import get_ops
    p = torch.randn(4, 6).softmax(-1)
    sel, w = route_pick(get_ops("torch"), p, top_k=2, norm=True, scale=2.5)
    assert torch.equal(sel.sort(-1).values, p.topk(2, -1).indices.sort(-1).values)
    torch.testing.assert_close(w.sum(-1), torch.full((4,), 2.5), atol=1e-5, rtol=1e-5)
