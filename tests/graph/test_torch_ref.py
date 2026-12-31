import math
import pytest
torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef, new_state


def test_depth_mix_single_state_is_rms_normed():
    b = TorchRef()
    x = torch.randn(3, 8)
    y = b.depth_mix(x, n_query=1, eps=1e-6, query=torch.randn(1, 8))
    assert torch.allclose(y, x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6), atol=1e-6)


def test_short_conv_state_across_calls_equals_one_call():
    b = TorchRef(); k, C = 4, 6
    x, taps = torch.randn(7, C), torch.randn(C, k)
    st1, st2 = new_state("a", {"channels": C}), new_state("b", {"channels": C})
    kw = dict(k=k, channels=C, dynamic=False, off=0, heads=1, taps=taps)
    whole = b.short_conv(x, state=st1, **kw)
    parts = torch.cat([b.short_conv(x[:4], state=st2, **kw), b.short_conv(x[4:], state=st2, **kw)])
    assert torch.allclose(whole, parts, atol=1e-6)


def test_attn_sink_window_and_chunking():
    b = TorchRef(); nh, nkv, hd, ext, T = 4, 2, 8, 16, 6
    q, k, v = torch.randn(T, nh, hd), torch.randn(T, nkv, hd), torch.randn(T, nkv, hd)
    tab, sinks, pos = torch.randn(T, nh, ext), torch.randn(T, nh), torch.arange(T)
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=True, window=0, ext=ext)
    whole = b.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, state={}, **kw)
    st = {}
    a = b.attn_gqa_bias_sink(q[:3], k[:3], v[:3], tab[:3], sinks[:3], pos[:3], state=st, **kw)
    c = b.attn_gqa_bias_sink(q[3:], k[3:], v[3:], tab[3:], sinks[3:], pos[3:], state=st, **kw)
    assert torch.allclose(whole, torch.cat([a, c]), atol=1e-5)


def test_moe_route_norm_and_scale():
    b = TorchRef()
    sel, w = b.moe_route(torch.randn(5, 8), top_k=2, score="sigmoid", norm=True, scale=8.0, router=torch.randn(4, 8))
    assert torch.allclose(w.sum(-1), torch.full((5,), 8.0), atol=1e-4) and sel.shape == (5, 2)


def test_gdn_chunked_equals_whole_and_state_is_used():
    b = TorchRef(); D, nk, nv, dk, dv, ck = 16, 2, 4, 8, 8, 4
    C = 2 * nk * dk + nv * dv
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    kw = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=ck, eps=1e-6, qkv=r(C, D), z=r(nv * dv, D), a=r(nv, D), b=r(nv, D), conv=r(C, 1, ck),
              A_log=r(nv), dt_bias=r(nv), norm=torch.ones(dv), o=r(D, nv * dv))
    x = r(9, D)
    whole = b.gdn(x, state={}, **kw)
    st = {}
    parts = torch.cat([b.gdn(x[:5], state=st, **kw), b.gdn(x[5:], state=st, **kw)])
    assert whole.shape == (9, D) and torch.allclose(whole, parts, atol=1e-5)
    assert not torch.allclose(b.gdn(x[5:], state={}, **kw), parts[5:], atol=1e-4)      # the recurrent / conv state matters


def _load_sinks():
    import importlib.util, os
    p = os.path.expanduser("~/data/the owning lane/wt_kv16/exllamav3/modules/attention_fn/mla_sinks.py")
    if not os.path.exists(p):
        pytest.skip("served mla_sinks.py not on this machine")
    sp = importlib.util.spec_from_file_location("mla_sinks", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def _rope_norm(x, pos, base):          # copy of exllamav3 loader/mla_hy4.py rope_norm (ggml NORM)
    P = x.shape[-1]
    th = pos.double()[:, None] * (base ** (-2.0 * torch.arange(P // 2, dtype=torch.float64) / P))[None, :]
    c, s = th.cos().float(), th.sin().float()
    shp = (x.shape[0],) + (1,) * (x.dim() - 2) + (P // 2,)
    c, s = c.view(shp), s.view(shp)
    out = torch.empty_like(x)
    out[..., 0::2], out[..., 1::2] = x[..., 0::2] * c - x[..., 1::2] * s, x[..., 0::2] * s + x[..., 1::2] * c
    return out


def test_rope_norm_tail_equals_served_rope_norm():
    b = TorchRef(); T, H, hd, P = 5, 3, 12, 4
    x, pos = torch.randn(T, H * hd), torch.arange(T) + 3
    y = b.rope_heads(x, pos, dims=P, base=1e4, head_dim=hd, mode="norm").reshape(T, H, hd)
    ref = x.reshape(T, H, hd).clone()
    ref[..., hd - P:] = _rope_norm(ref[..., hd - P:].contiguous(), pos, 1e4)
    assert torch.allclose(y, ref, atol=1e-6)


def test_mla_absorbed_equals_served_sink_attend_and_chunks():
    ms = _load_sinks(); b = TorchRef(); T, H, R, P, nope, vd = 6, 4, 8, 4, 6, 5
    g = torch.Generator().manual_seed(1); r = lambda *s: torch.randn(*s, generator=g)
    q, kva, k_b, v_b, sinks, pos = r(T, H * (nope + P)), r(T, R + P), r(H, R, nope), r(H, vd, R), r(H), torch.arange(T)
    kw = dict(n_head=H, kv_lora=R, rope_dim=P, window=3, hd=nope + P, vd=vd, rope_base=1e4, k_b=k_b, v_b=v_b, sinks=sinks)
    got = b.attn_mla(q, kva, pos, state={}, **kw)
    qq = q.reshape(T, H, -1)
    q_lat = torch.einsum("hrk,thk->thr", k_b, qq[..., :nope])
    kc = torch.cat([kva[:, :R], _rope_norm(kva[:, R:], pos, 1e4)], -1)
    o = ms.mla_sink_attend(q_lat, qq[..., nope:], kc[:, :R], kc[:, R:], pos, pos, 1 / math.sqrt(nope + P), sinks, 3, None)
    ref = torch.einsum("hdr,thr->thd", v_b, o).reshape(T, -1)
    assert torch.allclose(got, ref, atol=1e-5)
    st = {}
    parts = torch.cat([b.attn_mla(q[:2], kva[:2], pos[:2], state=st, **kw), b.attn_mla(q[2:], kva[2:], pos[2:], state=st, **kw)])
    assert torch.allclose(got, parts, atol=1e-5)


def test_hyper_connection_head_and_residual_shapes_and_gates():
    b = TorchRef(); T, hc, D = 3, 4, 8
    x = b.expand_streams(torch.randn(T, D), hc=hc)
    fn, base, scale, norm = torch.randn(2 * hc, hc * D), torch.randn(2 * hc), torch.tensor([0.5, 0.7]), torch.ones(D)
    post, cur = b.hyper_connection(x, hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, fn=fn, base=base, scale=scale, norm=norm)
    assert post.shape == (T, hc) and cur.shape == (T, D) and (post <= 2.0 + 1e-5).all()
    y = b.hc_residual(x, post, cur)
    assert torch.allclose(y, x + post[:, :, None] * cur[:, None, :])
    h = b.hyper_head(x, hc=hc, eps=1e-6, hc_eps=1e-6, fn=torch.randn(hc, hc * D), base=torch.randn(hc), scale=scale, norm=norm)
    assert h.shape == (T, D)


def test_rmsnorm_split_and_per_head_groups():
    b = TorchRef(); x, w = torch.randn(3, 10), torch.rand(6) + 0.5
    y = b.rmsnorm(x, eps=1e-6, weight=w, split=6)
    assert torch.allclose(y[:, 6:], x[:, 6:]) and torch.allclose(y[:, :6], x[:, :6] * torch.rsqrt(x[:, :6].square().mean(-1, keepdim=True) + 1e-6) * w, atol=1e-6)
    h = b.rmsnorm(torch.randn(2, 12), eps=1e-6, weight=torch.ones(4))
    assert torch.allclose(h.reshape(2, 3, 4).square().mean(-1), torch.ones(2, 3), atol=1e-3)
