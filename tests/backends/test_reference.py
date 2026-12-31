import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import reference as R


def test_attention_matches_naive_loop():
    torch.manual_seed(0)
    T, nh, nkv, hd, N, ext, win, pos0, ks = 7, 4, 2, 16, 40, 12, 9, 25, 3
    q, k, v = torch.randn(T, nh, hd), torch.randn(nkv, N, hd), torch.randn(nkv, N, hd)
    tab, sk = torch.randn(T, nh, ext), torch.randn(T, nh)
    for swa in (False, True):
        o = R.attention_relbias_window(q, k, v, tab, sk, pos0, ks, swa, win, ext)
        for t in range(T):
            for h in range(nh):
                kv = h // (nh // nkv)
                sc, vals = [], []
                for j in range(N):
                    d = pos0 + t - (ks + j)
                    if d < 0 or (swa and d >= win):
                        continue
                    s = float(q[t, h] @ k[kv, j]) * hd ** -0.5 + (float(tab[t, h, d]) if d < ext else 0.0)
                    sc.append(s); vals.append(v[kv, j])
                sc = torch.tensor(sc + [float(sk[t, h])])
                p = torch.softmax(sc, 0)
                ref = sum(p[i] * vals[i] for i in range(len(vals)))
                assert torch.allclose(o[t, h], ref, atol=1e-5), (swa, t, h)


def test_edges_window_and_extent_boundaries():
    # bias must apply at dist == extent-1 and not at extent; window edge dist == window-1 kept, window dropped
    hd = 8
    q = torch.zeros(1, 1, hd); k = torch.zeros(1, 4, hd); v = torch.eye(4, hd)[None]
    tab = torch.zeros(1, 1, 2); tab[0, 0, 1] = 5.0
    o = R.attention_relbias_window(q, k, v, tab, torch.full((1, 1), -1e9), 3, 0, True, 3, 2)   # keys 1..3 visible (dist 2,1,0); bias on dist 1 only
    p = torch.softmax(torch.tensor([0.0, 5.0, 0.0]), 0)
    assert torch.allclose(o[0, 0, :4], torch.tensor([0, p[0], p[1], p[2]]), atol=1e-6)


def test_moe_topk_renorm_and_scale():
    torch.manual_seed(1)
    T, D, F, E = 5, 16, 8, 6
    x = torch.randn(T, D)
    out, sel, w = R.moe_sigmoid_topk(x, torch.randn(E, D), torch.randn(E) * 0.1, torch.randn(E, 2 * F, D) * .1, torch.randn(E, D, F) * .1,
                                     torch.ones(E), torch.ones(E), top_k=3, scale=8.0)
    assert torch.allclose(w.sum(-1), torch.full((T,), 8.0), atol=1e-4)
    assert out.shape == (T, D) and torch.isfinite(out).all()
