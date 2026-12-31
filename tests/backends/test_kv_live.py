"""KV rows by LIVE length: policy bounds, content kept over growth, static GQA attention on the CPU equals dense attention while the cap tracks the filled length."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.kv import live  # noqa: E402


def test_cap_tracks_need_with_bounded_slack(monkeypatch):
    caps = set()
    for need in range(1, 70000, 37):
        c = live.live_cap(need, 0)
        assert c >= need and c % 256 == 0
        assert c <= need + max(256, need * 0.125), (need, c)                  # never the 2x of a power of two
        caps.add(c)
    assert len(caps) < 120                                                   # few distinct caps = few graph recaptures


def test_ensure_rows_keeps_live_rows_and_grows_in_place_semantics():
    st = {"kk": torch.zeros(2, 256, 4), "vv": torch.zeros(2, 256, 4)}
    st["kk"][:, :100] = 1.5; st["vv"][:, :100] = -2.0
    assert not live.ensure_rows(st, ("kk", "vv"), 200, 100)                  # fits: untouched
    old = st["kk"]
    assert live.ensure_rows(st, ("kk", "vv"), 300, 100)
    assert st["kk"].shape[1] >= 300 and st["kk"] is not old
    assert torch.all(st["kk"][:, :100] == 1.5) and torch.all(st["vv"][:, :100] == -2.0) and torch.all(st["kk"][:, 100:] == 0)


def test_static_attention_matches_dense_and_cap_is_live(monkeypatch):
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as G
    try:
        cls = G.register()
    except Exception as e:                                                  # no CUDA graph backend in this tree
        pytest.skip(f"cuda backend class unavailable: {e}")
    be = cls.__new__(cls)                                                   # the static attention uses no instance state
    n_head, n_kv, hd, steps = 4, 2, 16, 700
    g = torch.Generator().manual_seed(0)
    ks, vs, st, caps = [], [], {}, []
    for t in range(steps):
        q, k, v = (torch.randn(1, n * hd, generator=g).half() for n in (n_head, n_kv, n_kv))
        ks.append(k.reshape(n_kv, hd)); vs.append(v.reshape(n_kv, hd))
        out = be._attn_gqa_static(q, k, v, torch.tensor([t]), n_head=n_head, n_kv=n_kv, head_dim=hd, state=st)
        K, V = torch.stack(ks, 1).float(), torch.stack(vs, 1).float()               # [n_kv, t+1, hd]
        ref = torch.nn.functional.scaled_dot_product_attention(q.float().reshape(1, n_head, 1, hd), K[None], V[None], enable_gqa=True)
        assert torch.allclose(out, ref.reshape(1, -1), atol=2e-2), t
        caps.append(st["kk"].shape[1])
    assert st["n"] == steps and all(c >= i + 1 for i, c in enumerate(caps))
    assert caps[-1] <= steps + max(256, steps * 0.125)                         # not the next power of two (1024)
    assert len(set(caps)) <= 6
